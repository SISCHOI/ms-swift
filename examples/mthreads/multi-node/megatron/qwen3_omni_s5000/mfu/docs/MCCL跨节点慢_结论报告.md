# MCCL 跨节点慢：问题与原因（结论报告）

日期：2026-12-10
范围：Qwen3-Omni 30B-A3B 双机 16 卡 S5000，PP2×EP4×DP2，序列 8192，每卡 64 微批，每微批跨机交接 32 MiB。

## 一、问题是什么

双机流水线训练中，相邻两段每微批要交接一块约 32 MiB 的中间激活（8192 位置 × 2048 维 × bf16）。
在 **3.3.8 驱动机器**上这次交接异常慢：

| 口径 | 3.3.8 | 3.3.10 对照 | 差距 |
| --- | ---: | ---: | ---: |
| 真实训练第 2 步（MCCL） | 311.32 s | 两种传输都约 82 s | MCCL 对自研 TCP 3.7× |
| 训练内 P2P 探针，32 MiB 单程 | ~404 ms | ~24.7 ms | ~16× |
| mccl-test，32 MiB，2-rank 单对（本轮） | **929 µs（IB）/ 2.46–2.67 s（Socket）** | **969 µs（IB）/ 18–20 ms（Socket）** | IB 持平；Socket **131–139×** |

## 二、原因是什么（三层，两层已实测，一层待闭环）

### 1. 表层：MCCL 静默回退到 Socket，且不报错【已实测】

三个前置条件任一都会让 MCCL 放弃 IB、退回 `NET/Socket`：

| 前置条件 | 32 MiB 耗时（3.3.8 / 3.3.10） | 日志 | 退出码 |
| --- | ---: | --- | ---: |
| 容器未映射 `/dev/infiniband` | 2.57 s / 19.6 ms | 仅一行 `graph/topo.cc:834 MCCL WARN TOPO Detect Failed` | 0 |
| `MCCL_IB_DISABLE=1` | 2.67 s / 19.3 ms | 同上 | 0 |
| `MCCL_IB_HCA` 指向不存在的设备 | 2.46 s / 18.2 ms | 同上 | 0 |

叠加第二个机制：**MCCL 只在进程首次 `init_process_group` 时读取传输环境**，之后同进程内再建组也不会切回 IB。
两者合起来 ⇒ 进程首次 init 命中任一条件后，整个训练步的跨机通信都是 Socket、无任何报错，只表现为"慢"。

不属于该类的：`MCCL_IB_GID_INDEX=0`、未设 `MCCL_PROTOS` 都仍走 IB（931 µs）；
bootstrap 网卡写错是 rc=3 硬失败，不是静默变慢。

### 2. 驱动层：3.3.8 的 Socket 路径比 3.3.10 慢两个数量级【已实测】

同一份 mccl-test 矩阵在两代驱动上各跑一遍，**只有 Socket 路径分化**：

| 路径 | 3.3.8 | 3.3.10 | 结论 |
| --- | ---: | ---: | --- |
| NET/IB/GDRDMA | 929–931 µs / 36.0 GB/s | 930–969 µs / 34.6–36.1 GB/s | **与驱动无关** |
| NET/Socket | **2.46–2.67 s** | **18–20 ms** | **3.3.8 慢 131–139 倍** |

### 3. 驱动根因（待 MCCL 闭环）：3.3.8 主机缓冲区 CPU 读慢一个数量级【对方单卡探针实测，因果未闭环】

同进程、256 MiB 缓冲区、只用 CPU 读：

| 分配方式 | 3.3.8 | 3.3.10 |
| --- | ---: | ---: |
| `muMemAllocHost` 直接分配 | **124–195 MiB/s** | 2084–2281 MiB/s |
| 普通内存 + `muMemHostRegister` | ~2000 MiB/s | ~2099–2300 MiB/s |

即 3.3.8 上"驱动直接分配、给 GPU 用的主机内存"在 CPU 读取时慢 10–16 倍，而 3.3.10 两法正常。
**这是 MCCL Socket 慢的首要嫌疑，但尚未验证 MCCL 发送线程实际读取的就是这类缓冲区**，
因此报告口径为"疑似业务影响"，不写"已确认 MCCL 根因"。

### 4. 独立现象（不要混入同一账目）：3.3.8 冷启动 MCCL init 可超 300 秒【本轮实测】

3.3.8 上冷启动后第一次 MCCL 运行超时（>300 s，rc=124），同容器预热后同一测试 929 µs。
可能对应训练记录里"3.3.8 MCCL 首步 357.64 s"这类现象，需单独定位。

## 三、因果链现状

```
三条前置条件任一 ──▶ MCCL 首次 init 落到 NET/Socket（进程内定型，不再切换）
                                   │
                                   ▼
                      Socket 发送走主机内存路径
                                   │
                      ┌────────────┴────────────┐
                      ▼                         ▼
        3.3.8 主机缓冲 CPU 读 124–195 MiB/s   3.3.10 正常 ~2.2 GiB/s
                      │                         │
                      ▼                         ▼
        32 MiB 交接 2.46–2.67 s          32 MiB 交接 18–20 ms
                      │
                      ▼
        训练第 2 步 MCCL 311 s（vs 自研 TCP 85 s）
```

- 驱动性能异常与 MCCL Socket 变慢**都只在 3.3.8 出现、3.3.10 消失**，且都只影响主机内存路径；
- **缺的最后一步**：MCCL 发送缓冲区是否由 `muMemAllocHost` 分配、由发送线程 CPU 读取。

## 四、建议动作

1. **驱动团队**：提单
   `[S5000][3.3.8-server] muMemAllocHost 分配缓冲区 CPU 读吞吐仅为同机注册内存的 1/10~1/16`，
   附单卡探针（`DEV=0 python3 probe_hostmap.py 256`）与五台机器原始输出。
2. **MCCL 团队**：确认 Socket 发送缓冲区的分配/读取路径。若命中，在同一对 3.3.8 节点、同一通信组上
   **只替换该缓冲区**，先测 32 MiB 延迟是否恢复，再测训练步时恢复多少（分别回答"是不是它导致"和"它解释了多少"）。
3. **业务规避**（已有训练对照）：
   - 启动自检：首组建立后若日志出现 `NET/Socket` 或 `TOPO Detect Failed` 立即报错退出，避免静默慢跑；
   - 固定容器参数：显式 `--device=/dev/infiniband`、`MCCL_IB_DISABLE=0`、`MCCL_IB_HCA` 不指定或先核对真实 HCA；
   - 3.3.8 上若必须走主机内存路径，改用普通内存中转的自研 TCP（同步模式；异步模式有 NaN 线索）。

## 五、复现与证据

**复现**：两台机器各起容器（host 网络、NFS、`--runtime=mthreads`；"有 IB"容器映射
`--device=/dev/infiniband`，"无 IB"容器不映射），容器内 sshd 监听 2222/2223，head 生成密钥分发后：

```bash
export PATH=/usr/local/openmpi/bin:$PATH
E=(-x MCCL_PROTOS=2 -x MCCL_ALGOS=1 -x MCCL_BUFFSIZE=41943040 -x MCCL_IB_GID_INDEX=3
   -x MCCL_CROSS_NIC=1 -x MUSA_USERQ=1 -x MCCL_NET_SHARED_BUFFERS=0)
# IB 基线（两代都应 ~0.93 ms）
mpirun --allow-run-as-root --host N0:1,N1:1 -np 2 --map-by ppr:1:node --oversubscribe \
  --mca plm_rsh_args "-p 2222" --mca btl_tcp_if_include bond0 "${E[@]}" \
  -x MUSA_VISIBLE_DEVICES=0 /usr/local/musa/mccl_test/sendrecv_perf -b 32M -e 32M -f 2 -g 1
# Socket 路径（3.3.8 约 2.5 s；3.3.10 约 19 ms）
mpirun ... -x MCCL_IB_DISABLE=1 ... /usr/local/musa/mccl_test/sendrecv_perf -b 32M -e 32M -f 2 -g 1
```

**原始日志**（NFS `/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201/`）：
- 3.3.10：`collect/mccl_degrade/`（`T_*` 计时、`V_*` 路径证据）
- 3.3.8：`collect/mccl_degrade_338/`
- P2P 分组与四机数据：`collect/mccl_p2p/`、`collect/mccl_p2p4/`、`collect/mccl_p2p_338/`

**报告口径提醒**：现状写"**已复现、已量化、已有规避、驱动可独立提单；MCCL 因果链最后一步待确认**"，
不写"已修复"或"已确认 MCCL 根因"。
