# 和 3.3.8 驱动有关系吗？——mccl-test 实测：IB 无关，Socket 强相关（130–140 倍）

测试时间：2026-12-10 晚
测试对象：10.121.33.21 / .23（**Driver 3.3.8-server**）对照 10.121.32.16 / .17（**3.3.10-server**）
方法：官方 mccl-test `sendrecv_perf`，2-rank 单对，32 MiB（= PP 每微批一对卡的交接量），
`MCCL_DEBUG=INFO MCCL_DEBUG_SUBSYS=INIT,NET` 判路径，每个变体只改一个前置条件。

## 一句话结论

**IB 路径与驱动版本无关（两代都是 ~0.93–0.97 ms / 36 GB/s）；Socket 路径与驱动版本强相关——
3.3.8 上 32 MiB 需要 2.46–2.67 秒，3.3.10 只要 18–20 毫秒，慢约 130–140 倍。**
这与驱动侧 `muMemAllocHost` 缓冲区 CPU 读只有 124–195 MiB/s（3.3.10 约 2100–2300 MiB/s）的发现方向一致。

## 实测数据（32 MiB，2-rank 单对）

| 变体 | 路径 | **3.3.8** | **3.3.10** | 3.3.8/3.3.10 |
| --- | --- | ---: | ---: | ---: |
| V0 基线（完整环境，预热后） | NET/IB/GDRDMA | **929.1 µs / 36.12 GB/s** | 968.8 µs / 34.64 GB/s | ≈1× |
| V4 `MCCL_IB_GID_INDEX=0` | NET/IB | 931.4 µs / 36.03 GB/s | 933.5 µs / 35.94 GB/s | ≈1× |
| V6 未设 `MCCL_PROTOS` | NET/IB | 931.4 µs / 36.03 GB/s | 930.0 µs / 36.08 GB/s | ≈1× |
| V2 `MCCL_IB_DISABLE=1` | **NET/Socket** | **2,669,875 µs = 2.67 s** | 19,259 µs = 19.3 ms | **139×** |
| V5 `MCCL_IB_HCA=mlx5_99:1` | **NET/Socket** | **2,455,869 µs = 2.46 s** | 18,178 µs = 18.2 ms | **135×** |
| V1 容器无 `/dev/infiniband` | **NET/Socket** | **2,567,602 µs = 2.57 s** | 19,587 µs = 19.6 ms | **131×** |
| V0 冷启动首跑 | — | **超时 >300 s**（rc=124） | 正常约 1 s 完成 | — |

- 三条"静默退化"条件在 3.3.8 上**同样成立**，全部落到 NET/Socket，日志同样只有一行
  `graph/topo.cc:834 MCCL WARN TOPO Detect Failed.`，rc=0 不报错。
- 3.3.8 的 IB 路径与 3.3.10 数值一致 ⇒ 驱动版本不影响 RoCE 路径本身。
- **新发现（3.3.8 特有）**：冷启动后第一次 MCCL init/首轮传输可以 >300 秒（同一容器预热后同一测试 0.93 ms）。
  这可能对应训练记录里"3.3.8 MCCL 首步 357.64 s"那一类现象，属独立问题。

## 和"驱动 API 慢内存"的对应关系

| 层 | 3.3.8 | 3.3.10 | 结论 |
| --- | --- | --- | --- |
| 驱动 API（对方的单卡探针） | `muMemAllocHost` 缓冲区 CPU 读 124–195 MiB/s；同机注册内存 ~2000 MiB/s | 两种分配都 ~2100–2300 MiB/s | 3.3.8 直接分配的缓冲区 CPU 读慢一个数量级 |
| MCCL Socket（本次 mccl-test） | 32 MiB **2.46–2.67 s** | 32 MiB **18–20 ms** | 3.3.8 Socket 慢 130–140 倍 |
| MCCL IB（本次 mccl-test） | 0.93 ms | 0.97 ms | 无差异 |

两层都在 3.3.8 上出现、3.3.10 上消失，且都只影响"主机内存路径"，方向一致。
**但因果链还差最后一步**：本次没有验证 MCCL 发送线程实际读的就是 `muMemAllocHost` 分配的那类缓冲区
（对方的待确认问题，我这边也无法从 mccl-test 侧看到申请路径）。

## 对训练的含义

1. **只要训练被固定到 Socket（三条前置条件任一，且进程内不会切回），3.3.8 上就是"每 32 MiB 秒级"**，
   与"旧驱动 MCCL 第 2 步 311 s vs 自研 TCP 85 s"的量级相符；3.3.10 上同样退化只有 19 ms 级，
   所以同样的配置在 3.3.10 上不会暴露成同量级问题。
2. **规避方向有两条且互不冲突**：
   - 让 MCCL 回到 IB 路径（启动自检 + 固定容器参数），3.3.8 上 IB 与 3.3.10 同速；
   - 继续用自研 TCP 走普通内存中转（已有训练对照证明可绕开），同步模式优先（异步有 NaN 线索）。
3. **3.3.8 冷启动慢** 是另一个需要单独对待的现象：若训练首步异常慢而后续正常，先怀疑首次 MCCL init，
   而不是把它算进"Socket 慢"的账上。

## 复现命令

两台机器各自起容器（host 网络、NFS、`--runtime=mthreads`；"有 IB"容器映射
`--device=/dev/infiniband`，"无 IB"容器不映射），容器内 sshd 监听非 22 端口（2222/2223），
head 生成密钥分发，然后：

```bash
export PATH=/usr/local/openmpi/bin:$PATH
E=(-x MCCL_PROTOS=2 -x MCCL_ALGOS=1 -x MCCL_BUFFSIZE=41943040 -x MCCL_IB_GID_INDEX=3
   -x MCCL_CROSS_NIC=1 -x MUSA_USERQ=1 -x MCCL_NET_SHARED_BUFFERS=0)

# IB 基线（应为 ~0.93 ms）
mpirun --allow-run-as-root --host N0:1,N1:1 -np 2 --map-by ppr:1:node --oversubscribe \
  --mca plm_rsh_args "-p 2222" --mca btl_tcp_if_include bond0 "${E[@]}" \
  -x MUSA_VISIBLE_DEVICES=0 /usr/local/musa/mccl_test/sendrecv_perf -b 32M -e 32M -f 2 -g 1

# Socket 路径（3.3.8 约 2.5–2.7 s；3.3.10 约 19 ms）
mpirun ... -x MCCL_IB_DISABLE=1 ... /usr/local/musa/mccl_test/sendrecv_perf -b 32M -e 32M -f 2 -g 1
```

原始日志：
- 3.3.8：`/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201/collect/mccl_degrade_338/`
  （`T_V0_baseline_warm.log`、`T_V2_ib_disable.log`、`T_V5_wrong_hca.log`、`T_V1_no_ib_device.log`、
  `V_V2_ib_disable.log`）
- 3.3.10：`collect/mccl_degrade/`（同名 `T_*` / `V_*`）

测试后容器全部删除，两台 3.3.8 机器回到 8 卡空闲。
