# 4 机（32 卡）mccl-test P2P 分组实测 — 驱动 3.3.10-server

**环境**：`10.121.32.10 / .15 / .16 / .17` 四台，均 **Driver 3.3.10-server**（MTBios 4.3.45/4.3.46），
各 8×MTT S5000，测试时全部空闲；容器镜像 `training-suite:v2.2.0`（自带
`/usr/local/musa/mccl_test`）；OpenMPI 5.0.6，`mpirun -hostfile`，4 节点 × 8 = **32 rank**。
环境变量同交付文档：`MCCL_PROTOS=2 MCCL_ALGOS=1 MCCL_BUFFSIZE=41943040 MCCL_IB_GID_INDEX=3
MCCL_CROSS_NIC=1 MUSA_USERQ=1 MCCL_NET_SHARED_BUFFERS=0`，`--mca btl_tcp_if_include bond0`。

**路径已确认**：32-rank 组日志为 `via NET/IB/{0,1,2,3,4,5,6,9}/GDRDMA`，**`NET/Socket` 出现 0 次**。

## 结论摘要

1. **32-rank 单组可以跑通**（4 节点在一个 communicator 内，rank i ↔ i+16 共 16 对并发），
   但**小消息带宽明显下降**：32 MiB 只有 21.97 GB/s，是 2-rank 组的 61%。
2. **8 对 2-rank 组**（每条相邻链路）稳定 **35.3–36.3 GB/s @32 MiB**、**46.1–46.2 GB/s @512 MiB**，
   三条 hop（16-17、17-10、10-15）数值一致 ⇒ 这套 fabric 对节点对不敏感。
3. **8 组 4-rank 组**（同一 GPU 编号跨 4 节点）**与 2-rank 组同速**（35.7–36.2 GB/s @32 MiB，
   45.9–46.2 GB/s @512 MiB）⇒ "每 GPU 一个 4-rank 组"没有额外代价。
4. 链式全压（3 条 hop × 8 对 = 24 对同时跑）在 32 MiB 出现分化：多数仍 33–36 GB/s，
   部分降到 19.7–32.8，最差 4.84 GB/s（6.9 ms，单次）；**512 MiB 不受影响（45.3–46.2 GB/s）**。
   注意该测试中中间节点（.17/.10）每张卡上有 2 个进程（8 卡 × 2 hop），比真实 PP4 压力更大，
   应视为上界。
5. 复测确认 hop 17-10 的 12.9 GB/s 离群点是瞬时噪声（三次复测 32.8 / 35.7 / 35.9 GB/s）。

## 数据表（每对 P2P，`sendrecv_perf -g 1`）

| 分组 | 8 MiB | 32 MiB | 512 MiB |
| --- | --- | --- | --- |
| 一个 **32-rank 组**（4 节点，16 对并发于一 comm） | 618.8 µs / 13.56 GB/s | **1527 µs / 21.97 GB/s** | 13.65 ms / 39.33 GB/s（avg bus 29.2） |
| 8 对 **2-rank 组**，hop 16-17 | — | 926–934 µs / 35.94–36.23 GB/s | 46.07–46.19 GB/s |
| 8 对 **2-rank 组**，hop 17-10 | — | 925–932 µs / 35.95–36.25 GB/s | — |
| 8 对 **2-rank 组**，hop 10-15 | — | 930–951 µs / 35.28–36.04 GB/s | — |
| 8 组 **4-rank 组**（GPU i 跨 4 节点） | — | 927–940 µs / 35.69–36.20 GB/s | 11.62–11.69 ms / 45.93–46.21 GB/s |
| **链式全压** 24 对并发 | — | 多数 33–36，部分 19.7–32.8，最差 4.84 GB/s | hop 16-17：45.3–46.2 GB/s |

（上一轮 2 机结果作为对照：16-rank 单组 32 MiB = 1511 µs/22.2 GB/s，8 对 2-rank 组 = 926–934 µs/36 GB/s。
加入 4 机后同样的规律：**单组越大，小消息越慢；每对独立小组成绩不变**。）

## 对 4 机训练的含义

- **跨机 PP 传输仍应按"每对 2-rank 组"实现**：与 2 机结论一致，4 机下 32-rank 单组在 32 MiB 上慢约 39%。
- 若采用 4 段流水线（PP4），可用**每 GPU 编号一个 4-rank 组**（性能等同 2-rank）；
  但注意 mccl-test 的 P2P 在 4-rank comm 内按半分裂配对（0↔2、1↔3），**不是链式相邻**；
  链式相邻（stage k ↔ stage k+1）需要显式 2-rank 组或在组内用 isend/irecv 指定邻居。
- 链式全压时 32 MiB 小消息会因中间节点双进程/跨链路竞争而变慢；真实 PP4 每卡只属一个 stage，
  压力小于本测试，但"避免把 24 对同时塞进同一时刻"仍是稳妥做法。

## 复现命令要点

```bash
# hostfile：四行 slots=8（16/17/10/15 顺序决定 rank 与配对）
mpirun --allow-run-as-root -hostfile /root/hostfile_mccl4 -np 32 \
  --mca plm_rsh_args "-p 2222" --mca btl_tcp_if_include bond0 --map-by ppr:8:node \
  -x MCCL_PROTOS=2 -x MCCL_ALGOS=1 -x MCCL_BUFFSIZE=41943040 -x MCCL_IB_GID_INDEX=3 \
  -x MCCL_CROSS_NIC=1 -x MUSA_USERQ=1 -x MCCL_NET_SHARED_BUFFERS=0 \
  /usr/local/musa/mccl_test/sendrecv_perf -b 8M -e 512M -f 2 -g 1     # 32-rank 单组

# 8 对 2-rank 组（hop 示例：32.16 <-> 32.17，GPU i）
for i in 0 1 2 3 4 5 6 7; do
  mpirun --allow-run-as-root --host 10.121.32.16:1,10.121.32.17:1 -np 2 \
    --map-by ppr:1:node --oversubscribe \
    --mca plm_rsh_args "-p 2222" --mca btl_tcp_if_include bond0 \
    -x MCCL_PROTOS=2 -x MCCL_ALGOS=1 -x MCCL_BUFFSIZE=41943040 -x MCCL_IB_GID_INDEX=3 \
    -x MCCL_CROSS_NIC=1 -x MUSA_USERQ=1 -x MCCL_NET_SHARED_BUFFERS=0 \
    -x MUSA_VISIBLE_DEVICES=$i -x MTHREADS_VISIBLE_DEVICES=$i \
    /usr/local/musa/mccl_test/sendrecv_perf -b 8M -e 512M -f 2 -g 1 &
done; wait

# 8 组 4-rank 组（同一 GPU 编号跨 4 节点）
for i in 0 1 2 3 4 5 6 7; do
  mpirun --allow-run-as-root -hostfile /root/hostfile_mccl4 -np 4 \
    --map-by ppr:1:node --oversubscribe \
    --mca plm_rsh_args "-p 2222" --mca btl_tcp_if_include bond0 \
    -x MCCL_PROTOS=2 -x MCCL_ALGOS=1 -x MCCL_BUFFSIZE=41943040 -x MCCL_IB_GID_INDEX=3 \
    -x MCCL_CROSS_NIC=1 -x MUSA_USERQ=1 -x MCCL_NET_SHARED_BUFFERS=0 \
    -x MUSA_VISIBLE_DEVICES=$i -x MTHREADS_VISIBLE_DEVICES=$i \
    /usr/local/musa/mccl_test/sendrecv_perf -b 8M -e 512M -f 2 -g 1 &
done; wait
```

原始日志（NFS）：
`/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201/collect/mccl_p2p4/`
（`A_sendrecv_32rank.log`、`B_<hop>_pair0..7.log`、`C_group4_gpu0..7.log`、
`D_retest_1710_gpu4_run1..3.log`、`E_chain_<hop>_pair0..7.log`、`F_path_32rank.log`）

## 环境备注

四台机器宿主间无免密 ssh，且仅部分机器本机装 MUSA。测试在四台常驻容器内进行
（host 网络、`--device=/dev/infiniband`、NFS 挂载、容器内 `sshd -p 2222`），
以 .16 为 head 生成密钥分发到四台，`mpirun` 用 `-mca plm_rsh_args "-p 2222"` 跨机。
测试后四台容器均已删除，32 张卡回到空闲。
