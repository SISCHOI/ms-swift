# MCCL 静默退化为 Socket 的定位实验（2026-12-10）

## 目的

回答"之前训练里 MCCL P2P 延迟高、退化成 `NET/Socket`"的根因：用官方 mccl-test 的 2-rank P2P
（`sendrecv_perf -b 32M -e 32M`，10.121.32.16 ↔ .17，驱动 3.3.10）**逐个制造前置条件缺失**，
记录落到哪条路径、延迟多少、是否报错。

## 方法

- 容器 A：`--device=/dev/infiniband` 映射（`mccl_p2p`，ssh 2222）；容器 B：**不映射** IB 设备
  （`mccl_noib`，ssh 2223）。其余参数一致（host 网络、`--runtime=mthreads`、memlock、NFS）。
- 基线环境变量（交付文档口径）：`MCCL_PROTOS=2 MCCL_ALGOS=1 MCCL_BUFFSIZE=41943040
  MCCL_IB_GID_INDEX=3 MCCL_CROSS_NIC=1 MUSA_USERQ=1 MCCL_NET_SHARED_BUFFERS=0`，
  `--mca btl_tcp_if_include bond0`。
- 每个变体跑一次 32 MiB 的 2-rank P2P；路径由 `MCCL_DEBUG=INFO MCCL_DEBUG_SUBSYS=INIT,NET`
  统计 `NET/IB` 与 `NET/Socket` 出现次数；时间取 perf 表里 32 MiB 一行。

## 结果矩阵

| 变体 | 缺失/破坏的前置条件 | 路径 | 32 MiB 耗时 | 带宽 | 退出码 |
| --- | --- | --- | ---: | ---: | ---: |
| **V0** | 无（完整环境） | **NET/IB/GDRDMA** | **968.8 µs** | **34.64 GB/s** | 0 |
| **V1** | 容器未映射 `/dev/infiniband` | **NET/Socket** | **19,587 µs** | **1.71 GB/s** | 0 |
| **V2** | `MCCL_IB_DISABLE=1` | **NET/Socket** | **19,259 µs** | **1.74 GB/s** | 0 |
| V4 | `MCCL_IB_GID_INDEX=0`（错值） | NET/IB | 933.5 µs | 35.94 GB/s | 0 |
| **V5** | `MCCL_IB_HCA=mlx5_99:1`（不存在） | **NET/Socket** | **18,178 µs** | **1.85 GB/s** | 0 |
| V6 | 未设 `MCCL_PROTOS` | NET/IB | 930.0 µs | 36.08 GB/s | 0 |
| V7 | `MCCL_SOCKET_IFNAME=eth9`（错的 bootstrap 网卡） | 硬失败 | — | — | **3**（`internal error`） |

## 结论

1. **有三条路径会导致"静默退化到 Socket"**：容器缺 `/dev/infiniband`、`MCCL_IB_DISABLE=1`、
   `MCCL_IB_HCA` 指到不存在的设备。三者**都是 rc=0、训练能跑，但 32 MiB P2P 慢 20 倍**
   （0.93–0.97 ms → 18.2–19.6 ms，约 1.7–1.9 GB/s），日志里只留一行
   `graph/topo.cc:834 MCCL WARN TOPO Detect Failed.`
2. **GID_INDEX 与 MCCL_PROTOS 不是必要条件**：GID 给 0 或不给 PROTOS，仍然走 IB（数值不变），
   所以不要把它们当成"退化成 Socket"的嫌疑。
3. **bootstrap 网卡写错不会静默变慢**，而是直接 rc=3 硬失败，属于好排查的一类。
4. 结合本会话早前实测的"MCCL 传输环境只在进程首次 init 时读取、之后同进程内不会再切换"：
   这就完整解释了当年训练里的现象——**只要进程第一次 init 时命中上面三条之一，后面所有 P2P 都是
   Socket，且没有任何报错**，只能看到"慢"，这与当时的观察一致。

## 对"当年问题"的最终定位（分两层）

- **机制层（已定论）**：路径在进程首次 init 定型；退化为 Socket 的三个具体触发条件已用对照实验钉死。
- **实例层（仍开放）**：当年那次具体命中了哪一条，没有留下当时的容器/环境快照，无法回溯确认。
  从可能性排序：容器未映射 `/dev/infiniband`（最常见）> 镜像/环境继承 `MCCL_IB_DISABLE` >
  `MCCL_IB_HCA` 指定错。

## 可落地的防复发手段

1. **启动自检**：训练开始前用 2-rank 探针（或首个 group 建后抓 `MCCL_DEBUG=INFO` 一行），
   若出现 `NET/Socket` 或 `TOPO Detect Failed` 立即报错退出，而不是静默慢跑。
2. **容器启动参数固定**：显式 `--device=/dev/infiniband`、显式 `MCCL_IB_DISABLE=0`、
   不指定 `MCCL_IB_HCA`（让 MCCL 自动选，或先用 `mthreads-gmi topo -m` 核对真实 HCA 名再指定）。
3. **不要**用 `MCCL_IB_DISABLE` 或错误的 HCA/网卡名做"降级实验"后忘记复原——它们都会静默生效。

## 原始日志

`/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201/collect/mccl_degrade/`
- 路径证据（带 debug）：`V_V0_baseline.log`、`V_V2_ib_disable.log`、`V_V4_gid_index_0.log`、
  `V_V5_wrong_hca.log`、`V_V6_no_protos.log`、`V_V7_wrong_bootstrap_nic.log`、`V1_no_ib_device.log`
- 计时（无 debug）：`T_V0_baseline.log`、`T_V2_ib_disable.log`、`T_V4_gid_index_0.log`、
  `T_V5_wrong_hca.log`、`T_V6_no_protos.log`、`T_V1_no_ib_device.log`

测试后 `mccl_p2p`、`mccl_noib` 容器均已删除，两台机器回到 8 卡空闲。
