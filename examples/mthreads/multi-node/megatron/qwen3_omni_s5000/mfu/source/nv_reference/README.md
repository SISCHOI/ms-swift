# NV 对照：NCCL 上"多进程建大组"是否有同样限制

目的：把 MUSA 侧的问题一放到 CUDA/NCCL 上做同口径对照，判断"多进程建 RoCE 大组崩溃"是我们
训练进程/启动方式的问题，还是这类通信库对"每节点多进程 + 一个大组"形态的共性限制。

## 机器与现状（2026-12-11 10:40 只读探测，未启任何 GPU 任务）

| 主机 | 驱动 | torch / NCCL | 占用 |
| --- | --- | --- | --- |
| 10.10.142.231 | 595.112.07 | 2.9.1+cu128 / NCCL 2.27.5 | **8 卡全被 openpi 占用（70 GB/卡）** |
| 10.10.142.232 | 595.91.07 | 2.8.0+cu128 / NCCL 2.27.3 | 1 卡被 fedkwaz 占用（14 GB） |

两台各有 10 张 mlx5 RoCE 网卡，宿主机直装 CUDA，**不需要容器**。
两台 NCCL 版本不同（2.27.5 vs 2.27.3）——同口径对照够用，但如果结论对版本敏感需要记下来。
**两台现在都有人在用，按约定不跑。** 先跑 `check_idle.sh`，两台都 IDLE 再开始。

## 要对照的两件事

| 对照项 | MUSA 侧已知 | NCCL 侧要测的 | 入口 |
| --- | --- | --- | --- |
| A. 启动方式 | 同样 8 进程/节点：mpirun+mccl-test 正常走 RoCE；torchrun+torch.distributed 建 RoCE 组崩（stack smashing） | torchrun+torch.distributed 与 mpirun+nccl-tests 两种方式各跑一次，看是否都能建 RoCE 组 | `run_nccl_torchrun.sh` / `run_nccl_tests.sh` |
| B. 分组性能 | 32 MiB：8 对 2-rank 组 36 GB/s，16-rank 单组 22 GB/s | 同尺寸同形态 | `run_nccl_pairs.sh` |

## 运行顺序（两台都空闲时）

```bash
# 0. 两台都确认空闲（脚本自带拒绝逻辑，任一 GPU 被占就退出）
bash check_idle.sh

# 1. 启动方式对照，形态 P8 = 8 进程/节点（MUSA 上崩的形态），两台各跑一次
#    node0 = 10.10.142.231
node_rank=0 MASTER_ADDR=10.10.142.231 bash run_nccl_torchrun.sh P8
node_rank=1 MASTER_ADDR=10.10.142.231 bash run_nccl_torchrun.sh P8
#    对照 P1 = 1 进程/节点
node_rank=0 MASTER_ADDR=10.10.142.231 bash run_nccl_torchrun.sh P1
node_rank=1 MASTER_ADDR=10.10.142.231 bash run_nccl_torchrun.sh P1

# 2. 官方 nccl-tests（mpirun），同形态
N0=10.10.142.231 N1=10.10.142.232 bash run_nccl_tests.sh all_reduce P8
N0=10.10.142.231 N1=10.10.142.232 bash run_nccl_tests.sh sendrecv  P8

# 3. 分组性能
N0=10.10.142.231 N1=10.10.142.232 bash run_nccl_pairs.sh
```

`BOOT_NIC` 默认 `bond0`，跑之前先 `ip -br link` 确认这台的 bootstrap 网卡名。

## 判读

| NCCL 侧结果 | 结论 |
| --- | --- |
| torchrun P8 **和** mpirun P8 都正常走 `NET/IB` | "多进程建大组"本身在 NCCL 上没问题 ⇒ MUSA 侧的崩溃指向 **torch_musa/MCCL 对这种启动方式的支持**，不是形态的共性限制 |
| torchrun P8 崩、mpirun P8 正常 | 和 MUSA 完全一致 ⇒ 是 **torch.distributed 后端 + 这类通信库** 的共性问题，可以向两边同时提 |
| 两者都崩 | 形态本身的限制，需要改成"每对 2-rank 组"（MUSA 侧已验证此形态可用且更快） |

分组对照的预期：NCCL 上 2-rank 组在 32 MiB 也应快于 16-rank 单组（小消息大组慢是已知行为）；
测的目的不是期待反转，是拿到**可比数字**，让 MUSA 侧的 62% 差距有一个"正常平台基线"。

## 注意

- 这是**共享机器**，每个脚本开头都有 `REFUSED` 检查；不要为了跑而绕过它。
- 全部在宿主机跑，不启容器、不动 `/usr/local`、不改驱动。
- nccl-tests 会 clone 到 `nv_reference/nccl-tests/` 并 `make MPI=1`，只写这个目录。
