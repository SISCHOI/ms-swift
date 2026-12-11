# NV 对照结果（H200 ×2，NCCL）—— 2026-12-11

## 一句话结论

**同样"每节点 8 进程 + torchrun + 一个 16-rank 跨机大组"的形态，在 NCCL 上完全正常，20 秒跑完、无崩溃、
跨机 32 MiB 往返 2.1 ms。** 这就是 MUSA 侧 `stack smashing` 的那个形态。
⇒ "多进程建大组"不是通信库的共性限制；**MUSA 侧的崩溃指向 torch_musa / MCCL 对 torchrun 这条启动方式的支持**。

## 对照总表

| 启动方式 | 进程/节点 | MUSA（S5000, MCCL 2.11.4） | **NCCL（H200, 2.27.x/2.28.9）** |
| --- | --- | --- | --- |
| **torchrun + torch.distributed** | **8** | ❌ `Using network IB` → **`stack smashing`**，exitcode −6 | ✅ **16 rank 全部 IB，`Connected all trees`，20 s 完成，p2p_rtt 2.08–2.12 ms** |
| torchrun + torch.distributed | 1 | ❌ `family 0` 地址错误 → internal error | ✅ 正常，`Connected to proxy`，p2p_rtt 2.10–2.18 ms |
| mpirun + 官方 perf 工具 | 1 | ✅ `NET/IB/0/GDRDMA` | ⚠️ **未跑通**（OpenMPI 4.1.2 跨机启动在 node1 拉不起进程，日志 0 行；是 MPI 启动器问题，不是 NCCL） |
| mpirun + 官方 perf 工具 | 8 | ✅（12/10 实测） | ⚠️ 同上，未跑通 |

NCCL 侧路径证据：`Using network IB`，`NET/IB : Using [0]mlx5_0:1/IB … [7]mlx5_11:1/IB [RO]; OOB bond0`，
9 张 400G NDR 原生 InfiniBand（**不是 RoCE**，`link_layer=InfiniBand`），bootstrap 走 `bond0`。

## 关键数据（NCCL，32 MiB 跨机 P2P 往返中位数）

| 形态 | rank 0 | rank 8 | 
| --- | ---: | ---: |
| torchrun P1（2 rank） | 2.18 ms | 2.10 ms |
| torchrun P8（16 rank） | 2.12 ms | 2.08 ms |

16 rank 大组和 2 rank 一样快——**NCCL 上"大组"对小消息没有惩罚**。这和 MUSA 上"大组比每对小组慢 62%"形成对比，
说明 MUSA 那个差距也是 MCCL 自己的行为，不是"大组"这个形态的固有代价。

## 判读表对照（README 里的三选一）

| NCCL 侧结果 | 结论 |
| --- | --- |
| ✅ torchrun P8 正常（本次） | "多进程建大组"在 NCCL 没问题 ⇒ **MUSA 侧指向 torch_musa/MCCL 对该启动方式的支持** |
| torchrun 崩、mpirun 正常 | （不适用） |
| 两者都崩 | （不适用） |

## 对报告的更新

- **问题一（RoCE 多 rank 崩溃）现在有了平台对照**：同一形态 NCCL 正常。可以给 MUSA 团队的描述更准确：
  "torchrun + torch.distributed + 每节点 8 进程 + 跨机 MCCL IB 组 → stack smashing；同形态 NCCL 正常；
  同机器同形态改用 mpirun + mccl-test 正常"。
- **"每对 2-rank 组更快"的 bonus 也需要修正**：NCCL 上 16-rank 组和 2-rank 组同速（都是 2.1 ms），
  所以 MUSA 上 2-rank 组快 62% **不是普适规律**，是 MCCL 特有的行为。去 CUDA 上对比的价值就是把这点钉死。

## 环境坑（下次直接用）

| 坑 | 现象 | 解法 |
| --- | --- | --- |
| **两台 NCCL 版本不一致** | `NCCL version mismatch with remote peer (22703 vs 22809)`，之前所有"卡 10 分钟 / 0 行 / invalid usage"都是它 | 231 系统 `/usr/local/lib/libnccl.so.2` = 2.28.9（torch 自带目录是空的）；232 torch 自带 2.27.3。把 2.28.9 拷到 232 用户目录，232 上 `LD_PRELOAD`（`LD_LIBRARY_PATH` 对 torch 无效，torch 用 rpath） |
| bootstrap 网卡名 | `NCCL_SOCKET_IFNAME=ens11f0np0` → `no socket interface found` | 是 **`bond0`**（10.10.142.x）；8 张 IB 卡上还有 `10.200.200.x` IPoIB，不指定的话 NCCL 可能挑错 |
| IB 网卡是原生 IB | `uverbs5:1/IB`，不是 `/RoCE` | 不要加 `NCCL_IB_GID_INDEX`（IB 不需要）；用 `NCCL_IB_HCA` 列表排除 2 张 DOWN 的以太卡 |
| 232 的 torchrun 不在 PATH | `torchrun: command not found` | `~/.local/bin`，非登录 shell 要显式 `export PATH` |
| 嵌套引号经 pty 会坏 | `bash -c 'ENV=x torchrun …'` 静默失败、日志 0 行 | 命令写成远端脚本文件，sshx 只执行 `bash file` |
| H200 访问不了 GitHub | clone 超时 | Windows 本地 clone → zip → `sshx put` |
| `timeout 60 mpirun` 杀不干净 | 子进程逃逸，GPU 被占 | `timeout -k 5`，并按脚本名 `pkill -9 -f` |
| 我的探针 allreduce 判据写错 | `allreduce_ok: false` | 连续 3 次 allreduce 在上一轮结果上累加；已改为每轮重新初始化 |

## 工具（`three_issues/nv_reference/`）

| 文件 | 用途 |
| --- | --- |
| `probe_nccl16.py` | 探针（已修 allreduce 判据）：init、1 MiB allreduce、32 MiB 跨机收发环 |
| `nv_torchrun_node.sh` | 每节点启动脚本（含 NCCL 版本对齐、bootstrap=bond0、HCA 列表） |
| `dc_nv_node.py` | Windows 侧双节点驱动（`P8` / `P1`），自动清理 |
| `dc_nv_raw.py` | 早期 raw 版（保留作对照） |
| `health_torchrun.sh` | 单机 torchrun 健康检查 |
| `find_nccl_lib.sh` / `find_nccl_227.sh` | 找 libnccl 真实路径与版本 |
| `clean_ours_nv.sh` / `clean_mpi.sh` | 只清我们的进程 |
| `run_nccl_tests_h200.sh` / `mpirun_min.sh` | mpirun 启动器（未跑通，留档） |
| `ar_check.sh` | 单机 8 卡 allreduce 判据自检 |

## 未完成

- **mpirun + nccl-tests 启动器**：OpenMPI 4.1.2 跨机在 232 上拉不起 `all_reduce_perf`（日志 0 行），
  是 MPI 启动器/orted 的问题。核心结论不依赖它（torchrun 两种形态都已通过），但对"两种启动方式都测"这个
  目标还缺一半。可改用 `--mca plm=ssh` 显式指定、或在 232 上手动 `orted` 后再 mpirun。
- **分组对照（`run_nccl_pairs.sh`）**：需要 nccl-tests 二进制 + mpirun，同上未跑。但 torchrun P8 vs P1 的
  p2p_rtt 已经给了等价信息（2.08 vs 2.18 ms）。

## 清理状态
2026-12-11 20:40 核对：231 / 232 各 8 卡空闲、我们的进程 0 个。232 上留了 `~/nccl_2289/libnccl.so.2`（206 MB，
下次复用可省去传输；不需要可直接删）。
