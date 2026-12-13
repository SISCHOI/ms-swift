# 1b — RoCE 多 rank `stack smashing`：进展与下一步

日期：2026-12-13
状态：**未解决**。根因未定位到函数。拦截工具已就位，等两台 8 卡空闲机器。

## 已知【实测】

| 事实 | 证据 |
| --- | --- |
| 跨机 8 进程/节点 × 2 机，torchrun，RoCE → 16 rank 全部 `stack smashing detected`，exitcode −6 | 12/11 复现两次（`dc2_A_p8_104525`），12/02 原始日志一致 |
| **单机** N=2 / 4 / 8，同一张 `mlx5_4:1/RoCE`，同一套 `MCCL_*` → **0 次 smash**，全部 `Init COMPLETE` | 今天 32.15，`smash_single_node.sh` |
| mpirun + mccl-test 16 rank 跨机 → **正常** | 12/10 P2P 分组实测 |
| torchrun 1 进程/节点 跨机 → 不 smash，报 `family 0` | 12/11；这条已归入 1a（PyTorch 选卡 bug） |
| NCCL 同形态 → 不 smash | 12/11 H200 |
| libmccl 带栈保护（`__stack_chk_fail`、`__memcpy_chk`），2433 个带名符号，未 strip | `recon_libmccl.sh` |

## 推断（标注为推断）

- 单机不 smash、跨机 smash ⇒ 被写爆的缓冲区在**跨机 IB 连接建立路径**上（单机 rank 间走机内互联，不进 IB 建连）
- 8 进程/节点才 smash、1 进程/节点不 smash ⇒ 和**每节点并发建连数**有关（8 个 rank 同时向对端 8 个 rank 建 QP）
- 可能的嫌疑函数：`bootstrap.cc` 里的 `bootstrapAllGather` / `bootstrapSend`（它们拼地址字符串），或 `graph/topo.cc` 的拓扑探测——**未证实**

## 已就位的工具

| 文件 | 用途 | 验证状态 |
| --- | --- | --- |
| `catch_smash.c` → `libcatch_smash.so` | `LD_PRELOAD` 拦截 `__stack_chk_fail`，**不走帧链**（栈已坏，`backtrace()` 会段错误——已验证），只读返回地址 + `dladdr` 解析成 `模块+偏移` | ✅ 自测：人为溢出 → 精确抓到 `victim+0x11f6` |
| `smash_selftest.c` | 拦截器自测 | ✅ |
| `build_catch.sh` | 编译 + 自测 | ✅ |
| `smash_single_node.sh <N>` | 单机 N rank 走 RoCE，证伪"单机也能复现" | ✅ N=2/4/8 全过 |
| `recon_libmccl.sh` | 静态侦察 libmccl | ✅ |

## 下一步（需要两台各 8 卡空闲）

```bash
# 容器内，两台各一次，LD_PRELOAD 拦截器
docker run ... -e LD_PRELOAD=/repro/three_issues/issue1_roce_multirank/libcatch_smash.so ...
torchrun --nnodes 2 --nproc_per_node 8 ... probe_mccl32.py
# 预期输出：
# ===== CATCH_SMASH __stack_chk_fail pid=... faulting-frame-return=0x... libmccl.so.2+0x<off> (?) =====
# 然后用偏移反查函数：
#   nm -D /usr/local/musa/lib/libmccl.so.2 | sort | awk -v off=0x<off> '$1<=off' | tail -n1
```

拿到 `模块+偏移` 后：`nm -D libmccl.so.2 | sort` 找 ≤ 偏移的最近符号 → **就是被砸的函数**。
