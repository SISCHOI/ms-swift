# 验收清单（最终版，2026-12-12 16:20）

## 结论

**PyTorch 上游 bug，MCCL 后端同样受影响。两边行为完全一致，规避一致。**
可提交给 PyTorch（`ISSUE_pytorch.md`），并抄送 MUSA 团队（`ProcessGroupMCCL` 是同一份代码，上游修后同步）。

## A. 每条结论的证据

| # | 结论 | 等级 | 证据 |
| --- | --- | --- | --- |
| A1 | 归属 PyTorch，两边共源 | 【实测】 | 正确版 `repro_minimal.py`：MUSA 不设 device 3/3 挂、CUDA 不设 device **3/3 挂**；设 device 两边各 3/3 过 |
| A2 | `barrier()` 用 `guessDeviceId()`，P2P/集合用 `tensor.device()` | 【实测】 | 源码：上游 v2.9.1 L5107/L3947/L3560；torch_musa v2.9.0 L3991/L2974/L2599 |
| A3 | 挂时 rank1 两个 comm 在不同卡 | 【实测】 | MCCL INFO：barrier `musaDev 1`，P2P `musaDev 0`；NCCL INFO：barrier `cudaDev 1`，P2P `cudaDev 0` |
| A4 | barrier 是必要条件 | 【实测】 | EXP6：去掉 barrier 两边都通过 |
| A5 | 不是"任意不同卡"，是"必须同卡" | 【实测】 | EXP5：`(0,2)`、`(1,0)`、`(0,0)` 全挂，只有 `(0,1)` 过 |
| A6 | 规避 `set_device(LOCAL_RANK)` 有效 | 【实测】 | 两边各 3/3，P2P 63–66 ms |
| A7 | 训练不受影响 | 【实测】 | ms-swift `megatron_lm_utils.py:73` → `torch_utils.py:174` 在 init 前设 device |

## B. 被证伪的假设（全部附推翻证据，写进 issue §7）

rank1 猜错卡 / store key 分叉 / barrier 改 current device / busId 冲突 / tensor 分配顺序 / torch_musa 独有。
**最后一条是我自己的误判**：H200 上的 `repro_minimal.py` 曾是旧版（无条件 `set_device`），导致"CUDA 通过"的假结果。已纠正并在 `ISSUE_torch_musa.md` 标作废。

## C. 交付物一致性

`repro_minimal.py` md5 `7d24ea6c93e1`：本地 = 32.16 NFS = 32.17 NFS = 231 = 232，**五处一致**。

## D. 定稿验收的诚实说明

- 16:13 那轮（代码逻辑与定稿**完全相同**，只差 docstring 和 `BACKEND` 默认值）：CUDA `SETDEV=0` **3/3 挂**，`SETDEV=1` **3/3 过**。
- 定稿版（只改注释）在 CUDA 上又跑了 `SETDEV=1` 1 次：过（65.8 ms）。`SETDEV=0` 那组**未能在定稿版上重跑**——232 被他人任务占用（PID 1212669 等，17 GB×3），按约定停止。
- MUSA 侧：32.16/.17 被 llama3-70b 占用，定稿版未重跑；16:13 之前用相同逻辑验证过 3/3。

## E. 未做

- `ncclCommCounter_` / `mcclCommCounter_` 实际值未打印（EXP3 已证明不是分叉点）。
- 上游修复补丁（归 PyTorch）。

## F. 机器状态

231：8 卡空闲、我们进程 0。232：**他人任务在跑，未动**。32.16/.17：他人 llama3-70b 在跑，我们进程 0。
