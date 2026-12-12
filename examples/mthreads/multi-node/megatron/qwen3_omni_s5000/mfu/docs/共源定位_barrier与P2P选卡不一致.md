# Double-check 最终版（2026-12-12 16:20）—— 共源确认，归属 PyTorch

## 结论

**是 PyTorch 上游的 bug，MCCL 后端同样受影响，两边行为完全一致。**

`barrier()` 用 `guessDeviceId()`（按 rank）选卡，`pointToPoint()`/`collective()` 用 `tensor.device()`（current device）选卡。
未设 device 时跨机 rank1 的两个 comm 落在不同卡上，死锁。

## 两边对称矩阵（各 3 次，正确版 `repro_minimal.py`）

| | MUSA（MCCL 2.11.4） | CUDA（NCCL 2.28.9） |
| --- | --- | --- |
| 不设 device | ❌ 3/3 | ❌ 3/3 |
| `set_device(LOCAL_RANK)` | ✅ 3/3，63 ms | ✅ 3/3，64 ms |
| 无 barrier | ✅ | ✅ |

## 今天的误判与纠正

| 时间 | 结论 | 对错 | 纠正依据 |
| --- | --- | --- | --- |
| 昨晚 | 共源，PyTorch | 方向对 | — |
| 今早 | "CUDA 通过，torch_musa 独有" | **错** | H200 上脚本是旧版，偷偷 `set_device` |
| 今天下午 | "跨卡导致挂" | 对 | MCCL/NCCL 日志都显示两个 comm 不同卡 |
| 今天下午 | "barrier 是必要条件" | 对 | EXP6 两边一致 |

**错因**：验证"不设 device 是否触发"时，只看了 `SETDEV=0` 环境变量，**没有检查脚本第 30 行是否真的不设**。

## 被证伪的假设（全部）

rank1 猜错卡 / store key 分叉 / barrier 改 current device / busId 冲突 / tensor 分配顺序 / torch_musa 独有 —— 每条附推翻证据，见 `ISSUE_pytorch.md` §7。

## 交付物

- `ISSUE_pytorch.md`：给 PyTorch 上游的 issue，每条标【实测】/【推断】
- `ISSUE_torch_musa.md`：已标作废，说明误判原因
- `repro_minimal.py`：最小复现（md5 `e557a92a`）
- `exp3`–`exp10`、`mccl_trace2.sh`/`nccl_trace2.sh`：实验脚本
