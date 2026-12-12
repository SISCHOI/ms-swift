# Double-check 结果（第二版，2026-12-12 下午）—— 推翻第一版的根因

对照机器：MUSA 10.121.32.16/.17（S5000，driver 3.3.10，MCCL 2.11.4，torch 2.9.0.post1）；
　　　　　CUDA 10.10.142.231/.232（H200，NCCL 2.28.9，torch 2.9.1 / 2.8.0）

## 一句话结论

**归属没变：是 torch_musa 的缺陷，上游 CUDA 不触发，不是 PyTorch 的 bug。**
**根因变了：不是"guess 公式跨机算错"，而是 torch_musa 对 P2P 和集合操作用了两套不一致的 device 解析，
导致 rank1 的两个 communicator 建在不同的卡上。** 第一版的两条推断（"猜到 GPU 1 是错的"、"store key 对不上"）
都被今天的直接证据推翻。

## 直接证据（MCCL 自己打印的，不是推断）

`MCCL_DEBUG=INFO` 下，rank1 建的两个 comm：

| | 挂（`POLICY=none`） | 过（`POLICY=set_rank`） |
| --- | --- | --- |
| P2P comm | `musaDev 1 busId 24000` | `musaDev 1 busId 24000` |
| **allreduce comm** | **`musaDev 0 busId 3000`** | **`musaDev 1 busId 24000`** |
| rank1 通道 | **`1[3000] -> 0[3000]`** | `1[24000] -> 0[3000]` |

挂的时候 rank1 的两个 comm **跨卡**。通道 `1[3000] -> 0[3000]` 是 rank1 把自己当成 busId 3000 去连 rank0（也是 3000）。

## 两套解析的源码位置

| 路径 | 位置 | device 来源 |
| --- | --- | --- |
| P2P | `pointToPoint()` L2953 → `initMCCLComm` L2043 | `guessDeviceId()` L3952：`globalRank() % localDeviceCount_` → rank1 = **1** |
| 集合 | `collective()` L2599 `getDevice(inputs[0])` → L129 `tensor.device()` | tensor 所在卡 = **current device** → 没设过 = **0** |

两条路径不一致 → 跨卡 → 挂。`set_device(1)` 让 current 变 1 → 一致 → 过。

## 完整矩阵（实测）

| POLICY | rank1 current | 结果 |
| --- | --- | --- |
| `none` | 0 | ❌ 3/3 |
| `set_rank` | 1 | ✅ 3/3 |
| `set_0` | 0 | ❌ |
| `set_rank_t` | 1 | ✅ |
| `set_0_t` | 0 | ❌ |

## 第一版被推翻的两条（附推翻证据）

| 第一版说法 | 推翻它的直接证据 |
| --- | --- |
| "rank1 猜到 GPU 1 是错的" | `set_rank` 把 rank1 **显式**设到 GPU 1 → **通过**。猜到的 `musaDev 1 busId 24000` 就是 rank1 真实的卡 |
| "两个 rank 的 `mcclCommCounter_` / store key 对不上" | Python 包装 store 逐条记录：两种情况 **key 完全一致**（`'0//musa//0'`、`'0//musa//0:1'`，同顺序） |

**教训**：第一版是从"超时错误消息里的 `'1'`"反推的，没去看 store 实际写了什么。这次直接观测后，那条推断是错的。

## 归属与上游

- 同一脚本 CUDA/NCCL **不设 device 通过 3/3** → 上游两条路径一致，torch_musa 不一致。
- 未做：上游 `.cpp` 逐行 diff（CUDA 机器只有 `.hpp`）。

## 修复 / 规避

`torch.musa.set_device(LOCAL_RANK)` 或 `init_process_group(device_id=...)`，P2P 延迟 **175 → 63 ms**。
训练入口 ms-swift 在 init 前已调 `set_device(LOCAL_RANK)`（源码级确认），不受影响。

## 交付物

| 文件 | 用途 |
| --- | --- |
| `ISSUE_torch_musa.md` | 给 MUSA 团队的 issue，每条标【实测】/【推断】 |
| `repro_minimal.py` | 最小复现，`SETDEV=0` 挂 / `=1` 过 |
| `matrix_device_policy.py` + `dc_repro_musa.py` | 5 种 POLICY 矩阵 |
| `mccl_trace.sh` | **MCCL 层证据**：每个 comm 的 `musaDev`/`busId`/通道 |
| `exp3_store_wrap.py` | **store 层证据**：逐条 key（用来推翻 key 分叉假设） |
| `exp2_forced_device.py` | 证伪"猜到 GPU 1 是错的" |
| `ProcessGroupMCCL_*.txt` | 源码片段存档 |
