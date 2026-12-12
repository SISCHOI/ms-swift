# 验收清单（第二版）—— 按用户要求："每条证据确凿，不做任何推断"

## A. 每条结论的证据等级

| # | 结论 | 等级 | 证据 |
| --- | --- | --- | --- |
| A1 | 归属 torch_musa，不是 PyTorch | 【实测】 | 同脚本 CUDA/NCCL 不设 device 通过 3/3；MUSA 不设 device 挂 3/3 |
| A2 | 挂时 rank1 两个 comm 跨卡 | 【实测】 | MCCL INFO：P2P `musaDev 1 busId 24000`，allreduce `musaDev 0 busId 3000`，通道 `1[3000] -> 0[3000]` |
| A3 | P2P 路径 device 来自 `guessDeviceId()` = `globalRank() % localDeviceCount_` | 【实测】 | 源码 L3952；日志 `using GPU 1`；rank1 current_device=0 但 P2P comm 在 dev 1 |
| A4 | 集合路径 device 来自 `tensor.device()` = current device | 【实测】 | 源码 L2599 → L129；日志 `current_device=0` 且 allreduce comm 在 dev 0 |
| A5 | 两条路径不一致是分叉点 | 【实测】 | 5 格矩阵：current=1 全过，current=0 全挂 |
| A6 | 规避 `set_device(LOCAL_RANK)` 有效 | 【实测】 | 3/3，P2P 175→63 ms |
| A7 | 训练脚本不受影响 | 【实测】 | ms-swift 源码 `megatron_lm_utils.py:73` → `torch_utils.py:174` |

## B. 被明确推翻的（必须和结论一起交，防止别的团队走弯路）

| 推翻的假设 | 推翻证据 |
| --- | --- |
| rank1 猜到 GPU 1 是错的 | `set_rank` 显式设到 GPU 1 → 通过 |
| store key / `mcclCommCounter_` 两边对不上 | store 包装逐条记录：key 完全一致 |
| torchrun / 启动偏斜 / P2P 写法 / RoCE | 各有单项实验排除 |

## C. 仍未做的（写进 issue，不藏）

- 上游 `ProcessGroupNCCL.cpp` 逐行 diff（CUDA 机器只有 `.hpp`）。
- `mcclCommCounter_` 数值未打印——已证明它不是分叉点，但如需可在 MUSA 侧加日志重编。
- torch_musa 源码修复——由 MUSA 团队做。

## D. 可提交性

**可提交给 MUSA 团队**。每条结论都有可复跑的直接证据，被推翻的假设也列明了。
**不提交给 PyTorch**：上游行为正确。

## E. 复跑方式（供接收方验证）

```bash
# 1) 最小复现
RANK=0 SETDEV=0 ... python repro_minimal.py     # 挂
RANK=0 SETDEV=1 ... python repro_minimal.py     # 过
# 2) 矩阵
POLICY=none|set_rank|set_0|set_rank_t|set_0_t python matrix_device_policy.py
# 3) 看 comm 归属（决定性证据）
MCCL_DEBUG=INFO MCCL_DEBUG_SUBSYS=INIT,NET,GRAPH ... | grep "Init COMPLETE"
#    预期挂时 rank1 第二个 comm 是 musaDev 0，过时是 musaDev 1
```
