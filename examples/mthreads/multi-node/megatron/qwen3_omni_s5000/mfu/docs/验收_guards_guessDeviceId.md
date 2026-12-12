# 验收清单（提交前自验）

对照用户要求："能够得到修复 + 完整复现环境 + 训练场景的最小复现 + 自己验收通过"。

## A. 问题定性是否成立

| # | 要求 | 状态 | 证据 |
| --- | --- | --- | --- |
| A1 | 缺陷归属明确 | ✅ | torch_musa `ProcessGroupMCCL::guessDeviceId()` L3952；上游 CUDA 同代码不触发 |
| A2 | 触发条件精确到代码路径 | ✅ | `pointToPoint` L2953 → `initMCCLComm` L2043 → `broadcastUniqueMCCLID` L1978 |
| A3 | 根因有运行时证据 | ✅ | INFO 日志：rank1 `using GPU 1`（应为 0），两 rank 各广播 2 次后 key 分叉 |
| A4 | 可重复 | ✅ | 失败 3/3，规避 3/3；CUDA 对照 3/3 + 2/2 通过 |
| A5 | 干扰项逐一排除 | ✅ | torchrun / 启动偏斜 / P2P 写法 / IB / 单机 / allreduce 判据 / 驱动 —— 每项有实测 |

## B. 复现包是否完整

| # | 要求 | 状态 | 证据 |
| --- | --- | --- | --- |
| B1 | 最小复现单文件 | ✅ | `repro_minimal.py` 55 行，无 torchrun，两平台通用 |
| B2 | 一键驱动 | ✅ | `dc_repro_musa.py` / `dc_repro_h200.py`，含 `SETDEV` `EAGER` `USE_IB` `SKEW_S` 开关 |
| B3 | 复现环境可重建 | ✅ | 容器镜像 `training-suite:v2.2.0` + 驱动自动起容器/sshd；CUDA 侧记录了 NCCL 版本对齐步骤 |
| B4 | 预期输出写明 | ✅ | `DOUBLECHECK.md` 失败指纹：P2P ~175 ms + rank1 `store->get('1') timeout` |
| B5 | 原始日志留存 | ✅ | NFS `three_issues/bugpack/logs/`；源码片段 `ProcessGroupMCCL_*.txt` |

## C. 修复验证

| # | 要求 | 状态 | 证据 |
| --- | --- | --- | --- |
| C1 | 规避 1：`set_device` | ✅ | MUSA 3/3 通过，P2P 63 ms |
| C2 | 规避 2：`device_id` eager | ✅ | MUSA 层 D 通过（12-12 凌晨）；CUDA 因混跑未验证，已注明 |
| C3 | 上游修复建议 | ✅ | `ISSUE_torch_musa.md` 给出方向：用 group-local rank 或直接报错 |

## D. 训练场景对应

| # | 要求 | 状态 | 说明 |
| --- | --- | --- | --- |
| D1 | 训练脚本是否踩坑 | ✅ **不受影响（源码级确认）** | ms-swift 入口 `swift/megatron/utils/megatron_lm_utils.py:73` 在 `init_process_group` **之前**调 `set_device()` → `swift/utils/torch_utils.py:174-175` `torch.musa.set_device(local_rank)`（`local_rank` = `LOCAL_RANK`）。这正是已验证的规避方式 1 |
| D2 | 哪类脚本会踩 | ✅ | "第一次跨机集合操作是 P2P"的路径：流水线 `send_forward` 早于 DP allreduce、且未设 device |

## E. 诚实边界（没做的）

- 与上游 `ProcessGroupNCCL.cpp` 的**逐行 diff**：CUDA 机器只有 `.hpp`。结论"上游不触发"来自行为对照（3/3），不是源码对照。
- `mcclCommCounter_` 的**实际取值**未打印（源码里那条 INFO 只打耗时），"key 分叉"是从 `store->get('1')` 超时 + 广播次数反推。
- **D1** 训练脚本核对未做。
- 修复本身（改 torch_musa 源码重编）未做——本包是复现 + 定位 + 规避，修复由 MUSA 团队做。

- **D1 已补**：训练入口源码级确认走 `set_device` 路径，不受影响。

## 结论

**可提交给 MUSA 团队**：根因定位到函数与行、有运行时证据、最小复现可重复、规避已验证、训练影响已源码级排除。
**不需要提交给 PyTorch**：同一复现在上游 CUDA 不触发，之前的"PyTorch 共源 bug"结论已撤回。
**遗留两条诚实边界**（写进 issue）：与上游 `.cpp` 的逐行 diff 未做；`mcclCommCounter_` 实际取值未打印。
