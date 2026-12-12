# Issue：torch_musa `ProcessGroupMCCL` 对 P2P 和集合操作使用两套不一致的 device 解析，P2P 之后的集合通信跨卡死锁

**组件**：torch_musa 2.9.x（容器 `training-suite:v2.2.0`，torch 2.9.0.post1，MCCL 2.11.4，driver 3.3.10）
**文件**：`torch_musa/csrc/distributed/ProcessGroupMCCL.cpp`
**严重级别**：High —— 任何"未显式设 current device + 跨机 + 第一个集合操作是 P2P"的脚本卡 60–120 s 后崩溃

本文每条结论标注【实测】或【推断】。【实测】= 直接读到的日志/源码/数值，任何人可用附带脚本复跑得到同样输出。

---

## 1. 现象【实测】

两个 rank 在两台机器上，`init_process_group(backend="mccl")` 前不调 `set_device`，第一个集合操作是 `isend/irecv`，第二个是 `all_reduce`：

```
rank0: Collective WorkMCCL(SeqNum=2, OpType=ALLREDUCE, Timeout(ms)=120000) raised async exception
       unhandled system error, MCCL version 2.11.4
rank1: [1] is setting up MCCL communicator and retrieving McclUniqueId from [0] via c10d key-value store
       by key '1', but store->get('1') got error: wait timeout after 120000ms
```

P2P 往返时间是指纹：**挂的时候 170–220 ms，通过的时候 62–66 ms**。

## 2. 根因【实测：MCCL 自己打印的 comm 归属】

用 `MCCL_DEBUG=INFO` 对比两种情况 rank1 建的两个 communicator：

| | `POLICY=none`（挂） | `POLICY=set_rank`（过） |
| --- | --- | --- |
| rank1 第 1 个 comm（P2P） | `musaDev 1 busId 24000` | `musaDev 1 busId 24000` |
| **rank1 第 2 个 comm（allreduce）** | **`musaDev 0 busId 3000`** | **`musaDev 1 busId 24000`** |
| rank1 通道 | **`1[3000] -> 0[3000]`**（两边同一 busId） | `1[24000] -> 0[3000]` |

**`POLICY=none` 时 rank1 的两个 comm 在不同的卡上。** P2P comm 在 dev 1，allreduce comm 在 dev 0。
通道 `1[3000] -> 0[3000]` 意味着 rank1 把自己当成 busId 3000 去和 rank0（也是 3000）通信——数据对不上，挂死。

## 3. 两套 device 解析从哪来【实测：源码行】

| 路径 | 代码位置 | device 来源 | `POLICY=none` 时 rank1 得到 |
| --- | --- | --- | --- |
| **P2P** | `pointToPoint()` L2953 → `initMCCLComm(key, device, …, p2pRank)` L2043 | `guessDeviceId()` L3932 → **L3952 `globalRank() % localDeviceCount_`** | **1** |
| **集合** | `collective()` L2585 → L2599 `auto device = getDevice(inputs[0]);` → L129 `return tensor.device();` | **tensor 所在卡 = current device**（没人设过 → 0） | **0** |

`POLICY=none` 的日志直接印证：`rank=1 POLICY=none current_device=0`，而 P2P comm 在 `musaDev 1`。
两者不一致 → 两个 comm 跨卡 → 死锁。

`set_rank` 把 current device 设成 1 后，两条路径都得到 1 → 一致 → 通过。

## 4. 触发条件的完整矩阵【实测，每格 ≥1 次，关键格 3 次】

| POLICY | rank0 卡 | rank1 卡 | rank1 current | 结果 |
| --- | --- | --- | --- | --- |
| `none` | 0 | 1 (guess) | **0** | ❌ 挂（3/3） |
| `set_rank` | 0 | 1 (set) | **1** | ✅ 过（3/3） |
| `set_0` | 0 | **0** | **0** | ❌ 挂 |
| `set_rank_t` | 0 | 1 (set) | **1** | ✅ 过 |
| `set_0_t` | 0 | **0** | **0** | ❌ 挂 |

**规律**：P2P 路径永远把 rank1 猜到 dev 1；只要 current device ≠ 1，集合 comm 就落在别的卡上，就挂。
`set_0` 证明"显式设了 device"本身不够——**设的值必须和 guess 的一致**。

## 5. 已排除的假设（每条都有直接证据推翻）

| 我之前的假设 | 推翻它的直接证据 |
| --- | --- |
| ~~rank1 猜到 GPU 1 是错的~~ | `set_rank` 把 rank1 **显式**设到 GPU 1 反而通过；MCCL 日志显示猜到的 `musaDev 1 busId 24000` 是 rank1 真实的卡 |
| ~~两个 rank 的 `mcclCommCounter_` / store key 对不上~~ | 用 Python 包装 store 逐条记录：**两种情况 key 完全一致**（`'0//musa//0'`、`'0//musa//0:1'`，同样顺序），P2P 阶段两边都成功 |
| ~~torchrun / 启动偏斜 / P2P 写法~~ | 去掉 torchrun 仍挂；rank1 固定晚 43 s init 两种情况都一样；2×2 二分只翻转 device 一项 |
| ~~PyTorch 上游共源~~ | 同一脚本 CUDA/NCCL **不设 device 也通过 3/3** |
| ~~RoCE 网络问题~~ | Socket 路径通过；`set_rank` 在同一 RoCE 上通过 |

## 6. 上游对照【实测行为；源码 diff 未做】

同一复现在 CUDA（H200×2，NCCL 2.28.9）上**不设 device 通过 3/3**。
上游 `ProcessGroupNCCL` 的对应逻辑能让两条路径一致。**未做**：逐行 diff（CUDA 机器只有 `.hpp`）。

## 7. 建议修复方向

`collective()` 和 `pointToPoint()` 应当用**同一个** device 解析规则。具体地，二选一：
- `collective()` 在未显式指定 device 时也走 `guessDeviceId()`（与 P2P 保持一致）；或
- `pointToPoint()` 在 `guessDeviceId()` 兜底时**拒绝**并要求显式 device，而不是带着猜测继续。

## 8. 规避（已验证 3/3）

```python
torch.musa.set_device(LOCAL_RANK)                            # 让 current device == guess 结果
dist.init_process_group(backend="mccl", ..., device_id=dev)  # 绑定后两条路径都返回 bound device
```
P2P 延迟 **175 → 63 ms**，后续 allreduce 正常。

**对训练的影响**【实测：源码级】：ms-swift Megatron 入口 `swift/megatron/utils/megatron_lm_utils.py:73`
在 `init_process_group` 前调 `set_device()` → `torch.musa.set_device(LOCAL_RANK)`（`swift/utils/torch_utils.py:174`），
**不受影响**。受影响的是绕过框架、自写跨机 P2P 且不设 device 的脚本。

## 9. 复现

`repro_minimal.py`（55 行，无 torchrun）：
```bash
# 失败：SETDEV=0（P2P 后挂 60–120 s）
# 通过：SETDEV=1
RANK=0 SETDEV=0 WORLD_SIZE=2 MASTER_ADDR=<A> MASTER_PORT=29517 BACKEND=mccl \
MCCL_IB_HCA=mlx5_4:1 MCCL_IB_GID_INDEX=3 MCCL_IB_ROCE_VERSION_NUM=2 MCCL_SOCKET_IFNAME=bond0 python repro_minimal.py
```
完整矩阵：`matrix_device_policy.py`（5 种 POLICY）。
MCCL 层证据：`mccl_trace.sh`（打出每个 comm 的 `musaDev`/`busId`）。
store 层证据：`exp3_store_wrap.py`（逐条记录 key）。

## 10. 我没做的（诚实边界）

- 上游 `ProcessGroupNCCL.cpp` 逐行 diff——CUDA 机器只有头文件。
- `mcclCommCounter_` 的实际数值没有打印——因为第 5 节已证明 store key 两边一致，这个值不再是分叉点；但如果你想看，它需要加日志重编。
- torch_musa 源码修复本身——本包是复现 + 定位 + 规避，修复由 MUSA 团队做。
