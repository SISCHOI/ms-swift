# Double-check 结果：不是 PyTorch bug，是 torch_musa（ProcessGroupMCCL）的缺陷

日期：2026-12-12
对照机器：MUSA 10.121.32.16/.17（S5000，driver 3.3.10，MCCL 2.11.4，torch 2.9.0.post1）；
　　　　　CUDA 10.10.142.231/.232（H200，NCCL 2.28.9，torch 2.9.1 / 2.8.0）

## 结论（修正昨晚）

**昨晚的"PyTorch 共源 bug"结论撤回。** 用最小复现在两边各做 3 次重复：

| `torch.<dev>.set_device()` 先于 `init_process_group` | MUSA（MCCL） | CUDA（NCCL） |
| --- | --- | --- |
| **否** | ❌ **0/3 通过**，P2P 170–183 ms 后死锁 | ✅ **3/3 通过** |
| **是** | ✅ **3/3 通过**，P2P 63 ms | ✅ 2/2 通过 |

同一份代码、同一套顺序、同一类跨机 RoCE/IB 环境：**CUDA 两种情况都通过，MUSA 只在不设 device 时死锁。**
上游 `ProcessGroupNCCL` 能处理 "Guessing device ID" 这条路径；**torch_musa 的 `ProcessGroupMCCL` 处理不了**。
⇒ 缺陷归属 **torch_musa / MUSA 团队**，不是 PyTorch。

## 触发条件（三个同时满足）

1. **跨机**两个 rank（单机 2 进程、loopback、Socket 路径都不触发——已逐一排除）
2. **`init_process_group` 之前没有 `set_device`**（torch 会打 `Guessing device ID based on global rank`）
3. **第一个集合操作是 P2P**（`isend/irecv`），不是 allreduce（P2P 触发惰性建 2-rank comm）

## 失败指纹

```
rank0: p2p rtt_ms=172–183            ← 正常应为 ~63 ms，这个数字说明惰性建组出错了
rank0: Collective WorkMCCL(SeqNum=2, OpType=ALLREDUCE) ... raised async exception
       unhandled system error, MCCL version 2.11.4      ← 卡 120 s 后被 watchdog 杀
rank1: [1] is setting up MCCL communicator and retrieving McclUniqueId from [0]
       via c10d key-value store by key '1', but store->get('1') got error: wait timeout after 120000ms
```

## 已排除的干扰项（每一项都实测过）

| 嫌疑 | 怎么排除 | 结果 |
| --- | --- | --- |
| torchrun | 去掉 torchrun，纯 `init_process_group(tcp://)` | 仍失败 → 不是 torchrun |
| 启动时序偏斜 | rank1 延迟 40 s / rank0 延迟 40 s | 都通过 → 不是时序 |
| P2P 写法（同 buffer / 无 barrier） | 2×2 严格二分 | 翻转点只有 set_device |
| IB/RoCE 本身 | Socket 路径（`MCCL_IB_DISABLE=1`） | **通过** → RoCE 是必要条件之一 |
| 单机 | 同机 2 卡 | 通过 → 跨机是必要条件 |
| allreduce 判据 | 修为 `sum(1..WORLD)`，单机验证 `ok=True` | 判据本身不是问题 |
| 我的驱动 | 两套独立驱动（昨晚 dc_layerB / 今天 dc_repro_musa） | 同探针同结果 |

## 源码定位（torch_musa 2.9.x，`torch_musa/csrc/distributed/ProcessGroupMCCL.cpp`，容器内路径 `/usr/local/lib/python3.12/site-packages/torch_musa/csrc/distributed/`）

已读到的调用链（行号为该容器内文件）：

| 步骤 | 函数 / 位置 | 做什么 |
| --- | --- | --- |
| ① | `ProcessGroupMCCL::pointToPoint()` **L2953** | 单个 P2P：`key = getKeySendRecv(rank_, peer)`，`p2pRank = rank_ <= peer ? 0 : 1` |
| ② | `getMCCLComm(key)` **L2250** | 按 key 查 cache，没有 → `initMCCLComm(key, device, opType, p2pRank, …)` |
| ③ | `initMCCLComm()` **L2043** | `usedDeviceIdxs_.insert(device.index())`；rank0 或 p2pRank==0 时 `mcclGetUniqueId`；然后 `broadcastUniqueMCCLID(&mcclID, singleP2POp=true, deviceKey=key, p2pRank)` **L2157** |
| ④ | `broadcastUniqueMCCLID()` **L1978** | **分叉点**：`isSingleP2POp ? storeKey = p2pKey : storeKey = std::to_string(mcclCommCounter_++)` |
| ⑤ | 之后 allreduce → `Collective()` → `getKeyFromDevice(device)` → `initMCCLComm(..., singleP2POp=false)` | 走 `mcclCommCounter_++` 分支；rank1 去 `store->get('1')` |
| ⑥ | `guessDeviceId()` **L3932** | 未设 device 时的兜底：`globalRank() % localDeviceCount_`，并打 WARNING；`localDeviceCount_` 在 **L717** 由 `c10::musa::device_count()` 赋值 |

**运行时证据**【实测，`TORCH_CPP_LOG_LEVEL=INFO`，失败用例，两 rank 对照】：

```
rank0: [W] ProcessGroupMCCL.cpp:3953  using GPU 0 as device used by this process is currently unknown ...
rank0: [I] ProcessGroupMCCL.cpp:2163  broadcast unique ID through store took 0.08 ms      ← P2P comm
rank0: [I] ProcessGroupMCCL.cpp:2163  broadcast unique ID through store took 0.08 ms      ← allreduce comm, 写 key '1'
rank1: [W] ProcessGroupMCCL.cpp:3953  using GPU 1 as device used by this process is currently unknown ...   ← 错
rank1: [I] ProcessGroupMCCL.cpp:2163  broadcast unique ID through store took 374.33 ms
rank1: [I] ProcessGroupMCCL.cpp:2163  broadcast unique ID through store took 0.42 ms
rank1: RuntimeError: ... store->get('1') got error: wait timeout after 60000ms
```

**根因（实测）**：`guessDeviceId()` L3952 的兜底公式是 `globalRank() % localDeviceCount_`。
该公式**只在所有 rank 同处一台机器时成立**（源码注释原话："In case the multiple processes fall into the same node"）。
**跨机时 rank1 在自己的机器上被猜成 `GPU 1`**，而它应当用 `GPU 0`；两个 rank 的 `deviceKey` 因此不一致，
P2P 之后 `mcclCommCounter_` 推进的 key 两边对不上，allreduce 的第 3 次广播 rank1 永远等不到 `'1'`。

这同时解释了全部四个观测：**单机不触发**（公式此时正确）、**`set_device` 修复**（不再走 guess）、
**`device_id` 修复**（`getBoundDeviceId()` 直接返回）、**CUDA 不触发**（上游 `ProcessGroupNCCL` 在同样场景下
保持 key 一致——两边源码 diff 未做，见下）。

**与上游的关系**【实测】：同一份复现在 CUDA/NCCL 上**不挂**（3/3 + 2/2），说明上游 `ProcessGroupNCCL` 的
对应逻辑在"Guessing device ID"路径下能保持 key 一致。**两边源码 diff 未做**：CUDA 机器上只有
`ProcessGroupNCCL.hpp`，没有 `.cpp`。这是提交给 MUSA 团队时请他们直接对照的点。

任一即可：
```python
torch.musa.set_device(torch.device(f"musa:{LOCAL_RANK}"))           # 方式 1
dist.init_process_group(backend="mccl", ..., device_id=dev)         # 方式 2（eager 初始化）
```
效果：P2P 延迟 **175 → 63 ms（2.8×）**，后续 allreduce 正常。

**对训练脚本的要求**：任何在**第一次 allreduce 之前**发起跨机 P2P 的路径（典型是流水线调度里
`send_forward` 早于 DP 的 allreduce），如果没设 device，就会踩这个坑。现有训练脚本没踩，是因为
torchrun 会设 `LOCAL_RANK` 对应的 device、且 allreduce 通常先发生。

## 两个 bug 的最终归属

| 缺陷 | 归属 | 状态 |
| --- | --- | --- |
| ① 无 set_device + 跨机 + P2P 先于 allreduce → 惰性建组死锁 | **torch_musa** | 本文件；最小复现 `repro_minimal.py` |
| ② 8 进程/节点建 RoCE 组 `stack smashing` | **MCCL** | 已独立复现（12/11），NCCL 不出现 |
| ~~PyTorch 共源 bug~~ | — | **撤回** |

## 交付物

| 文件 | 用途 |
| --- | --- |
| `repro_minimal.py` | **最小复现**，单文件 55 行，无 torchrun。`SETDEV=0` 复现，`SETDEV=1` 或 `EAGER=1` 规避 |
| `repro_xnode_musa.sh` / `dc_repro_musa.py` | MUSA 跨机驱动（容器 + sshd），带 `SKEW_S` / `USE_IB` / `SETDEV` 开关 |
| `repro_xnode_h200.sh` / `dc_repro_h200.py` | CUDA 跨机驱动（宿主机） |
| `run_single_machine.sh` / `matrix_single_musa.sh` | 单机矩阵（证明单机不触发） |
| `probe_bisect.py` / `probe_strict_bisect.py` | 二分工具（2×2 翻转点定位） |
| `logs/` | 全部原始日志（NFS：`three_issues/bugpack/logs/`） |

## 复现命令

```bash
# MUSA，两台机器的容器内各一条（无 torchrun）
# 复现（挂）：
RANK=0 SETDEV=0 WORLD_SIZE=2 MASTER_ADDR=<A> MASTER_PORT=29517 BACKEND=mccl MCCL_IB_HCA=mlx5_4:1 MCCL_IB_GID_INDEX=3 MCCL_IB_ROCE_VERSION_NUM=2 MCCL_SOCKET_IFNAME=bond0 python repro_minimal.py
RANK=1 SETDEV=0 ... python repro_minimal.py
# 规避（通过）：改 SETDEV=1，或加 EAGER=1
# CUDA 对照（通过）：
RANK=0 SETDEV=0 ... BACKEND=nccl NCCL_SOCKET_IFNAME=bond0 NCCL_IB_HCA=mlx5_0,mlx5_1,... python repro_minimal.py
```

## 自验收

- [x] MUSA 失败复现 **3/3**，规避验证 **3/3**
- [x] CUDA 同代码 **3/3 + 2/2 通过**（反证非 PyTorch）
- [x] 单机 / Socket / torchrun / 时序 / 写法 五个干扰项逐一实测排除
- [x] 翻转点由 2×2 严格二分确定，只有一个变量
- [x] 最小复现单文件，无 torchrun，两平台通用
- [x] 四台机器清理：8 卡空闲、进程 0
- [x] 源码定位到函数与行：`pointToPoint` L2953 → `initMCCLComm` L2043 → `broadcastUniqueMCCLID` L1978；**`guessDeviceId` L3952 兜底公式 `globalRank() % localDeviceCount_` 即缺陷点**
- [x] 运行时证据：`guessDeviceId` 在 rank1 上返回 **GPU 1**（应为 0），两 rank 各广播 2 次后 key 分叉，rank1 等 `'1'` 超时 —— 根因实测确认
- [ ] **未做**：与上游 `ProcessGroupNCCL.cpp` 的逐行 diff（CUDA 机器无 .cpp）；建议 MUSA 团队直接对照 `guessDeviceId` 的兜底公式
