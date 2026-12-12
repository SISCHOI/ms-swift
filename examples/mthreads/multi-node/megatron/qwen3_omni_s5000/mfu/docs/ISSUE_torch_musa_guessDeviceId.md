# Issue：torch_musa `ProcessGroupMCCL::guessDeviceId()` 跨机时把全局 rank 当成本地 device 序号，导致 P2P 后的集合通信死锁

**组件**：torch_musa 2.9.x（容器 `training-suite:v2.2.0`，torch 2.9.0.post1，MCCL 2.11.4，driver 3.3.10）
**文件**：`torch_musa/csrc/distributed/ProcessGroupMCCL.cpp`
**严重级别**：High —— 任何"未显式设 device + 跨机 + 第一个集合操作是 P2P"的训练脚本会卡 120 s 后崩溃

## 现象

两个 rank 在两台机器上，`init_process_group(backend="mccl")` 前没有 `torch.musa.set_device()`，第一个集合操作是 `isend/irecv`，第二个是 `all_reduce`：

```
rank0: using GPU 0 as device used by this process is currently unknown ...   ← 对
rank1: using GPU 1 as device used by this process is currently unknown ...   ← 错，它在自己机器上应该用 GPU 0
rank0: p2p rtt_ms=219        ← 正常应为 ~63 ms
rank0: Collective WorkMCCL(SeqNum=2, OpType=ALLREDUCE, Timeout(ms)=120000) raised async exception
       unhandled system error, MCCL version 2.11.4
rank1: [1] is setting up MCCL communicator and retrieving McclUniqueId from [0] via c10d key-value store
       by key '1', but store->get('1') got error: wait timeout after 120000ms
```

## 根因（已读源码 + 运行时日志确认）

`ProcessGroupMCCL::guessDeviceId()`（L3932）在未绑定 device 时的兜底：

```cpp
int devIdx = globalRank() % localDeviceCount_;   // L3952
```

注释写的是 "In case the multiple processes fall into the same node, we use rank to ensure that each process
is on a different GPU"——**这个公式只在所有 rank 同处一台机器时成立**。跨机时 rank1 的 `globalRank()=1`，
在自己那台机器上被猜成 `GPU 1`，而它应该用 `GPU 0`。

之后 `pointToPoint()`（L2953）→ `initMCCLComm(key, device, …)`（L2043）→ `broadcastUniqueMCCLID()`（L1978）
用这个错的 device 构造 `deviceKey`；两个 rank 的 key 不一致，P2P 之后 `mcclCommCounter_` 推进出的 store key
对不上，rank1 等 `'1'` 永远等不到。

## 复现

最小复现见 `repro_minimal.py`（55 行，无 torchrun，`SETDEV=0` 复现 / `SETDEV=1` 规避）：

```bash
# 机器 A
RANK=0 SETDEV=0 WORLD_SIZE=2 MASTER_ADDR=<A> MASTER_PORT=29517 BACKEND=mccl \
MCCL_SOCKET_IFNAME=bond0 MCCL_IB_HCA=mlx5_4:1 MCCL_IB_GID_INDEX=3 MCCL_IB_ROCE_VERSION_NUM=2 python repro_minimal.py
# 机器 B
RANK=1 SETDEV=0 ... python repro_minimal.py
```

**可重复性**：失败 3/3，规避 3/3。
**必要条件**（逐一实测排除）：跨机（单机不触发）、未设 device、第一个集合操作是 P2P、走 RoCE（Socket 路径不触发）。

## 上游对照

同一份复现在 CUDA/NCCL（H200×2，torch 2.9.1/2.8.0，NCCL 2.28.9）上**不触发**（3/3 通过），
说明上游 `ProcessGroupNCCL` 的对应路径在 "Guessing device ID" 场景下能保持 key 一致。建议直接对照
`ProcessGroupNCCL.cpp` 的 `guessDeviceId()` 实现与 `localDeviceCount_` 的取值。

## 建议修复方向

`guessDeviceId()` 的兜底应改为**用 group-local 的 rank 在节点内的序号**，而不是 `globalRank()`；或在跨机
且未绑定 device 时直接报错，要求用户传 `device_id` / 调 `set_device`，而不是带着错误猜测继续。

## 规避（已验证）

```python
torch.musa.set_device(torch.device(f"musa:{LOCAL_RANK}"))     # 方式 1
dist.init_process_group(backend="mccl", ..., device_id=dev)   # 方式 2
```
P2P 延迟从 219 ms 降到 63 ms（3.5×），后续 allreduce 正常。

## 对训练的影响

ms-swift 的 Megatron 训练入口（`swift/megatron/utils/megatron_lm_utils.py:73`）在 `init_process_group` 之前调
`swift.utils.set_device()` → `torch.musa.set_device(LOCAL_RANK)`（`swift/utils/torch_utils.py:174`），
属于已设 device 的安全路径，**不受本问题影响**。受影响的是任何**绕过框架、直接用 `torch.distributed` 且
不设 device** 的跨机 P2P 脚本（自写探针、自定义调度、轻量 rendezvous 工具）。

## 附带

`guessDeviceId()` 的 WARNING 文案有拼写错误：`You can pecify device_id` → `specify`。
