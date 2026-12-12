# Issue：`ProcessGroupNCCL`/`ProcessGroupMCCL` 的 `barrier()` 与 P2P/集合操作用不同规则选卡，未设 device 时同一进程的两个 communicator 跨卡死锁

**归属**：**PyTorch 上游**（`torch/csrc/distributed/c10d/ProcessGroupNCCL.cpp`），MCCL 后端同样受影响（`torch_musa/csrc/distributed/ProcessGroupMCCL.cpp`，两边代码逐行对应）。
**版本**：PyTorch 2.9.0 / 2.9.1（CUDA，NCCL 2.28.9）；torch 2.9.0.post1 + torch_musa 2.9.0（MCCL 2.11.4）
**环境**：H200×2（原生 IB）；S5000×2（RoCE）。两边各自单版本、无混跑。
**日期**：2026-12-12

每条结论标【实测】或【推断】。所有脚本在 `three_issues/bugpack/`。

---

## 1. 根因（一句话）

`init_process_group` 未传 `device_id` 且未调 `set_device` 时，**`barrier()` 用 `guessDeviceId()`（按 rank 算）选卡，`pointToPoint()` 和 `collective()` 用 `tensor.device()`（= current device，默认 0）选卡。**
跨机多进程时 rank1 的 current device 是 0、`guessDeviceId()` 算出 1，于是 barrier 的 comm 在卡 1、P2P 的 comm 在卡 0。同一进程两个 communicator 跨两张卡，下一个集合操作永远对不上，60–200 s 后 `store->get('1')` 超时。

## 2. 两套选卡规则【实测：源码，上游 v2.9.1 与 torch_musa v2.9.0 对应行】

| 函数 | 上游 `ProcessGroupNCCL.cpp` v2.9.1 | torch_musa `ProcessGroupMCCL.cpp` v2.9.0 | 规则 | rank1 得到 |
| --- | --- | --- | --- | --- |
| `barrier()` | L5107 `barDevIdx = guessDeviceId();` → `globalRank() % localDeviceCount_` | L3991 → L3952 | **按 rank** | **1** |
| `pointToPoint()` | L3947 `auto device = getDevice(tensor);` | L2974 | **张量所在卡** | **0** |
| `collective()` | L3560 `auto device = getDevice(inputs[0]);` | L2599 | **张量所在卡** | **0** |

`getDevice()` 两边都是 `return tensor.device();`。`tensor.device()` 在用户写 `device="cuda"`/`"musa"`（不带 index）时等于 current device。

## 3. 决定性证据：两个 comm 在不同卡上【实测：MCCL/NCCL 各自的 INFO 日志】

**MUSA（rank1）**：
```
Init COMPLETE  rank 1  musaDev 1  busId 24000     ← barrier 的 comm
CURDEV after barrier current=0
CURDEV p2p buffers on musa:0
Channel 00 : 0[3000] -> 1[3000]                   ← P2P comm：rank1 自称 busId 3000
Init COMPLETE  rank 1  musaDev 0  busId 3000      ← P2P 的 comm
```

**CUDA（rank1，同一探针）**：
```
using GPU 1 as device ...                         ← barrier 走 guess
Init COMPLETE  rank 1  cudaDev 1  busId 2a000     ← barrier 的 comm
CURDEV after barrier current=0
CURDEV p2p buffers on cuda:0
Init COMPLETE  rank 1  cudaDev 0  busId 19000     ← P2P 的 comm
```

**两边形态完全一致。** `set_device(LOCAL_RANK)` 后，两边 rank1 的所有 comm 都回到卡 1，通过。

## 4. 复现矩阵（正确版 `repro_minimal.py`，两边各 3 次）【实测】

| | MUSA（MCCL） | CUDA（NCCL） |
| --- | --- | --- |
| 不设 device | ❌ **3/3** | ❌ **3/3** |
| `set_device(LOCAL_RANK)` | ✅ **3/3**，P2P 63 ms | ✅ **3/3**，P2P 64 ms |

挂时 P2P 往返 170–220 ms（惰性建组出错），通过时 62–66 ms。

## 5. 因果证据：barrier 是必要条件【实测：EXP6，两边一致】

| 顺序（都不设 device） | MUSA | CUDA |
| --- | --- | --- |
| barrier → P2P → allreduce | ❌ | ❌ |
| **P2P → allreduce（无 barrier）** | ✅ | ✅ |

去掉 barrier 就没有"卡 1 上的第一个 comm"，P2P 和 allreduce 都在卡 0，一致，通过。

## 6. 其他已测变量（两边一致）【实测：EXP2 / EXP5 / EXP9 / EXP10】

| 变量 | 结果 |
| --- | --- |
| 显式 `set_device(0,0)` / `(0,2)` / `(1,0)` | ❌ 全挂——不是"任意不同卡"，**barrier comm 和 P2P comm 必须同卡** |
| tensor 在 barrier 之前/之后分配 | 无影响，全挂 |
| init 前调 `current_device()`、构造 `torch.device` 对象 | 无影响 |
| init timeout 40 s / 120 s | 无影响 |

## 7. 被推翻的假设（含我自己的一次误判，全部列出）

| 假设 | 推翻证据 |
| --- | --- |
| ~~rank1 猜到 GPU 1 是错的~~ | `set_device(1)` 通过；barrier comm 就在卡 1 且正常 |
| ~~store key / `mcclCommCounter_` 两边对不上~~ | EXP3 包装 store 逐条记录：key 完全一致 |
| ~~barrier 改了 current device~~ | EXP4：barrier 前后 current 都是 0 |
| ~~两台机器 0 号卡同 busId 冲突~~ | EXP5 `(0,2)` 不同槽位也挂 |
| ~~tensor 分配顺序~~ | EXP9 三格全挂 |
| ~~torch_musa 独有、CUDA 免疫~~ | **H200 上的 `repro_minimal.py` 是旧版，第 30 行无条件 `set_device`**，所以"CUDA 不设 device 通过 3/3"是假结果。换成正确版后 CUDA **3/3 挂** |

## 8. 修复建议（上游）

`ProcessGroupNCCL::pointToPoint()` 和 `collective()` 在 `tensor.device()` 无 index 时应回退到 `guessDeviceId()`，与 `barrier()` 一致；或 `barrier()` 改用 `tensor.device()` 的同一规则。两处取其一即可消除跨卡。

torch_musa 的 `ProcessGroupMCCL` 是同一份代码的移植，上游修了之后同步。

## 9. 规避（两边各验证 3/3）

```python
torch.cuda.set_device(LOCAL_RANK)        # 或 torch.musa.set_device(LOCAL_RANK)
dist.init_process_group(..., device_id=dev)
```
**训练不受影响**【实测：源码级】：ms-swift 入口 `megatron_lm_utils.py:73` 在 init 前调 `set_device(LOCAL_RANK)`。
受影响的是绕过框架、跨机、先 `barrier()` 再 P2P、不设 device 的脚本。

## 10. 实验脚本索引

| 实验 | 脚本 | 回答 |
| --- | --- | --- |
| 最小复现 | `repro_minimal.py` | 能否稳定复现（`SETDEV=0`/`1`） |
| EXP3 | `exp3_store_wrap.py` | store key 是否分叉 |
| EXP4 | `exp4_current_device.py` / `_cuda.py` | barrier 是否改 current device |
| EXP5 | `exp5_busid.py` | 任意不同卡是否都行 |
| EXP6 | `exp6_barrier.py` / `_cuda.py` | barrier 是否必要（因果） |
| EXP9 | `exp9_alloc_order.py` | tensor 分配顺序 |
| EXP-MCCL | `mccl_trace2.sh` / `nccl_trace2.sh` | 每个 comm 在哪张卡（**决定性**） |

## 11. 没做的

- `mcclCommCounter_` / `ncclCommCounter_` 实际值未打印——EXP3 已证明不是分叉点。
- 修复补丁本身——归 PyTorch 上游。
