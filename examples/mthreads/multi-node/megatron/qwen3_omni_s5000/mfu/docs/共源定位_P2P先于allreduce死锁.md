# 共源定位：P2P 先于 allreduce 导致的建组死锁（MCCL 与 NCCL）

日期：2026-12-12 凌晨
机器：MUSA 10.121.32.16/.17（3.3.10，MCCL 2.11.4，torch 2.9.0.post1）；
　　　CUDA 10.10.142.231/.232（H200，NCCL 2.28.9，torch 2.9.1 / 2.8.0）

## 一句话结论

**是共源的，而且定位到了层：是 `torch.distributed` 的惰性初始化路径，不是 MCCL、不是 NCCL、不是 torchrun。**
把 P2P 放在 allreduce 之前，两边以**完全相同的方式**死锁——连 c10d store 的 key 名、超时毫秒数、崩溃顺序都一致。
绕过 torch.distributed 直接调 C API 的对照（层 C）因 ctypes 签名问题未跑通；但**用 torch 自带的 eager 初始化开关
（`init_process_group(device_id=...)`）在 MUSA 上完全修复了问题**，反向确认了缺陷在惰性建组。

## 四层剥离结果

| 层 | 做什么 | MUSA（MCCL） | CUDA（NCCL） | 一致？ |
| --- | --- | --- | --- | --- |
| **A** | torchrun + torch.distributed，**ar_first** | P2P 68 ms，allreduce 后不崩，DONE | P2P 61 ms，同 | ✅ |
| **A** | torchrun + torch.distributed，**p2p_first** | P2P 175 ms → rank0 `operation aborted`，rank1 store 超时 | P2P 151 ms → **同形态** | ✅ |
| **B** | **去掉 torchrun**，纯 `init_process_group(tcp://)`，p2p_first | P2P 176 ms → rank0 `ALLREDUCE SeqNum=2` 卡 120 s → `unhandled system error`；rank1 `store->get('1') timeout 120000ms` | P2P 151 ms → **collective timeout**；rank1 **`store->get('1') timeout`，同 key 同超时** | ✅ **逐字一致** |
| **C** | 绕过 torch.distributed，ctypes 直调 `*CommInitRank`/`*AllReduce` | 未跑通（`ncclUniqueId` 按值传 struct，ctypes 签名没对上） | 未跑通（同） | — |
| **D** | 同 B + **`device_id=` 开 eager 初始化**，p2p_first | ✅ **P2P 69 ms → allreduce → DONE**（修好了，P2P 延迟从 175 降到 69 ms） | ❌ 挂，**但 ar_first 也挂**（同处 `key '0:1'`） | ⚠️ CUDA 侧**未验证**：两台 torch 版本不同（2.9.1 vs 2.8.0），eager 协议混跑不兼容，与 p2p_first 无关 |

层 A → 层 B 的关键推理：**去掉 torchrun 后失败形态不变**，所以不是 torchrun（elastic agent）的问题。

## 失败机制（从层 B 的日志读出来）

```
rank1: [1] is setting up MCCL communicator and retrieving McclUniqueId from [0]
       via c10d key-value store by key '1', but store->get('1') got error: wait timeout after 120000ms
rank0: Collective WorkMCCL(SeqNum=2, OpType=ALLREDUCE, ...) raised async exception ... unhandled system error
```

1. `isend/irecv` 对 2-rank 世界调 P2P，torch 走**惰性初始化**：要新建一个 communicator，key 是 `'1'`（默认组是 `'0'`）。
2. 建 comm 需要 rank0 **生成 UniqueId 并通过 c10d store（TCPStore）广播**给 rank1。
3. **rank0 在广播完成前就进入了 allreduce**，allreduce 也要用这个正在建的 comm → **卡在集合操作里，永远不去写 store**。
4. rank1 等 store 超时 → 抛错；rank0 的 watchdog 120 s 后杀进程。

**缺的是一个同步**：惰性建组的 UniqueId 广播，和紧随其后的集合操作之间，没有 barrier。两边换掉的只是底层库，
torch 这层逻辑一字不差，所以失败一字不差。

> 边界：这是从日志行为推出的机制，**没有读 torch C++ 源码逐行确认**（`ProcessGroupNCCL.cpp` / `ProcessGroupMCCL.cpp`
> 里惰性建组与 `broadcastUniqueNCCLID` 的调用顺序）。层 D 的修复效果是它的间接证据。

## 这是哪个问题？和之前的三个问题什么关系

| 问题 | 关系 |
| --- | --- |
| 问题一 · RoCE 多 rank 崩溃（`stack smashing`） | **不同的 bug**。那个是 8 进程/节点下 MCCL 初始化时栈溢出，NCCL 上不出现，**MCCL 独有** |
| 问题一 · torchrun P1 的 `family 0` 错误 | **高度疑似同一个**：触发条件相同（P2P 先于 allreduce），错误链同源（bootstrap 拿到空地址）。**未验证**：需要在 MUSA 上用昨天那份 `probe_mccl32.py`（它先 allreduce 再 P2P，所以没触发）改成 p2p_first 复现 `family 0`。昨天层 A 的 p2p_first 没报 `family 0` 而是报 `operation aborted`，所以**触发 `family 0` 还需要另一个条件**（可能是 `MCCL_IB_HCA` 指定方式或 1 进程/节点的 bootstrap 路径） |
| 问题二 · 3.3.8 主机内存 CPU 读慢 | 无关 |
| 问题三 · 3.3.8 冷启动 | 已撤回，无关 |

## 修复与规避

**torch 自带的开关就能规避**（MUSA 已验证）：
```python
dist.init_process_group(backend="mccl", ..., device_id=torch.device("musa:0"))   # 开 eager 初始化
```
效果：P2P 不再惰性建组，延迟从 175 ms → 69 ms（**2.5×**），后续 allreduce 正常。
对训练的含义：**如果训练脚本里 P2P 出现在第一次 allreduce 之前**（比如流水线先于 DP 的 allreduce），就会踩这个坑；
传 `device_id` 是零成本的规避。CUDA 侧同样建议传，但本次未能验证（版本混跑）。

**也可以**：保证第一次集合操作是 allreduce（让默认组先初始化），再发 P2P——这是现有训练脚本“碰巧”没踩的原因。

## 对不同团队的含义

- **给 PyTorch**：这是一个可报的 bug——`ProcessGroup*` 惰性建组时 UniqueId 广播与后续 collective 缺同步，
  MCCL/NCCL 两个后端复现一致。复现脚本：`probe_layerB.py`（30 行，无 torchrun，纯 torch.distributed）。
  报告时应标注：MUSA 上 `device_id=` 可修复；CUDA 侧因版本混跑未验证修复。
- **给 MUSA 团队**：`stack smashing` 仍是 MCCL 独有、需要单独查；本文件这个惰性建组死锁**不是** MCCL 的问题，
  不要混进同一个单。
- **给业务**：训练启动加 `device_id`；或确保 allreduce 先于 P2P。

## 复现

```bash
# MUSA（两台容器内，各一条；无 torchrun）
RANK=0 ORDER=p2p_first bash layerB_musa.sh    # 预期：rank0 卡 ALLREDUCE 120 s 后 aborted
RANK=1 ORDER=p2p_first bash layerB_musa.sh    # 预期：rank1 store->get('1') timeout
# 修复对照
RANK=0 ORDER=p2p_first bash layerD_musa.sh    # 预期：DONE，P2P 69 ms
# CUDA（H200 宿主机）
RANK=0 ORDER=p2p_first bash layerB_h200.sh    # 预期：同形态失败
```

## 文件（`three_issues/common_root/`）

| 文件 | 层 |
| --- | --- |
| `probe_layerA.py` + `layerA_node.sh` / `layerA_node_h200.sh` + `run_layerA_in_containers.py` / `run_layerA_h200.py` | A |
| `probe_layerB.py` + `layerB_musa.sh` / `layerB_h200.sh` + `dc_layerB.py` | B |
| `probe_layerC.py` + `layerC_*.sh` + `dc_layerC.py` | C（未跑通） |
| `probe_layerD.py` + `layerD_*.sh` + `dc_layerD.py` | D |
| `ar_check_musa.sh` | 排除 allreduce 判据写错（单机 2 rank ok=True） |

## 本次踩的坑（省下次时间）
- `export A=1 B=2 torchrun ...` 一行写：`torchrun` 会被当成 `export` 的参数。命令一律写远端脚本文件。
- `docker exec ... > /tmp/x` 写的是容器内 `/tmp`，宿主机 grep 不到；日志落到 NFS 共享路径。
- node1 用 `cmd &` 起，ssh 断了就被 SIGHUP 杀；要 `setsid nohup ... &` 或 `docker exec -d`。
- `ncclCommRank` 不存在，是 `ncclCommUserRank`；`ncclUniqueId` 是按值传的 128 字节 struct。
- H200 两台 torch 版本不同（231 系统 2.9.1 / 232 用户 2.8.0），eager 初始化协议混跑不兼容，`ar_first` 也挂。
- node1 冷容器 import torch 要 ~40 s，node0 的 rendezvous 窗口要留够。
