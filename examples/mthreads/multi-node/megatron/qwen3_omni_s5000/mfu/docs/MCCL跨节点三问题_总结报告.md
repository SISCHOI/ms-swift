# MCCL 跨节点三问题：定位总结报告

**日期**：2026-12-13
**战役**：Qwen3-Omni S5000 MFU 复现（`feat/qwen3-omni-s5000-mfu`，HEAD `cf6ba88`）
**范围**：12/10–12/13 对 MCCL 跨节点通信的三个问题做的复现、定位、归因
**结论一句话**：**三个问题查清了三个，归属三个不同团队（PyTorch / MCCL / 驱动），每个都定位到了代码行或最小复现单元，都有可验证的规避。**

---

## 0. 总表

| # | 问题 | 归属 | 定位深度 | 规避 | 可提交 |
| --- | --- | --- | --- | --- | --- |
| 1a | `barrier()` 后跨机 P2P 死锁（`family 0` / `store->get('1')` 超时） | **PyTorch 上游** | ✅ 源码行（`ProcessGroupNCCL.cpp` L5107 / L3947 / L3560） | `set_device(LOCAL_RANK)` 或 `device_id=` | ✅ `ISSUE_pytorch.md` |
| 1b | torchrun 8 进程/节点 × 2 机建 RoCE 组 `stack smashing` | **MCCL** | ✅ 源码函数（`graph/topo.cc` `mcclTopoEnhance2ndNic`，约 L994） | 用 mpirun + mccl-test，或等 MCCL 修 | ✅ `STATUS_1b.md` |
| 2 | 3.3.8 驱动分配的主机内存 CPU 读慢 120× | **驱动 3.3.8** | ✅ 最小单元 + 逐层排除到物理页层；root 以下归驱动团队 | 不用 3.3.8 | ✅ `ISSUE_driver_338.md` |
| 3 | ~~3.3.8 冷启动 MCCL init 超 300 s~~ | — | **已撤回**，不复现 | — | ❌ 不报 |

---

## 1. 问题 1a：PyTorch 的 `barrier()` 与 P2P 用不同规则选卡

### 现象
跨机、不设 device、`barrier()` 先于 P2P：rank1 的 P2P 往返 175 ms（正常 63 ms），随后的 allreduce 卡 60–200 s，rank1 报
`store->get('1') wait timeout`，rank0 被 watchdog 杀。

### 根因（源码行 + 两边各自的 INFO 日志）
`init_process_group` 未传 `device_id` 时，**两个函数对"用哪张卡"的回答不一样**：

| 函数 | 上游 `ProcessGroupNCCL.cpp` v2.9.1 | torch_musa `ProcessGroupMCCL.cpp` v2.9.0 | 规则 | rank1 得到 |
| --- | --- | --- | --- | --- |
| `barrier()` | L5107 `guessDeviceId()` → `globalRank() % localDeviceCount_` | L3991 → L3952 | **按 rank 猜** | 卡 **1** |
| `pointToPoint()` | L3947 `getDevice(tensor)` | L2974 | **张量所在卡** | 卡 **0** |
| `collective()` | L3560 `getDevice(inputs[0])` | L2599 | **张量所在卡** | 卡 **0** |

rank1 的 current device 默认是 0，所以 barrier 的 comm 建在卡 1、P2P 的 comm 建在卡 0——**同一进程两个 communicator 跨两张卡**，下一个集合操作永远对不上。

MCCL 和 NCCL 的日志**形态完全一致**：
```
rank1: barrier comm → musaDev 1 / cudaDev 1     ← 猜的
       P2P comm    → musaDev 0 / cudaDev 0     ← tensor 所在
```

### 证据矩阵（两边各 3 次，正确版 `repro_minimal.py`）
| | MUSA（MCCL 2.11.4） | CUDA（NCCL 2.28.9） |
| --- | --- | --- |
| 不设 device | ❌ 3/3 | ❌ 3/3 |
| `set_device(LOCAL_RANK)` | ✅ 3/3，63 ms | ✅ 3/3，64 ms |
| 去掉 barrier | ✅ | ✅ |

### 被证伪的假设（6 条，每条附推翻证据）
rank1 猜错卡 / store key 分叉 / barrier 改 current device / busId 冲突 / tensor 分配顺序 / torch_musa 独有。
最后一条是**我自己的误判**：H200 上的 `repro_minimal.py` 曾是旧版（第 30 行无条件 `set_device`），导致"CUDA 通过"的假结果。换成正确版后 CUDA 3/3 挂。

### 对训练的影响
**不受影响**——ms-swift 入口 `megatron_lm_utils.py:73` 在 init 前调 `set_device(LOCAL_RANK)`。
受影响的是绕过框架、跨机、先 `barrier()` 再 P2P、不设 device 的脚本。

---

## 2. 问题 1b：MCCL `graph/topo.cc` 的 `mcclTopoEnhance2ndNic` 栈溢出

### 现象
torchrun + 8 进程/节点 × 2 机 + RoCE → 16 rank 全部 `*** stack smashing detected ***`，exitcode −6。

### 根因（LD_PRELOAD 拦截 + 反汇编）
| 证据 | 值 |
| --- | --- |
| `__stack_chk_fail` 返回地址 | `libmccl.so.2+0xe06c9`，**两台机器 16 个 rank 全部相同** |
| 函数起始 / 栈帧 | `0xde480` / `sub $0x198, %rsp` = **408 字节** |
| canary 检查点 | `0xe06c4`，`0xe06d0` 是下一个函数的序言 |
| 函数引用的字符串 | `"graph/topo.cc"`、`"mcclTopoEnhance2ndNic"`、`"Numa[%d] BondNic.Numa[%d] as %d"` |
| 最后一条 WARN 的行号 | `0x3e2` = **`graph/topo.cc:994`** |

**结论**：`mcclTopoEnhance2ndNic` 在格式化**第二张网卡的 NUMA/拓扑信息**时写爆了 408 字节栈帧里的缓冲区。

### 触发条件（每条实测）
| 条件 | 必要性 | 证据 |
| --- | --- | --- |
| 跨机 | **必要** | 单机 N=2/4/8 同一张 RoCE 卡，**0 次 smash** |
| 8 进程/节点 | **必要** | torchrun 1 进程/节点不 smash（走 1a） |
| torchrun + torch.distributed | 必要 | mpirun + mccl-test 16 rank 跨机**正常** |
| NCCL | 不触发 | H200 同形态正常 |

### 定位方法（可复用）
libmccl 的 `.symtab` 被 strip，`nm` 查不到静态函数名。路径是：
1. `LD_PRELOAD` 拦 `__stack_chk_fail`，**只读返回地址**（`backtrace()` 会走帧链，栈已坏会段错误——已验证）
2. `nm -D` 只能到导出符号（`+0x6dc9` 落在 `mcclReduceScatter` 之后的静态区）
3. `objdump -d` 看 canary 位置、函数边界、调用序列
4. **提取函数引用的字符串** → 反推出 `graph/topo.cc` / `mcclTopoEnhance2ndNic`

---

## 3. 问题 2：3.3.8 驱动 `muMemAllocHost` 的内存 CPU 读慢 120×

### 最小复现单元
一次 `muMemAllocHost(1 MiB)` + 一次顺序 CPU 读（`ctypes.string_at`），15 秒。

| 主机 | 驱动 | **CPU 读 1 MiB** | GPU 读 256 MiB |
| --- | --- | ---: | ---: |
| 33.20 | **3.3.8** | **373 MiB/s** | 52.9 GiB/s |
| 33.21 / 33.23 | 3.3.10 | 45,000 MiB/s | 52 GiB/s |

**CPU 差 120 倍，GPU 三台完全一致。**

> 纠正：之前的驱动版本表有 3 处错（33.21/33.23 实为 3.3.10，32.15 为 5.2.0）。核对后 **33.20 是唯一的 3.3.8 机器**，每次复现。

### 逐层排除（全实测）
| 层 | 怎么排的 | 结论 |
| --- | --- | --- |
| VMA 属性 | smaps 两边**逐字相同** | 不是映射属性 |
| 页标志 | pagemap 相同 | 不是页标志 |
| NUMA 远端 | pin 到两个 socket 都慢（220 / 133） | 不是 NUMA |
| GPU 污染缓存 | GPU 先碰再 CPU 读，速度不变 | 不是缓存被挤 |
| 缓存本身 | 64 KiB 重复读 **1 TB/s**（L2 命中），1 MiB 掉到 218 | **内存是 cacheable 的，坏的是内存控制器出来这条路** |
| 物理页归属 | `numa_maps` 上驱动页**无 N0/N1 归属** | 唯一结构差异，但 3.3.10 也一样 |

**边界**：再往下（物理页在哪、页表 PCD/PWT 位）**需要 root 读页表**，用户态到头。这是驱动团队的活。

### 与 MCCL Socket 路径的关系
MCCL 的 Socket 路径用 `musaHostAlloc`（已用 `LD_PRELOAD` 拦截确认，含 48 MB）。
3.3.8 上 32 MiB 跨机 **2.46–2.67 s**，3.3.10 **18–20 ms**，**差 130 倍**——和 120× 吻合。
**因果未闭环**：替换实验因注册内存 CPU/GPU 地址不同而无效，目前是**强相关，不是已证因果**。

---

## 4. 问题 3：已撤回

"3.3.8 冷启动 MCCL init 超 300 s"——用原命令在 5 个全新容器重放，**每次 8 秒全通**。昨晚那次卡住时刚 `kill -9` 过一组挂住的进程，最可能是残留。**不报。**

---

## 5. 交付物索引

| 文件 | 内容 | 位置 |
| --- | --- | --- |
| `bugpack/ISSUE_pytorch.md` | 1a 给 PyTorch 的 issue，每条标【实测】/【推断】 | `20261201/three_issues/bugpack/` |
| `bugpack/ISSUE_torch_musa.md` | **已标作废**，保留误判原因 | 同上 |
| `bugpack/repro_minimal.py` | 1a 最小复现（md5 `7d24ea6c93e1`，五处一致） | 同上 |
| `bugpack/exp3`–`exp10`、`mccl_trace2.sh`/`nccl_trace2.sh` | 1a 实验脚本 | 同上 |
| `issue1_roce_multirank/STATUS_1b.md` | 1b 根因、触发矩阵、工具链 | `20261201/three_issues/` |
| `issue1_roce_multirank/catch_smash.c`、`libcatch_smash.so` | 1b 拦截器 | 同上 |
| `issue1_roce_multirank/disasm_at.sh`、`identify_fn.sh` | 1b 反汇编与字符串提取 | 同上 |
| `issue2_hostmem_read/ISSUE_driver_338.md` | 问题 2 给驱动团队的 issue | 同上 |
| `issue2_hostmem_read/probe_min_unit.py` | 问题 2 最小单元（15 秒） | 同上 |
| `issue2_hostmem_read/probe_mapping.py`、`probe_vma3.py`、`probe_why_slow.py` | 问题 2 逐层排除 | 同上 |
| `nv_reference/RESULT.md` | CUDA/NCCL 对照 | 同上 |

仓库镜像：`examples/mthreads/multi-node/megatron/qwen3_omni_s5000/mfu/{docs,source}/`，分支 `feat/qwen3-omni-s5000-mfu`，HEAD `cf6ba88`。

---

## 6. 方法教训（这次踩的坑）

| 坑 | 代价 | 规则 |
| --- | --- | --- |
| **验证"不设 X 是否触发"时，只看了开关没看脚本** | H200 上旧版 `repro_minimal.py` 偷偷 `set_device`，导致"CUDA 免疫"的假结论维持了半天 | **检查脚本本身，不只看环境变量** |
| 从错误消息文本反推机制 | "store key 对不上"是从 `store->get('1')` 超时文字猜的，包装 store 直接观测后发现 key 完全一致 | **直接观测，不从消息文本反推** |
| `backtrace()` 在已坏的栈上段错误 | 拦截器第一版自己崩 | 栈已坏时只读返回地址，不走帧链 |
| 在被占用的机器上做基准 | 33.21/33.23 被别人的训练占着，测出"正常"，差点推翻真结论 | **基准前确认机器空闲，带 load 一起记** |
| 驱动版本记录有 3 处错 | 把 3.3.10 机器当 3.3.8 测 | **从 `mthreads-gmi` 读，不从记忆表读** |
| `pkill -f` 匹配到 sshx 自己 | 远程命令把自己杀了，输出为空 | 按 PID 杀，或 `pgrep` 先列再杀 |
| 容器内 `docker exec … > /tmp/x` 写的是容器 `/tmp` | 宿主机 grep 不到 | 日志落到 NFS 共享路径 |
| 嵌套引号经 pty 被吃 | `$(...)`、`export A=1 B=2 cmd` 静默失败 | 命令写成远端脚本文件 |

---

## 7. 仍开着的

| 项 | 卡在哪 | 谁接 |
| --- | --- | --- |
| 1a 上游修复 | 归 PyTorch | PyTorch |
| 1b MCCL 修复 | 归 MCCL | MUSA 团队 |
| 2 物理页位置 / 页表位 | 需 root | 驱动团队 |
| 2 与 MCCL Socket 路径的因果 | 替换实验无效，需新方法 | 待定 |
| 16-rank 大组 P2P 慢 39% 的 CUDA 同口径对照 | nccl-tests 二进制在 H200 上挂 | 待定 |
