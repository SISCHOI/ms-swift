# MCCL 跨节点三问题：定位总结报告

**日期**：2026-12-14
**战役**：Qwen3-Omni S5000 MFU 复现（`feat/qwen3-omni-s5000-mfu`，HEAD `cf6ba88`）
**时间跨度**：2026-12-10 至 12-13
**机器**：S5000 × 7（3.3.10：32.10/.15/.16/.17；3.3.8：33.20；3.3.10：33.21/.23）；H200 × 2（10.10.142.231/.232）作 CUDA 对照
**软件**：MCCL 2.11.4 / torch_musa 2.9.0.post1 / torch 2.9.0.post1（容器 `training-suite:v2.2.0`）；NCCL 2.28.9 / torch 2.9.1

---

## 0. 这三个问题是怎么冒出来的

12/10 我们在测"跨机 P2P 该按 16-rank 大组还是每对 2-rank 小组"，mccl-test 跑得好好的。
但回头看 **12/02 的训练日志**，发现同样是跨机 RoCE，torchrun 启动的训练在初始化阶段就崩了，日志里是 `*** stack smashing detected ***`——**这是问题 1b 的第一次出现，当时没查**。

12/11 决定把训练日志里的异常逐个复现。用 torchrun 重跑 12/02 的形态，除了 stack smashing，**另一个形态（1 进程/节点）报了一个不同的错** `connecting to address with family 0`——这是问题 1a。

问题 2 的来源不同：12/10 做 3.3.8 vs 3.3.10 双机对照时，发现 **3.3.8 的 Socket 路径慢 130 倍**（2.5 s vs 20 ms），而 IB 路径两边一致。追"为什么 Socket 慢"追到了驱动分配的主机内存上。

问题 3 是追问题 2 时顺手记的一条"3.3.8 冷启动超 300 秒"——**后来证明是误报，撤回**。

---

## 1. 问题 1a：PyTorch 的 `barrier()` 和 P2P 用不同规则选卡

### 1.1 怎么发现的
12/11 用 torchrun 复现 12/02 的崩溃，跑了两种形态：
- 8 进程/节点：`stack smashing`（→ 问题 1b）
- **1 进程/节点：报 `ncclSocketInit: connecting to address with family 0 is neither AF_INET nor AF_INET6` → `MCCL internal error`**

第二种形态不 crash，是死锁。当时第一反应是"MCCL 的 bootstrap 地址没填"。

### 1.2 现象
两台机器各 1 个进程，torchrun 启动，`init_process_group("mccl")` 后：
- 16 秒内 rank1 报 `store->get('1') wait timeout after 120000ms`
- rank0 被 watchdog 杀：`Collective WorkMCCL(SeqNum=2, OpType=ALLREDUCE) ... unhandled system error`
- **P2P 往返 175 ms**（正常 63 ms）——这个数字后来成了"建组出错了"的指纹

### 1.3 定位过程

**第一步：缩小变量。** 去掉 torchrun，纯 `init_process_group(tcp://)` → 还是挂。**不是 torchrun。**

**第二步：证伪"是 MCCL 独有"。** 同一份探针在 H200 上跑 → **挂了**（但这一步后来发现跑的是旧脚本，见 §1.5）。在 CUDA 上挂说明问题在 PyTorch 层，不在 MCCL。

**第三步：找翻转点。** 做 2×2 二分：`set_device` 有无 × P2P 写法 → **只有 `set_device` 一项翻转**：
| 设 `set_device` | 结果 |
| --- | --- |
| 否 | ❌ 挂 |
| 是 | ✅ 过 |

**第四步：`set_device` 到底改变了什么？** 打开 `MCCL_DEBUG=INFO`，看每个 comm 建在哪张卡上：
```
rank1:
  Init COMPLETE  musaDev 1  busId 24000     ← barrier 的 comm
  CURDEV current=0
  p2p buffers on musa:0
  Init COMPLETE  musaDev 0  busId 3000      ← P2P 的 comm
```
**同一进程，两个 comm 在两张不同的卡上。** 这就是根因的直接证据。

**第五步：源码对号。** 读 `ProcessGroupMCCL.cpp`，三个函数三种选卡规则：

| 函数 | 行 | 规则 | rank1 得到 |
| --- | --- | --- | --- |
| `barrier()` | L3991 → L3952 `globalRank() % localDeviceCount_` | **按 rank 猜** | 卡 1 |
| `pointToPoint()` | L2974 `getDevice(tensor)` | **张量所在卡** | 卡 0 |
| `collective()` | L2599 `getDevice(inputs[0])` | **张量所在卡** | 卡 0 |

rank1 的 current device 默认是 0（没人设），所以 barrier 把 comm 建到卡 1、P2P 建到卡 0。

**第六步：因果验证。** 去掉 barrier → 通过（没有"卡 1 上的 comm"了）。两边一致。

### 1.4 根因
`init_process_group` 未传 `device_id` 且未调 `set_device` 时，PyTorch 的 `barrier()` 用 `guessDeviceId()` 选卡，P2P 和集合操作用 `tensor.device()` 选卡。跨机多进程时两个规则算出不同的卡，同一进程的两个 communicator 跨卡，下一个集合操作永远对不上。

上游 `ProcessGroupNCCL.cpp` v2.9.1 和 torch_musa `ProcessGroupMCCL.cpp` v2.9.0 **逐行对应**：
- 上游 L5107 / L3947 / L3560
- torch_musa L3991 / L2974 / L2599

### 1.5 走过的弯路（必读）

| 弯路 | 怎么发现的 | 教训 |
| --- | --- | --- |
| "rank1 猜到 GPU 1 是错的" | 显式 `set_device(1)` 反而通过；barrier comm 就在卡 1 且正常 | 猜到的卡是对的，问题是两条路径不一致 |
| "store key 对不上"（从 `store->get('1')` 文字反推） | 用 Python 包装 store 逐条记录：通过和失败时 key **完全一致** | **直接观测，不从错误文本反推** |
| "CUDA 免疫，是 torch_musa 独有" | **H200 上的 `repro_minimal.py` 是旧版**，第 30 行无条件 `set_device` | **验证"不设 X"必须检查脚本本身，不能只看开关** |

### 1.6 最终证据矩阵（正确版探针，两边各 3 次）
| | MUSA | CUDA |
| --- | --- | --- |
| 不设 device | ❌ 3/3 | ❌ 3/3 |
| `set_device(LOCAL_RANK)` | ✅ 3/3 | ✅ 3/3 |
| 去掉 barrier | ✅ | ✅ |

### 1.7 对训练的影响
**不受影响**。ms-swift 入口 `megatron_lm_utils.py:73` 在 init 前调 `set_device(LOCAL_RANK)`。受影响的是绕过框架、跨机、先 `barrier()` 再 P2P、不设 device 的脚本。

---

## 2. 问题 1b：MCCL `graph/topo.cc` 的 `mcclTopoEnhance2ndNic` 栈溢出

### 2.1 怎么发现的
12/02 训练日志里的 `stack smashing detected`，12/11 用 torchrun 8 进程/节点 × 2 机稳定复现。

### 2.2 现象
16 个 rank 全部 `*** stack smashing detected ***: terminated`，exitcode −6。
日志里 `Using network IB` 和 `NET/IB : Using [0]mlx5_4:1/RoCE` 都打出来了，**然后**才崩——说明已经进了 IB 建连，不是 bootstrap 阶段。

### 2.3 定位过程

**第一步：证伪"单机也会"。** 单机 N=2/4/8 走同一张 RoCE 卡、同一套 `MCCL_*` → **0 次 smash**。所以**跨机是必要条件**。

**第二步：工具。** 容器里没 gdb、装不了。libmccl 带栈保护（`U __stack_chk_fail`），所以可以 `LD_PRELOAD` 拦截 `__stack_chk_fail`。

第一版拦截器用 `backtrace()` 打调用栈——**自己段错误了**，因为栈已经砸了，走帧链就崩。改成**只读返回地址 + `dladdr` 解析**，先在人为制造的溢出上验证（精确抓到 `victim+0x11f6`），再上真机。

**第三步：抓到地址。**
```
===== CATCH_SMASH __stack_chk_fail pid=58  libmccl.so.2+0xe06c9 =====
===== CATCH_SMASH __stack_chk_fail pid=62  libmccl.so.2+0xe06c9 =====
...（16 个 rank，两台机器，全部 +0xe06c9）
```
**16 个进程命中同一个偏移**——确定性溢出。

**第四步：偏移 → 函数名，碰壁。** `nm -D` 只能到导出符号，`+0x6dc9` 落在 `mcclReduceScatter` 之后的静态函数区。试 `nm` 不带 `-D`（读 `.symtab`）→ `no symbols`，**libmccl 的 `.symtab` 被 strip 了**。

**第五步：反汇编 + 字符串。** `objdump -d` 从 `+0xe06c9` 往前看：
```
e06b1:  mov $0x3e2, %ecx        ← 行号 994
e06bf:  jmp e0547               ← 跳到 WARN 宏
e06c4:  call __stack_chk_fail   ← canary 失败点
e06c9:  (返回地址)
e06d0:  push %rbp ...           ← 下一个函数从这里开始
```
- canary 检查在 `e06c4`，紧接着 `e06d0` 是下一个函数 → **被砸的函数结束于 `e06c9`**
- 往前找函数起始：`0xde480`（`push %rbp; push r15…`），栈帧 `sub $0x198, %rsp` = **408 字节**
- 函数里 `lea` 引用的字符串：
  ```
  0x1681e7: "graph/topo.cc"  "Error : tried to create too many nodes of t…"
  0x16896e: "mcclTopoEnhance2ndNic"  "Numa[%d] BondNic.Numa[%d] as %d"
  ```

**函数名是从它自己引用的字符串反推出来的**：`mcclTopoEnhance2ndNic`，在 `graph/topo.cc`。

### 2.4 根因
`mcclTopoEnhance2ndNic` 在格式化**第二张网卡的 NUMA/拓扑信息**（`Numa[%d] BondNic.Numa[%d] as %d`）时，写爆了 408 字节栈帧里的缓冲区。位置约 `graph/topo.cc:994`。

**为什么单机不触发**：单机所有 rank 在同一台机器，MCCL 不需要处理"跨机的第二张 NIC"。跨机 8×2 时，每个节点要为 8 个 GPU 各找一条到对端的 2nd NIC 路径，`mcclTopoEnhance2ndNic` 被调用并填充拓扑表——**这条路径只在跨机多 rank 时走到**。

### 2.5 触发条件（每条实测）
| 条件 | 必要性 | 证据 |
| --- | --- | --- |
| 跨机 | **必要** | 单机 N=2/4/8，0 次 smash |
| 8 进程/节点 | **必要** | torchrun 1 进程/节点走 1a，不 smash |
| torchrun + torch.distributed | 必要 | mpirun + mccl-test 16 rank 跨机**正常** |
| NCCL | 不触发 | H200 同形态正常 |

### 2.6 规避
改用 mpirun + mccl-test（已验证正常）；或等 MCCL 修。给 MCCL 团队的方向：检查 `mcclTopoEnhance2ndNic` 约 L994 的栈上 `char[]` 和对应 `snprintf`，建议改 `std::string` 或加长度检查。

---

## 3. 问题 2：3.3.8 驱动 `muMemAllocHost` 的内存 CPU 读慢 120×

### 3.1 怎么发现的
12/10 做 3.3.8 vs 3.3.10 双机对照，**Socket 路径**（`MCCL_IB_DISABLE=1`）32 MiB 跨机：
- 3.3.8：**2.46–2.67 s**
- 3.3.10：**18–20 ms**
- 差 130 倍，而 IB 路径两边一致（~0.93 ms）

追"Socket 为什么慢"：MCCL 的 Socket 传输用 `musaHostAlloc` 分配缓冲区（用 `LD_PRELOAD` 拦截确认，含 48 MB 的）。于是单独测驱动分配的内存。

### 3.2 现象
**最小单元**：一次 `muMemAllocHost(1 MiB)` + 一次顺序 CPU 读（`ctypes.string_at`），15 秒。

| 主机 | 驱动 | **CPU 读 1 MiB** | GPU 读 256 MiB |
| --- | --- | ---: | ---: |
| 33.20 | **3.3.8** | **373 MiB/s** | 52.9 GiB/s |
| 33.21 / 33.23 | 3.3.10 | 45,000 MiB/s | 52 GiB/s |

**CPU 差 120 倍，GPU 三台完全一致。** 这就是 Socket 慢 130 倍的直接来源：Socket 路径是 CPU 搬数据，IB 路径是 GPU DMA。

> **纠正一处记录错误**：之前的驱动版本表把 33.21/33.23 标成 3.3.8、32.15 标成 3.3.10。用 `mthreads-gmi` 核对后：**33.20 是唯一的 3.3.8**，33.21/33.23/32.10 是 3.3.10，32.15 是 5.2.0。这个错误曾导致在 33.21 上测出"正常"、差点推翻结论。

### 3.3 定位过程：逐层排除"为什么慢"

| 层 | 怎么测 | 3.3.8 | 3.3.10 | 结论 |
| --- | --- | --- | --- | --- |
| 映射属性（VMA） | `/proc/self/smaps` | `rw-s /dev/dri/renderD128`，4 kB 页，同 VmFlags | **逐字相同** | 不是映射属性 |
| 页标志 | `/proc/self/pagemap` | `0xa180…` | 相同 | 不是页标志 |
| NUMA 远端 | 读线程 pin 到 node0/node1 | 220 / 133（都慢） | 39,356 / 44,837 | 不是 NUMA |
| GPU 污染缓存 | GPU 先 H2D/D2H，再 CPU 读 | 127 → 126 → 125 | — | 不是缓存被挤 |
| **缓存本身** | 64 KiB 重复读 2000 次 | **1.05 TB/s**（L2 命中） | 156 GB/s | **内存是 cacheable 的** |
| **出缓存** | 1 MiB / 256 MiB 顺序读 | 218 / 192 | 43,719 / 1,914 | **内存控制器出来只有 ~200 MiB/s** |
| 物理页归属 | `numa_maps` | 驱动页**无 N0/N1** | 同样无 | 唯一结构差异，但不区分版本 |

**结论**：内存是 cacheable 的，缓存命中时 1 TB/s；但一旦出缓存，从内存控制器读只有 200 MiB/s。GPU 走 DMA 不受影响。**坏的是"物理页 → CPU"这条路。**

### 3.4 边界
再往下（物理页落在哪、页表 PCD/PWT 位）**需要 root 读页表**，用户态到头。这是驱动团队的活。

### 3.5 与 MCCL Socket 路径的因果
120× 和 130× 吻合，**但未闭环**：把 MCCL 的 `musaHostAlloc` 替换成 `posix_memalign` + `musaHostRegister` 的实验，因注册内存的 CPU/GPU 地址不同（`host=0x7f26… device=0x8000…`）而无效。**目前是强相关，不是已证因果。**

### 3.6 规避
不用 3.3.8；或不用 `muMemAllocHost`（改普通内存 + `muMemHostRegister`，实测 3.3.8 上注册内存读 2,437 MiB/s 正常）。但 MCCL 内部硬编码用 `musaHostAlloc`，应用层改不了。

---

## 4. 问题 3：已撤回

"3.3.8 冷启动 MCCL init 超 300 s"——12/10 晚在 33.21/.23 新容器跑 16-rank，第一个尺寸 >300 s 无输出（rc=124）。
12/11 用**一模一样的命令在 5 个全新容器重放**：2-rank 冷 4 s、16-rank 冷 8 s、原命令 3 次均 8 s 全通。
当晚卡住前刚 `kill -9` 过一组挂住的 16-rank 进程，**最可能是残留**。无法回溯证实，记为"未复现、原因不明"，**不报**。

---

## 5. 总表

| # | 问题 | 归属 | 定位深度 | 规避 | 交付物 |
| --- | --- | --- | --- | --- | --- |
| 1a | barrier 后跨机 P2P 死锁 | **PyTorch** | 源码行 L5107/L3947/L3560 | `set_device(LOCAL_RANK)` | `bugpack/ISSUE_pytorch.md` |
| 1b | 8 进程/节点 stack smashing | **MCCL** | `graph/topo.cc` `mcclTopoEnhance2ndNic` | mpirun + mccl-test | `issue1_roce_multirank/STATUS_1b.md` |
| 2 | 3.3.8 主机内存 CPU 读慢 | **驱动** | 最小单元 + 逐层排除 | 不用 3.3.8 | `issue2_hostmem_read/ISSUE_driver_338.md` |
| 3 | 冷启动超时 | — | **撤回** | — | — |

---

## 6. 交付物索引

全部在 `20261201/three_issues/`，仓库镜像 `mfu/{docs,source}/`，HEAD `cf6ba88`。

| 文件 | 内容 |
| --- | --- |
| `bugpack/ISSUE_pytorch.md` | 1a issue，每条标【实测】/【推断】 |
| `bugpack/ISSUE_torch_musa.md` | **已作废**，保留误判原因 |
| `bugpack/repro_minimal.py` | 1a 最小复现（md5 `7d24ea6c93e1`） |
| `bugpack/exp3`–`exp10` | 1a 实验脚本（store 包装、NUMA、busId、分配顺序、逐行二分） |
| `bugpack/mccl_trace2.sh` / `nccl_trace2.sh` | 1a 决定性证据：每个 comm 在哪张卡 |
| `issue1_roce_multirank/STATUS_1b.md` | 1b 根因、触发矩阵、工具链 |
| `issue1_roce_multirank/catch_smash.c` | 1b 拦截器（不走帧链版） |
| `issue1_roce_multirank/disasm_at.sh` / `identify_fn.sh` | 1b 反汇编与字符串提取 |
| `issue2_hostmem_read/ISSUE_driver_338.md` | 问题 2 issue |
| `issue2_hostmem_read/probe_min_unit.py` | 问题 2 最小单元（15 秒） |
| `issue2_hostmem_read/probe_mapping.py` / `probe_vma3.py` / `probe_why_slow.py` | 问题 2 逐层排除 |
| `nv_reference/RESULT.md` | CUDA/NCCL 对照 |

---

## 7. 方法教训

| 坑 | 代价 | 规则 |
| --- | --- | --- |
| 验证"不设 X"只看开关不看脚本 | H200 旧版偷偷 `set_device`，假结论维持半天 | **检查脚本本身** |
| 从错误文本反推机制 | "store key 对不上"是猜的，实际一致 | **直接观测** |
| `backtrace()` 在坏栈上段错误 | 拦截器第一版自己崩 | 栈坏时只读返回地址 |
| 在被占机器上做基准 | 33.21/33.23 被占，测出"正常" | **基准前确认空闲，带 load 记录** |
| 驱动版本记录错 3 处 | 把 3.3.10 当 3.3.8 测 | **从 `mthreads-gmi` 读** |
| `pkill -f` 匹配到 sshx 自己 | 远程命令自杀，输出为空 | 按 PID 杀 |
| 容器 `/tmp` ≠ 宿主机 `/tmp` | 宿主机 grep 不到 | 日志落 NFS |
| 嵌套引号经 pty 被吃 | `$(...)`、`export A=1 cmd` 静默失败 | 命令写成远端脚本文件 |

---

## 8. 仍开着的

| 项 | 卡在哪 | 谁接 |
| --- | --- | --- |
| 1a 上游修复 | 归 PyTorch | PyTorch |
| 1b MCCL 修复 | 归 MCCL | MUSA 团队 |
| 2 物理页位置 / 页表位 | 需 root | 驱动团队 |
| 2 与 Socket 路径的因果 | 替换实验无效 | 待定 |
| 16-rank 大组慢 39% 的 CUDA 同口径对照 | nccl-tests 在 H200 上挂 | 待定 |
