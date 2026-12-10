# MCCL 跨节点点对点慢：根因与实测报告

> 结论先行：**慢的不是 MCCL 的算法，是驱动 3.3.8 上的"伪锁页"把 MCCL 的主机中转路径打垮了。** 换到 3.3.10，MCCL 恢复正常；同一台机器上自研 TCP 因为走 pageable 中转不受影响。
>
> 数据来源：本战役 12/01–12/10 的实测，标【实测】；由实测推得、未单独验证的标【推断】；测不了的标【开放】。
> 适用环境：4 台 MTT S5000（8×80 GiB/台）、training-suite v2.2.0（镜像 digest `01bdabb0856a`）、MUSA SDK 4.3.10、MCCL 2.11.4、torch/torch_musa 2.9.0.post1、内核 5.15.0-105、Ubuntu 22.04.5；宿主机驱动分两代（见下）。

## 一、一句话结论

| 问题 | 结论 | 性质 |
| --- | --- | --- |
| MCCL 跨节点点对点在 3.3.8 上慢 16 倍 | 驱动 3.3.8 的主机内存路径有缺陷（伪锁页），MCCL 的 Socket 传输要靠它中转 | **驱动缺陷**【实测症状 + 推断归因】 |
| 同样配置在 3.3.10 上正常 | 3.3.10 修好了这条路径 | 【实测】 |
| 为什么自研 TCP 不受影响 | 它刻意走 pageable 中转，绕开了那块坏内存 | 【实测】 |
| MCCL RoCE 在 8 rank/节点初始化必崩 | MCCL 2.11.4 自己的多进程初始化 bug，与驱动无关 | **MCCL 缺陷**【实测】 |

## 二、现象与范围

**慢的是一条具体路径**：MCCL 的跨节点（跨节点）点对点消息，用于流水线相邻 stage 之间传激活。规模是每 micro-batch 一块 32 MiB 连续张量。

**不是这些问题**（都已单独排除）：
- 不是节点内集合通信：EP 的 AllGather/ReduceScatter、DP 的参数与梯度规约一直正常，全程未改动。
- 不是网络硬件：裸 TCP 在 bond0 上 2.6 GB/s、400 GbE 口单流 1.9–2.1 GB/s；RoCE 单进程能跑出 33 GB/s。
- 不是 MCCL 的集合通信算法：AllReduce/AllGather 的 ring/tree 实现没有异常。

## 三、实测数据

### 3.1 训练进程内点对点（同一时刻、同一组 rank，5 轮取中位；单程 = 往返 ÷ 2）

探针：`qwen_p2p_unit.py`（`P2P_UNIT=1`），在真实训练的 16 个 rank 里做 MCCL 与自研 TCP 的同任务对照。

| 驱动 | 32 MiB · MCCL | 32 MiB · 自研 TCP | 8 MiB · MCCL | 8 MiB · 自研 TCP | 来源 |
| --- | ---: | ---: | ---: | ---: | --- |
| **3.3.10** | 24.7 ms | 35.1 ms | 8.2 ms | 9.6 ms | r282（12/09） |
| **3.3.8** | **404 ms** | 25.9 ms | **275 ms** | 6.9 ms | r301（12/09） |

- 3.3.8 上 MCCL 比 3.3.10 慢 **16 倍**（24.7 → 404 ms）【实测】。
- 另有一个 rank 的 32 MiB 中位数达 4.26 s（r301 的 rank 4），说明该路径在 3.3.8 上抖动极大：多数 rank 约 0.8 s，个别 rank 4–5 s【实测】。
- **自研 TCP 对驱动不敏感**：3.3.8 上 25.9 ms、3.3.10 上 35.1 ms【实测】。

### 3.2 端到端（双机冠军配置：PP2 18/30 × EP4 × DP2，每卡 64 微批，8192 token）

| 驱动 | 传输 | 稳态步时 | 来源 |
| --- | --- | ---: | --- |
| 3.3.10 | MCCL | 83.02 s（82.56/82.45/84.06） | r290 |
| 3.3.10 | MCCL | 82.23 s（81.85/81.73/83.11） | r302 |
| 3.3.10 | 自研 TCP | 82.44 s（81.61/81.49/84.23） | r291 |
| 3.3.10 | 自研 TCP | 81.61 s（81.31/80.67/82.86） | r303 |
| **3.3.8** | **MCCL** | **353.3 s / 311.3 s**（step1/step2） | r304 |
| **3.3.8** | **MCCL** | **357.6 s**（step1，复现） | r341 |
| **3.3.8** | 自研 TCP | **125.8 s / 85.1 s**（step1/step2） | r301 |

- 3.3.8 上 MCCL 端到端慢 **3.7 倍**（311 s 对 85 s），且两次独立运行一致（353 s / 357 s 的 step1）【实测】。
- 3.3.10 上两者等价：两对交错对照里 TCP 快 0.60 s（0.7–0.8%，两对同向）【实测】。
- 端到端与单跳的"矛盾"（3.3.10 上 MCCL 单跳更快、端到端却略慢）解释见 §五。

### 3.3 4 机（PP4 8/14/14/12 窗口化重算）

| 传输 | 稳态步时 | 均值 | 来源 |
| --- | --- | ---: | --- |
| 自研 TCP | 61.30 / 57.22 / 59.40 | 59.31 s | r312 |
| MCCL | 58.39 / 57.61 / 58.68 | **58.23 s** | r343 |

两次跨约 11 小时（跨窗口 ±2% 漂移），只能说**等价**。**4 机 MCCL 在 3.3.10 上可用**【实测】；此前一次未测成是机器被别的项目占用，不是 MCCL 不可用。

### 3.4 RoCE 与 Socket 的隔离测量（12/09 18:50–19:00，两节点）

| 配置 | 32 MiB 单向 | 结果 |
| --- | ---: | --- |
| MCCL **RoCE**，2 节点 × 1 rank | **1.01 ms**（33 GB/s） | 正常，`NET/IB mlx5_4:1/RoCE`，GDR 生效 |
| MCCL **RoCE**，2 节点 × 8 rank | — | **两节点均 `*** stack smashing detected ***`** |
| MCCL **Socket**，2 节点 × 1 rank | 8.48 ms（3.9 GB/s） | 正常 |

结论：**网卡和 RDMA 完全没问题**（单进程 1 ms 级），是 MCCL 在多进程共享 HCA 时的初始化缺陷，使快路径上不了训练【实测 + 归因推断】。

**补充验证（2026-12-10 11:53，两台 3.3.10 训练机上用同一探针重跑，`NNODES=2`、8 rank/节点）**：

```
node0 rc=1
  8 Using network IB
  8 *** stack smashing detected ***: terminated
  8 NET/IB : Using [0]mlx5_4:1/RoCE ; OOB bond0:10.121.32.16<0>
failed (exitcode: -6) local_rank: 0 ...
```

**RoCE 的 8 rank/节点崩溃在新驱动上同样复现**，日志在 `collect/probe_mccl32_verify_3310_2node/node0.log`。所以这条与驱动版本无关，是 MCCL 2.11.4 自身的问题。

## 四、根因

### 4.1 主因：驱动 3.3.8 的伪锁页

| 读数 | 3.3.8（.20 / .6） | 3.3.10（四台训练机） |
| --- | --- | --- |
| `is_pinned()` | True | True |
| `VmLck` / `VmPin` | **0 kB / 0 kB** | 0 kB / 0 kB |
| **CPU 读这块内存** | **66 / 69 MiB/s** | **2917–3176 MiB/s** |
| CPU 读普通 pageable | 3443 / 3447 MiB/s | 3452 MiB/s |
| 比值（pinned/pageable） | **0.02**（慢 50 倍） | 0.85–0.92 |
| D2H 128 MB（pinned） | 54.8 GB/s（**正常**） | 52–53 GB/s |

- 接口声称锁页，操作系统层面 `VmLck/VmPin` 都是 0，**CPU 访问这块内存只有 pageable 的 1/50**【实测】。
- 坏的是**主机侧 CPU 访问**这一条：D2H（GPU→host）在 3.3.8 上也是正常的 54.8 GB/s【实测】。
- 3.3.8 两台机器都坏、3.3.10 四台都好；镜像、SDK、torch_musa、内核完全相同，**唯一差别是宿主机驱动包版本**【实测】。12/02 在 3.3.8 上的历史记录（6–124 MiB/s）与今天（66/69）一致。
- 为什么归因到驱动【推断】：没有在同一台机器上做过 3.3.8↔3.3.10 的前后对照（四台都已升级，且本机没有 3.3.10 的 deb 可回滚）。依据是"唯一变量是驱动版本 + 两台 vs 四台的分组一致性"。

**进一步定位（12/10 上午，`probe_pinned_map.py`）**：这块"pinned"内存的病态不是"没锁页"，而是**被映射成了写合并（write-combining）语义**。

| 读数 | 3.3.8（.6，memlock=-1） | 3.3.10（.21） |
| --- | ---: | ---: |
| pageable：CPU 读 / 写 | 3448 / 28441 MiB/s | 3454 / 27579 MiB/s |
| **pinned：CPU 读** | **70 MiB/s** | **2947 MiB/s** |
| **pinned：CPU 写** | **27299 MiB/s（正常）** | 27296 MiB/s |
| `mlock(pinned)` | 返回成功，但 `VmLck` 仍 **0 kB** | 返回成功，`VmLck` 仍 0 kB |
| `mlock(pageable)` | 成功，`VmLck` 131 MB，读仍 3195 MiB/s | 成功，同 |

三个判据合起来指向 WC 映射：
1. **写快读慢**（27 GB/s 对 70 MiB/s）——写合并不影响 CPU 写（按批提交），但 CPU 读要逐事务取，未缓存就慢两个数量级；
2. **`mlock` 报告成功但 `VmLck` 不涨**——这些页不是普通匿名页，是驱动分配的缓冲映射进进程，锁不住；
3. 同一 API 在 3.3.10 上读 2947 MiB/s，说明 3.3.10 把它映射成可缓存的了。

因此更准确的说法是：**3.3.8 的 host pinned 分配把缓冲映射为 uncached/写合并，CPU 读退化 50 倍；3.3.10 修好了这条映射。**


### 4.1b 是"驱动"还是"机器配置"？逐项比对后排除配置

问题：两台 3.3.8 与四台 3.3.10 之间，除了驱动版本，是否还有别的机器级差异能解释这个现象？把能影响主机内存映射/锁页的配置项逐条比对（`probe_hostcfg_diff.sh`，3.3.8 的 33.6 对 3.3.10 的 33.21）：

| 配置项 | 3.3.8（33.6） | 3.3.10（33.21） | 是否相同 |
| --- | --- | --- | --- |
| 内核启动参数 | `... ro amd_iommu=off crashkernel=20G` | 完全相同 | ✅ |
| `/etc/modprobe.d/*` | `mtgpu.conf: options mtgpu dgpu_enable_rpm=0`；`drivertoolkit.conf` 屏蔽 `mt_peermem` | 完全相同 | ✅ |
| 驱动配置文件 `/etc/mtparams`、`/etc/musa.ini` | `envType: 0`；musa.ini 空 | 完全相同 | ✅ |
| 巨页 | `HugePages_Total 0`，`Hugepagesize 2048 kB` | 相同 | ✅ |
| `Max locked memory` | unlimited | unlimited | ✅ |
| `vm.overcommit_memory` / `vm.nr_hugepages` | 1 / 0 | 1 / 0 | ✅ |
| 与内存映射相关的模块参数 | `enable_cache_snooping=2`、`force_cpu_copy=N`、`dma_desc_sysmem_enable=0`、`mtgpu_page_size=0`、`GeneralNon4KHeapPageSize=0x4000` | 全部相同 | ✅ |
| 模块参数差异 | `mtgpu_fw_reboot_retry_times=2`、`mtgpu_sched_job_hang_limit_ms=-1`、`vram_lower_limit=268435456`；无 `mmu_dump`/`pcie_fabric_enable`/`app_lifecycle_blacklist` | `=0`、`=0`、`=0`；有后三个参数 | ❌ 但都是**驱动包自身的默认值**，modprobe 里没有人工设置 |

**结论：所有可查的机器级配置完全一致，唯一实质差异是驱动包版本（3.3.8-server 对 3.3.10-server）及其自带的参数默认值。** 因此这不是"机器配错了"，也不是管理员可调的开关问题——没有找到能改变这个行为的用户可配置项（`enable_cache_snooping`、`force_cpu_copy`、`mtgpu_page_size` 这些在两台上取值相同）。

**推论归属**：问题落在 `musa` 驱动包内部（host pinned 分配的映射方式；内核模块与用户态库都在这个包里），需要驱动团队定位具体是哪一处，我们这边无法用配置绕过。


### 4.1c 在第三台 3.3.8 机器上复现，并把缺陷定位到 `muMemAllocHost`

前两台 3.3.8 机器（`.20`、`.6`）都是本项目长期使用的机器，有人会问"是不是这两台机器的配置特例"。为此在 `10.121.32.4`（worker32004，**同日确认驱动 3.3.8-server**，此前从未参与本项目）用宿主侧探针复测，绕过容器直接调驱动 API（`probe_hostalloc_ctypes.py`）：

| 测量（256 MiB，同一探针、宿主直接调用） | **32004 / 3.3.8** | **33081 / 3.3.8** | **33021 / 3.3.10** |
| --- | ---: | ---: | ---: |
| `muMemAllocHost` 分配的缓冲：CPU 读 | **195 MiB/s** | **120 MiB/s** | **2037 MiB/s** |
| 同上：CPU 写 | 27289 MiB/s | 27288 MiB/s | 27267 MiB/s |
| `muMemHostRegister`（把普通内存注册为锁页）后：CPU 读 | **2024 MiB/s** | **1975 MiB/s** | 2020 MiB/s |
| 普通 malloc 内存：CPU 读 | 2027 MiB/s | 1975 MiB/s | 2056 MiB/s |

（12/10 下午追加 `worker33081`：这台机器没有 SSH 权限，是通过 k8s 上已有的 pod 跑同一探针拿到的；`worker33091` 的 `/proc/driver/musa/version` 也是 `3.3.8-server`，未跑探针。）


**识别 33.x 两台的经过**：这两台没有 SSH 权限（`mccxadmin`/`root` 均被拒），先看 k8s 节点标签 `mthreads.com/gpu.driver.version`，上面写着 3.3.8——但**标签不可信**：`worker32016` 的标签也写着 3.3.8，而它的 `/proc/driver/musa/version` 是 3.3.10（12/05 升级后标签没刷新）。最终以运行时读数为准：在节点上已有的 pod 里读 `/proc/driver/musa/version`，得 `3.3.8-server`，再用同一 pod 跑探针，结果与 32004 一致。

三个结论：

1. **问题在每一台 3.3.8 机器上都出现**：195 MiB/s（32004）、120 MiB/s（33081）、66–70 MiB/s（32.20、33.6 上通过 torch 路径测），而四台 3.3.10 都是 2.9 GB/s 量级。**四台互不相同的 3.3.8 机器都这样 → 是驱动，不是机器。**
2. **缺陷定位到 `muMemAllocHost` 这一个函数**：同一个驱动上，`muMemHostRegister`（注册已存在的普通内存）读 **2024 MiB/s**，与 3.3.10 一致。也就是说 3.3.8 的**注册路径是好的，只有分配路径**返回了写合并映射。
3. 这给出了一条**用户态绕过**：在 3.3.8 上，用"普通 malloc + `muMemHostRegister`"得到的缓冲，CPU 读速度正常（2 GB/s）。如果哪里必须用锁页缓冲，可以走这条路，不必用 `muMemAllocHost`。

**给驱动的描述可以更具体了**：3.3.8 的 `muMemAllocHost` 返回的映射是写合并/uncached（CPU 读 195 MiB/s、写 27 GB/s、`mlock` 报告成功但 `VmLck` 不涨），而同一版本的 `muMemHostRegister` 返回正常可缓存映射。期望：让 `muMemAllocHost` 也返回可缓存映射（3.3.10 已如此）。

**尚未验证**【开放】：torch_musa 的 `pin_memory` 是否就调 `muMemAllocHost`（从行为推断是，但没有读源码确认）；MCCL 的跨节点缓冲区用的是哪条路径（如果是 `muMemHostRegister`，那 3.3.8 上 MCCL 慢就不该归因到伪锁页——但实测 MCCL 确实慢 16 倍，说明它很可能也走 `muMemAllocHost` 或等价路径）。

### 4.2 MCCL 为什么被拖垮

MCCL 的跨节点 Socket 传输要靠"锁页主机内存"做中转：GPU →（D2H）→ 锁页缓冲 → 网络 → 对端锁页缓冲 →（H2D）→ GPU。伪锁页让其中**两次 CPU 侧访问**退化 50 倍，32 MiB 消息因此从 26 ms 级掉到 404 ms 级。

自研 TCP 之所以不受影响：它在 12/02 就实测发现"锁页是假的"，**刻意改成 pageable 中转**（1775 MiB/s → 3.4 GB/s 这一档），所以跨 3.3.8/3.3.10 两代驱动都能跑【实测】。

### 4.3 次因（独立问题）：RoCE 多进程初始化崩溃

- 2 节点 × 1 rank：正常（RTT 2.3 ms，32 MiB 1.01 ms）。
- 8 rank/节点：`stack smashing detected`；换 HCA（`mlx5_4` → `mlx5_bond_0`）→ `operation aborted`；关 GDR 无效；4 rank/节点也崩。
- 这是 MCCL 2.11.4 的 bug，与驱动版本无关【实测 + 归因推断】。


### 4.4 伪锁页与 RoCE 崩溃是两个独立缺陷，但有一个人会问到的关系

| | 伪锁页 | RoCE 8 rank/节点崩溃 |
| --- | --- | --- |
| 表现 | 内存被映射成写合并：CPU 读 67 MiB/s（写正常 27 GB/s） | 初始化阶段进程崩溃（`stack smashing detected`，exitcode -6） |
| 触发条件 | 驱动 3.3.8；任何 CPU 访问该缓冲 | 8 rank/节点；**两代驱动都复现**（12/02 在 3.3.8、12/10 在 3.3.10） |
| 影响面 | 所有主机中转路径（MCCL Socket、gloo、PyTorch staging） | 只有 RoCE/RDMA 路径 |
| 责任 | `musa` 驱动包 | MCCL 2.11.4 |

**有没有关系**：功能上相互独立，证据是——
1. RoCE 的快路径在 3.3.8 上**是好的**：1 rank/节点时 32 MiB 只要 **1.01 ms（33 GB/s）**。也就是说 MCCL 自己注册的 RDMA 缓冲没有被"伪锁页"影响（它用驱动侧的注册路径，不走 torch 的 `pin_memory`）。
2. 反过来，伪锁页也不是 RoCE 崩溃的原因：崩溃发生在初始化阶段（连数据都没传），而且是 `stack smashing`——栈溢出，不是注册失败。

**但两者会互相掩盖**：如果 MCCL 的 RoCE 初始化 bug 修好了，跨节点就会走 RDMA，而 RDMA 要求真锁页内存；届时需要确认 3.3.8 上 MCCL 注册的缓冲是否真被锁定。这一点【开放】，因为现在 RoCE 在训练规模下起不来，测不到那一步。

## 五、为什么"单跳更快"的 MCCL 在 3.3.10 上端到端反而略慢

单跳测的是**延迟**（ping-pong、串行等待），端到端测的是**重叠**：

- 自研 TCP 把发送/接收放在后台线程，接收线程提前把数据落到显存，传输与主线程计算重叠；
- MCCL 的点对点调用与计算在同一流上，调度器要等到它完成才能继续。

所以 3.3.10 上 MCCL 单跳 24.7 ms 优于 TCP 的 35.1 ms，端到端却慢 0.60 s【实测 + 机制推断】。**这也说明：换传输的收益取决于重叠能力，不只是带宽/延迟。**

## 六、影响

1. **3.3.8 的两台机器不适合跑跨节点训练**（除非只用我们这条 pageable TCP）：MCCL 端到端慢 3.7 倍。
2. **3.3.10 的四台训练机不受影响**：MCCL 点对点可用（双机 82–83 s、4 机 58.2 s），与自研 TCP 等价。
3. **RoCE 这条路在当前 MCCL 版本下进不了训练**（8 rank/节点必崩），所以跨节点只能走 Socket 或自研 TCP。

## 七、给 MThreads 的两条可复现问题

### 问题 1：3.3.8-server 驱动的锁页主机内存路径退化

- 现象：`pin_memory=True` 的张量 `is_pinned()` 为 True，但 `VmLck/VmPin` 为 0；**CPU 读 66–70 MiB/s、CPU 写 27 GB/s**（pageable 读 3.4 GB/s、写 28 GB/s），D2H 正常（54.8 GB/s）。
- 判据：写快读慢 + `mlock()` 返回成功但 `VmLck` 不涨 → 缓冲被映射成写合并（uncached）语义，且不是普通匿名页。
- 复现：`probe_pinned_map.py`（单卡，约 40 秒，同时给 CPU 读写带宽与 mlock 行为）与 `probe_pinned_now.py`；在 3.3.8 机器上跑，与 3.3.10 同一镜像对照。
- 期望：把 host pinned 分配映射为可缓存（像 3.3.10 那样），或明确文档化"该内存不可被 CPU 读"。
- 影响：所有依赖锁页中转的通信路径（MCCL Socket、gloo、PyTorch 默认主机中转）退化 50 倍。

### 问题 2：MCCL 2.11.4 的 IB/RoCE 传输在单节点多进程时初始化崩溃

- 现象：8 rank/节点 `*** stack smashing detected ***`；换 HCA 变 `operation aborted`；4 rank/节点亦崩；2 节点 × 1 rank 正常（RTT 2.3 ms）。
- 复现：`bash source/run_probe_mccl32.sh`（8 rank/节点，约 1 分钟）；对照 `bash source/run_probe_xnode.sh`（2 节点 × 1 rank，正常）。
- 影响：快的 RDMA 路径无法用于训练；跨节点只能退到 Socket/TCP。

## 八、复现方法（本机）

```bash
R=/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201

# 1) 点对点单测（训练进程内，MCCL 与自研 TCP 同任务对照）
#    在冠军配置上加 P2P_UNIT=1，跑 1 步即可；日志里出现
#    QWEN_P2P_UNIT {"mccl_32MiB": {...}, "tcp_32MiB": {...}, "rank": ...}
cd $R && env ... P2P_UNIT=1 STEPS=1 P2P_TRANSPORT=tcp NODE_RANK=<0|1> bash source/launch_pp.sh
python3 $R/source/parse_p2p_unit.py <trial>          # 解析成表

# 2) 伪锁页复测（单卡 30 秒）
docker run --rm --runtime=mthreads --network=host -e MTHREADS_VISIBLE_DEVICES=0 \
  -v $R:/repro <image> -c 'cd /repro/source && python3 probe_pinned_now.py'

# 3) MCCL RoCE 崩溃复现（两节点各一次）
bash $R/source/run_probe_mccl32.sh     # 8 rank/节点 → stack smashing
bash $R/source/run_probe_xnode.sh      # 2 节点×1 rank → RTT 2.3 ms
```

**判读传输只认证据行**：
- MCCL：`QWEN_P2P_TRANSPORT=mccl: pipeline p2p left on torch.distributed (MCCL)`，且**没有** `QWEN_P2P_IMPL`
- 自研 TCP：`QWEN_P2P_IMPL rank r: isend=qwen_tcp_p2p.tcp_isend` + `QWEN_TCP_MESH rank r: ready; rail=...`

## 九、证据路径

| 内容 | 路径 |
| --- | --- |
| 点对点单测数据 | `trials/r282_p2p_unit`、`trials/r301_pp2_338_tcp`（日志内 `QWEN_P2P_UNIT {...}`） |
| 端到端双机 | `trials/r290_mccl_1`、`r302_mccl_3`、`r291_tcp_1`、`r303_tcp_3` |
| 端到端 3.3.8 | `trials/r301_pp2_338_tcp`、`r304_pp2_338_mccl`、`r341_338_mccl_c` |
| 端到端 4 机 | `trials/r312_pp4_tcp`、`r343_pp4_mccl_b` |
| 伪锁页 | `probe_pinned_now.py`；账本 §22（含四台逐机表） |
| 启动前 GPU 快照（证明干净） | `trials/<trial>/before_launch.node{0,1}.gmi` |
| 完整过程记录 | `结构展开账本.md` §21–§23、`优化实验记录.md` 12/09–12/10、`报告_MCCL_vs_TCP_复现与结论.md` |

## 十、边界（什么可以说、什么不能说）

- **可以说**：在 3.3.8-server 上，MCCL 跨节点点对点比 3.3.10 慢 16 倍、端到端慢 3.7 倍；同一台机器上自研 TCP 不受影响；RoCE 在 8 rank/节点必崩。
- **不能说**："MCCL 性能差"。MCCL 的集合通信一直正常；慢的是"跨节点 + 32 MiB 级 + 锁页中转"这一条路径在旧驱动上的表现。
- **不能说**：把 3.3.8 换成 3.3.10 就能让 MCCL 在 RoCE 上可用——那是 MCCL 的初始化 bug，换驱动不解决。
- **未验证**：3.3.10 上 MCCL 的 RoCE 路径是否可用于训练（8 rank/节点仍崩，未测其他绕过方式）；3.3.8 上 MCCL 端到端慢的逐项拆解（只到"单跳 404 ms × 2 跳 × 64 微批"的算术一致）。
