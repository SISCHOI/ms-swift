# Issue：3.3.8 驱动 `muMemAllocHost` 分配的 host 内存，CPU 读带宽只有正常 DRAM 的 1/120

**组件**：MUSA 驱动 `3.3.8-server`（`mtgpu`）
**文件/接口**：`muMemAllocHost` 的内核实现
**环境**：H3C UniServer R5500 G6，AMD EPYC 9T34，kernel 5.15.0-105，`amd_iommu=off`，THP=madvise
**日期**：2026-12-13

每条结论标【实测】或【推断】。所有脚本在 `three_issues/issue2_hostmem_read/`，宿主机直跑，不需要容器/torch/root。

---

> **2026-12-14 修正**：见文末 §7。问题不在"3.3.8 版本"，在 **`mtgpu/3.3.8-server` 的一个旧 dkms 构建**。

## 1. 最小复现单元【实测】

一次 `muMemAllocHost(1 MiB)` + 一次顺序 CPU 读（`ctypes.string_at`）。就这么多。

| 主机 | 驱动 | **CPU 读 1 MiB** | GPU 读 256 MiB（同 API 分配） |
| --- | --- | ---: | ---: |
| 10.121.33.20 | **3.3.8** | **373 MiB/s** | 52.9 GiB/s |
| 10.121.33.21 | 3.3.10 | 45,143 MiB/s | 52.2 GiB/s |
| 10.121.33.23 | 3.3.10 | 46,531 MiB/s | 52.8 GiB/s |

**CPU 差 120 倍，GPU 三台完全一致。** 复现脚本：`probe_min_unit.py`（15 秒）。

> 注：此前的记录把 33.21/33.23 误标为 3.3.8、32.15 误标为 3.3.10。用 `mthreads-gmi` 核对后：**33.20 是唯一的 3.3.8 机器**，33.21/33.23/32.10 是 3.3.10，32.15 是 5.2.0。上表为核对后的数据。

## 2. 慢的是哪一层——逐层排除【实测】

| 层 | 怎么测 | 3.3.8（33.20） | 3.3.10（33.21） | 结论 |
| --- | --- | --- | --- | --- |
| VMA 属性 | `/proc/self/smaps` | `rw-s /dev/dri/renderD128`，4 kB 页，`VmFlags: rd wr sh mr mw me ms dc de dd sd mm` | **逐字相同** | 不是映射属性 |
| 页标志 | `/proc/self/pagemap` | `0xa180000000000000` | **相同** | 不是页标志 |
| NUMA 远端 | 读线程 pin 到 node0 / node1 | 220 / 133 MiB/s（都慢） | 39,356 / 44,837 | 不是 NUMA |
| GPU DMA 污染缓存 | GPU 先 H2D/D2H 同一块，再 CPU 读 | 127 → 126 → 125 | — | 不是缓存被挤 |
| 缓存命中 | 64 KiB 重复读 2000 次 | **1.05 TB/s**（L2 命中） | 156 GB/s | **内存是 cacheable 的** |
| 出缓存 | 1 MiB / 256 MiB 顺序读 | 218 / 192 MiB/s | 43,719 / 1,914 | **从内存控制器读出来只有 ~200 MiB/s** |
| GPU 路径 | H2D 256 MiB | 52.9 GiB/s | 52.2 GiB/s | **GPU 路径正常** |
| 物理页归属 | `/proc/self/numa_maps` | **`default file=/dev/dri/renderD128`，无 `N0=`/`N1=` 计数** | 同样无计数 | 两边都没归到 NUMA 节点——**这是唯一和普通内存（`N0=16385`）不同的地方，但 3.3.10 也一样** |

**结论**：慢不在 VMA、不在页标志、不在 NUMA、不在缓存。同一块内存 **GPU 读 52 GiB/s、CPU 读 200 MiB/s**——这是"物理页在 CPU 看来走了一条极慢的路径"的特征。

## 3. 推断【推断，需驱动团队证实】

`muMemAllocHost` 在 3.3.8 上返回的物理页，**CPU 侧访问走的是非缓存或极慢的路径**，而 GPU DMA 直达。候选：
- 物理页来自 CMA / reserved 区域，内核没把它归到任何 NUMA 节点
- 页表 PCD/PWT 位被置位（smaps 的 VmFlags 不体现，需要 root 读页表）
- IOMMU 关闭（`amd_iommu=off`）下 3.3.8 的地址映射方式和 3.3.10 不同

**需要 root 才能做的**：`/proc/self/pagemap` 读 PFN（非 root 返回 0），对照 `/proc/iomem` 看物理页落在哪个区域。

## 4. 对业务的影响【实测】

MCCL 的 Socket 传输路径用 `musaHostAlloc` 分配缓冲区（已用 `LD_PRELOAD` 拦截确认，含 48 MB 的）。
3.3.8 上这条路径 32 MiB 跨机 **2.46–2.67 s**，3.3.10 上 **18–20 ms**，**差 130 倍**——和本 issue 的 120 倍吻合。
IB/RoCE 路径两边一致（~0.93 ms），因为 GPU 走 DMA 不受影响。

**因果链未闭环**：把 MCCL 的 `musaHostAlloc` 替换成 `posix_memalign` + `musaHostRegister` 的实验，因注册内存的 CPU/GPU 地址不同（`host=0x7f26… device=0x8000…`）而无效。**"MCCL Socket 慢是因为这个驱动缺陷"目前是强相关，不是已证因果。**

## 5. 复现

```bash
python3 probe_min_unit.py            # 15 s，输出 cpu_read_1MiB_MiB_s / gpu_read_256MiB_GiB_s
python3 probe_mapping.py             # NUMA pin + numa_maps
python3 probe_vma3.py                # smaps VMA flags
python3 probe_why_slow.py 256        # stride / cache / pagemap / GPU read
```
预期 3.3.8：`cpu_read_1MiB_MiB_s` ≈ 370；3.3.10 ≈ 45000。

## 6. 规避

不用 3.3.8，或不用 `muMemAllocHost`——改用普通内存 + `muMemHostRegister`（实测 3.3.8 上注册内存读 2,437 MiB/s，正常）。
但 MCCL 内部硬编码用 `musaHostAlloc`，应用层改不了；需要驱动修。

## 7. 2026-12-14 复核：是构建，不是版本

三台 3.3.8（同机型/BIOS/内核/dkms 版本号）最小单元结果：

| 主机 | dkms | `mtgpu.ko` mtime | md5 | CPU 读 1 MiB |
| --- | --- | --- | --- | ---: |
| 33.20 | mtgpu/3.3.8-server | Oct 8 | 2b03c658 | **363** |
| 33.21 | mtgpu/3.3.8-server | Dec 14 11:12 | 57d82821 | 44,224 |
| 33.23 | mtgpu/3.3.8-server | Dec 14 11:13 | 38006781 | 46,166 |

`srcversion` 三台相同（`5A3D23E41E652DF34A36D05`），`.ko` 二进制不同。**同版本号下重新 dkms 构建的模块已修复。**

**待做（需 root + 可中断 33.20）**：在 33.20 上 `dkms remove mtgpu/3.3.8 && dkms install mtgpu/3.3.8`，重测 `probe_min_unit.py`，预期 363 → ~44,000。这是最终 A/B。

**给驱动团队的问题**：Oct 8 那个构建和 Dec 14 的构建之间，`muMemAllocHost` 的内核路径改了什么？