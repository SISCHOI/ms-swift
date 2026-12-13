# 1b — RoCE 多 rank `stack smashing`：**根因定位到函数与文件**

日期：2026-12-13
状态：**已定位到 MCCL 源码的具体函数**。修复归 MCCL 团队。

## 根因【实测：LD_PRELOAD 拦截 + 反汇编】

被砸的函数是 **`mcclTopoEnhance2ndNic`**，在 **`graph/topo.cc`**。

| 证据 | 值 |
| --- | --- |
| `__stack_chk_fail` 的返回地址 | `libmccl.so.2+0xe06c9`，**两台机器 16 个 rank 全部相同** |
| 函数起始 | `0xde480`（`push %rbp; push r15…`） |
| 栈帧大小 | `sub $0x198, %rsp` = **408 字节** |
| canary 检查点 | `0xe06c4`，紧接着 `0xe06d0` 是下一个函数的序言——即被砸函数的末尾 |
| 函数引用的字符串 | `"graph/topo.cc"`、`"Error : tried to create too many nodes of t…"`、`"mcclTopoEnhance2ndNic"`、`"Numa[%d] BondNic.Numa[%d] as %d"` |
| canary 失败前最后一条 WARN | `mov $0x3e2, %ecx` → **`graph/topo.cc:994`** |

**结论**：`mcclTopoEnhance2ndNic` 在格式化第二张网卡（2nd NIC）的 NUMA/拓扑信息时，把数据写进了一个 408 字节栈帧里的缓冲区，**跨机 8 进程/节点的拓扑让它写爆了**。

## 触发条件【实测】

| 条件 | 必要性 | 证据 |
| --- | --- | --- |
| 跨机 | **必要** | 单机 N=2/4/8 走同一张 RoCE 卡，**0 次 smash**（`smash_single_node.sh`） |
| 8 进程/节点 | **必要** | torchrun 1 进程/节点不 smash（报 `family 0`，归 1a） |
| torchrun + torch.distributed | 必要 | mpirun + mccl-test 16 rank 跨机**正常** |
| RoCE | 必要（推断） | 单机 RoCE 不触发是因为不进跨机拓扑路径 |
| NCCL | 不触发 | H200 同形态正常 |

## 为什么是"第二张网卡"路径

单机时所有 rank 在同一台机器，MCCL 的拓扑探测不需要处理"跨机的第二张 NIC"。
跨机 8×2 时，每个节点要为 8 个 GPU 各找一条到对端的 2nd NIC 路径，`mcclTopoEnhance2ndNic` 被调用并填充拓扑表——**这条路径只在跨机多 rank 时走到**，所以单机永远碰不到溢出。

## 工具链（全部已验证）

| 文件 | 作用 |
| --- | --- |
| `catch_smash.c` → `libcatch_smash.so` | `LD_PRELOAD` 拦 `__stack_chk_fail`，**不走帧链**（栈已坏，`backtrace()` 会段错误），只读返回地址 + `dladdr` |
| `run_probe_mccl32_catch.sh` | 战役原有 `run_probe_mccl32.sh` 的副本，仅加一行 `-e LD_PRELOAD=…` |
| `dc_catch_smash.py` | 两台同步驱动 |
| `resolve_sym.py` | `nm -D` 反查（只能到导出符号，`+0x6dc9` 落在 `mcclReduceScatter` 之后的静态区） |
| `disasm_at.sh` | 反汇编，找出 canary 位置、函数边界、调用序列 |
| `identify_fn.sh` | 提取函数引用的字符串 → 定位到 `graph/topo.cc` / `mcclTopoEnhance2ndNic` |
| `smash_single_node.sh` | 单机证伪 |

**关键教训**：libmccl 的 `.symtab` 被 strip（`nm: no symbols`），只有 `.dynsym`——所以 `nm` 查不到静态函数名。必须用**字符串引用**反推。

## 复现命令

```bash
# 两台各一次（宿主机），拦截器在 NFS 上
cd /mnt/his_test/shanzhiyu/qwen_omni_repro_20261201
node_rank=1 NNODES=2 NPROC=8 PORT=29795 TAG=t1 MASTER_ADDR=10.121.32.16 setsid nohup bash source/run_probe_mccl32_catch.sh &
node_rank=0 NNODES=2 NPROC=8 PORT=29795 TAG=t1 MASTER_ADDR=10.121.32.16 bash source/run_probe_mccl32_catch.sh
grep CATCH_SMASH collect/probe_mccl32_t1/node*.log    # 预期 16 行，全部 +0xe06c9
```

## 给 MCCL 团队的建议

- 检查 `graph/topo.cc` 的 `mcclTopoEnhance2ndNic`（约 L994 附近的日志路径）中所有栈上 `char[]` 和对应的 `snprintf`/`sprintf`，特别是格式化 `Numa[%d] BondNic.Numa[%d]` 的那个缓冲区
- 跨机 8 GPU/节点 × 2 节点 + `MCCL_IB_HCA=mlx5_4:1` + `MCCL_IB_GID_INDEX=3` + `MCCL_IB_ROCE_VERSION_NUM=2` 是稳定触发配置
- 建议把该缓冲区改为 `std::string` 或加长度检查

## 与 1a 的关系

1a（torchrun P1 的 `family 0` 死锁）是 **PyTorch 的 barrier/P2P 选卡不一致**，见 `bugpack/ISSUE_pytorch.md`。
1b（本文件）是 **MCCL 的栈溢出**。两者独立，归属不同团队。
