# 三个问题的复现包与 double-check 记录（2026-12-11）

目标：把 MUSA 侧三个问题各自配一套"文档 + 工具"，然后在干净机器上独立重跑一遍，核对结论是否成立。

**结论先说：问题一、二复现确认；问题三未能复现，原结论撤回。**

| # | 问题 | double-check | 一句话 |
| --- | --- | --- | --- |
| 一 | RoCE 多 rank 建组崩溃（torchrun） | ✅ **复现确认** | 8 进程/节点 × 2 机 = 16 rank，两节点各 8 个 rank 全部 `stack smashing`（exitcode -6），与 12/02 原始日志一致 |
| 二 | 3.3.8 驱动分配的主机内存 CPU 读慢 | ✅ **复现确认（3+4 全命中）** | 3/3 台 3.3.8：124–197 vs 1953–2209 MiB/s（11–16×）；4/4 台 3.3.10 比值 1.0× |
| 三 | 3.3.8 冷启动 MCCL 首次 init 超 300 s | ❌ **未复现，撤回** | 昨晚原命令在 3 个全新容器重放 3 次，每次 8 s、7 尺寸全通；2-rank/16-rank 冷启动各 4 s/8 s |
| NV | NCCL 同口径对照 | 📝 文件就绪，**未跑** | 两台 H200 都有人占用，按约定未动 |

---

## 问题一：RoCE 多 rank 建组崩溃（torchrun + torch.distributed）

### 现象
同一对机器（32.16/.17，3.3.10）、同一张 `mlx5_4:1` RoCE 网卡、同一套 MCCL 2.11.4：

| 启动方式 | 每节点进程数 | 结果 |
| --- | --- | --- |
| mpirun + 官方 mccl-test | 8 | 正常走 `NET/IB`/GDRDMA |
| **torchrun + torch.distributed** | **8** | **`Using network IB` → `stack smashing detected`，exitcode -6** |
| torchrun + torch.distributed | 1 | 失败但形态不同：`connecting to address with family 0` → MCCL internal error |
| mpirun + mccl-test（对照 C） | 1 | 正常走 `NET/IB/0/GDRDMA` |

### double-check（2026-12-11 10:45–10:47，四台机器已确认空闲）
- 形态 A（8 进程/节点）：**node0 8 个 rank、node1 8 个 rank 全部 stack smashing**，`smash0=8`，两节点 `Using network IB` 各 8 条 → **复现，与 12/02 一致**。
- 形态 B（1 进程/节点，torchrun）：**不是 stack smashing**，是 bootstrap 地址错误 `family 0 is neither AF_INET nor AF_INET6`。这是 torchrun 路径下另一个失败点。
- 对照 C（1 进程/节点，mpirun + mccl-test）：**正常，`NET/IB/0/GDRDMA`**。

### 结论
- **"多进程/节点 + torchrun → 建 RoCE 组崩"确认成立**，且是今天独立复现的，不只是历史日志。
- 但"1 进程/节点"在 torchrun 下也失败（不同错误），而同样形态在 mpirun 下正常 ⇒ **变量是 torchrun/torch.distributed 这条路径，不是"进程数"本身**。
- 对照 C 证明 RoCE 网卡、驱动、2-rank 跨机都没问题。

### 仍未定位
- `stack smashing` 的具体栈溢出位置（需要 MCCL debug 符号 / core dump）。
- torchrun 下 1 进程/节点的 `family 0` 地址错误来源（可能是 torch_musa 传给 MCCL 的 bootstrap 地址为空）。

### 工具
| 文件 | 用途 |
| --- | --- |
| `dc_issue1.py` | 双节点同步驱动（Windows 侧），`A`=8 进程/节点，`B`=1 进程/节点 |
| `dc_issue1_controlC.py` | 对照 C：mpirun 2-rank 跨机 |
| `status_issue1.sh` / `diag_issue1.sh` / `clean_ours_issue1.sh` | 状态查看、诊断、只清理我们的容器 |
| 复用战役原有：`source/run_probe_mccl32.sh` + `source/probe_mccl32.py` | 探针本体，未改动 |

### 复现命令
```powershell
# Windows 侧，两台须空闲
python 20261201/three_issues/issue1_roce_multirank/dc_issue1.py A   # 预期 stack smashing
python 20261201/three_issues/issue1_roce_multirank/dc_issue1.py B   # 预期 family-0 地址错误
python 20261201/three_issues/issue1_roce_multirank/dc_issue1_controlC.py  # 预期正常 GDRDMA
```

---

## 问题二：3.3.8 驱动分配的主机内存 CPU 读慢

### 现象
`muMemAllocHost`（驱动直接分配的主机内存）被 CPU 读取时，3.3.8 上比"普通内存 + `muMemHostRegister`"慢一个数量级；3.3.10 两者一致。**GPU→CPU 拷贝正常**（54.8 GB/s），慢的只有 CPU 读。

### double-check（2026-12-11 10:10，宿主机直跑，无容器/无 root/无 torch/无网络）

| 驱动 | 机器 | 直接分配 CPU 读 | 注册内存 CPU 读 | 比值 | 64 KiB 小缓冲读 |
| --- | --- | ---: | ---: | ---: | ---: |
| 3.3.8 | 33.21 | 197 | 2194 | **11.1×** | 258 |
| 3.3.8 | 33.23 | 195 | 2209 | **11.3×** | 254 |
| 3.3.8 | 33.20 | 124 | 1953 | **15.8×** | 100 |
| 3.3.10 | 32.16 | 2272 | 2377 | 1.0× | 37972 |
| 3.3.10 | 32.17 | 2427 | 2483 | 1.0× | 40574 |
| 3.3.10 | 32.10 | 2151 | 2258 | 1.0× | 38236 |
| 3.3.10 | 32.15 | 2469 | 2571 | 1.0× | 40739 |

单位 MiB/s，256 MiB 缓冲，取 3 轮最优。**3/3 台 3.3.8 卑现、4/4 台 3.3.10 正常，分界干净。**

新细节：3.3.8 上 64 KiB 小缓冲也慢（100–258），3.3.10 上能到 38000+（缓存命中）——这是"CPU 读缓存行为不同"的直接证据，比单看大缓冲更说明问题。

### 结论
**现象确认、可独立提单给驱动团队。** 建议标题：
`[S5000][3.3.8-server] muMemAllocHost 分配缓冲区的 CPU 读吞吐仅为同机注册内存的 1/11~1/16`。

**边界**：这是跨机组对照（3 台旧 + 4 台新），没有在同一台机器上只换驱动做 A/B；不能说"3.3.10 已确认修复"。
**与 MCCL 的因果**：MCCL 确实调用了 `musaHostAlloc`（已拦截确认，含 48 MB 缓冲），但"替换该内存后通信恢复"的实验因 CPU/GPU 地址映射不兼容而超时，**因果未闭环**。

### 工具
| 文件 | 用途 |
| --- | --- |
| `probe_hostmap.py` | 单机探针（来自 review_338，未改动）：驱动 API 版本、libmusa 哈希、VMA、读带宽 vs 缓冲大小 |
| `run_issue2_host.sh [MiB]` | 一键跑 + 输出 `SUMMARY`/`VERDICT` |
| `run_all_hosts.sh` | 从一台有免密的机器批量跑 7 台 |

### 复现命令
```bash
# 在任意一台 S5000 宿主机上（不需要容器）
bash three_issues/issue2_hostmem_read/run_issue2_host.sh 256
# 看输出里的 VERDICT 行：registered/drv ≥ 5 即复现
```

---

## 问题三：3.3.8 冷启动 MCCL 首次 init 超 300 s —— **未复现，撤回**

### 原始观察（2026-12-10 22:05）
在 33.21/.23 新容器里跑 16-rank 完整 sweep（`-b 8M -e 512M`），rank 全部就位、表头已打印，但第一个尺寸 **>300 s 无输出**（rc=124）。当时记为"3.3.8 冷启动首次 init 慢"。

### double-check（2026-12-11 10:48–10:55，3 种形态、5 个全新容器）

| 形态 | 冷启动（全新容器首次） | 预热后（同容器第二次） |
| --- | ---: | ---: |
| 2-rank 对（mpirun + mccl-test） | **4 s**，7 尺寸全通，32 MiB 929 µs | 4 s，929 µs |
| 16-rank 单组 | **8 s**，7 尺寸全通，32 MiB 1510 µs | 8 s，1509 µs |
| **昨晚原命令重放 ×3** | **8 s / 8 s / 8 s**，均 7 尺寸全通，avg 31.34 | — |

### 结论
**昨晚的超时无法复现，"3.3.8 冷启动首次 init 超 300 秒"这个结论不成立，撤回。**

昨晚那次卡住时，机器上刚被我 `kill -9` 掉一组挂住的 16-rank 进程（当时 B/C/D 已跑完，A 是补跑的）。**最可能的解释是当时的进程/IB 资源残留**，而不是驱动或冷启动问题——但这一点无法回溯证实，只能记为"未复现、原因不明"。

### 对报告的影响
- 之前写的"3.3.8 冷启动 MCCL init 可超 300 秒"**要从结论里删掉**。
- 训练记录里"3.3.8 MCCL 首步 357 s"**不能**用这个解释；首步慢另有原因（首步含编译/预热，与 3.3.10 对照的首步也慢），需要单独看。

### 工具（保留，作为"以后再遇到超时时怎么核"的模板）
| 文件 | 用途 |
| --- | --- |
| `dc_issue3.py` | 2-rank 冷/热对照（双节点驱动） |
| `dc_issue3_g16.py` | 16-rank 冷/热对照 |
| `dc_issue3_replay.py` | 原命令在 N 个全新容器重放 |
| `doublecheck_issue3.sh` / `setup_peer.sh` | bash 版（需宿主机间免密；本次环境无，未用） |

---

## NV 对照（NCCL，H200 ×2）—— 文件就绪，未跑

### 机器状态（2026-12-11 10:40 只读探测）
| 主机 | 驱动 | torch / NCCL | 占用 |
| --- | --- | --- | --- |
| 10.10.142.231 | 595.112.07 | 2.9.1 / 2.27.5 | **8 卡全被 openpi 占满** |
| 10.10.142.232 | 595.91.07 | 2.8.0 / 2.27.3 | 1 卡被占 |

**两台都有人在用，按约定未运行任何 GPU 任务。** 两台 NCCL 版本不同（2.27.5 vs 2.27.3），对照够用，但结论若对版本敏感需记下。

### 测试文件（`three_issues/nv_reference/`）
| 文件 | 作用 |
| --- | --- |
| `check_idle.sh` | 两台都空闲才返回 0 |
| `probe_nccl16.py` | 与 `probe_mccl32.py` 同形状：init、1 MiB allreduce、32 MiB 收发环 |
| `run_nccl_torchrun.sh [P8\|P1]` | 启动方式 1：torchrun（对应 MUSA 崩溃的路径） |
| `run_nccl_tests.sh [all_reduce\|sendrecv] [P8\|P1]` | 启动方式 2：mpirun + 官方 nccl-tests |
| `run_nccl_pairs.sh` | 分组对照：8 对 2-rank vs 16-rank 单组，32 MiB |
| `README.md` | 运行顺序、判读表、注意事项 |

**每个运行脚本开头都有 `REFUSED` 检查**，任一 GPU 被占即退出。

### 判读表
| NCCL 侧结果 | 结论 |
| --- | --- |
| torchrun P8 和 mpirun P8 都正常走 IB | "多进程建大组"在 NCCL 没问题 ⇒ MUSA 侧指向 torch_musa/MCCL 对该启动方式的支持 |
| torchrun 崩、mpirun 正常 | 和 MUSA 一致 ⇒ torch.distributed 后端 + 这类库的共性问题 |
| 两者都崩 | 形态本身限制，只能用每对 2-rank 组 |

---

## 清理状态
2026-12-11 10:57 核对：32.16/.17、33.21/.23 各 **8 卡空闲、0 个非 k8s 容器、0 个 sendrecv/torchrun 进程**。

## 本次 double-check 的方法教训
1. **宿主机之间没有免密 ssh**：所有双节点驱动必须从 Windows 侧用 `sshx.py` 分别驱动两台，不能用 node0 上 `ssh node1`（第一次重跑问题一就是这样假失败的）。
2. **容器内 sshd 必须 `docker exec -d` 分离启动**，否则随 exec 一起死（问题三第一次重跑的坑）。
3. **PowerShell 单行命令里的 `$(...)` 会被双层转义吃掉**，会报出像 `gpus_busy=40` 这种假数字；状态检查一律走脚本文件。
4. **一次超时不等于结论**：问题三昨晚只看到一次，今天 5 个干净容器全部不复现——单次异常要先排除环境残留。
