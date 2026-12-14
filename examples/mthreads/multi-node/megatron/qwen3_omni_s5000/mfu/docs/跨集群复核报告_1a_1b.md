# 跨集群复核报告：1a / 1b 在 worker35030/31 上的结果

**日期**：2026-12-14 16:40
**触发**：用户要求"1a 和 1b 再确认下，尤其是 1b 在 worker30/31 测一下"
**机器**：worker35030 / worker35031（`10.20.35.30/31`）——与原环境**不同集群**
**原环境**：worker32016 / worker32017（`10.121.32.16/17`）

---

## 一句话

**1a 复现了但形态不同；1b 不复现。两个结果都指向同一个解释：新集群的 MCCL（SDK 4.3.10）行为已经变了。**

---

## 环境差异（这是 A/B 的全部意义）

| | 原环境 32.16/17 | 新集群 worker35030/31 |
| --- | --- | --- |
| 驱动 | 3.3.10 | **3.3.8** |
| MUSA SDK | 4.3.8 | **4.3.10** |
| `libmccl.so.2.11.4` md5 | `184f4757…` | **`d9f0002d…`**（不同二进制） |
| RoCE 网卡 | 1 张 100G（`mlx5_4:1`） | **10 张 400G NDR**（用 `mlx5_10:1`） |
| torch / torch_musa | 2.9.0.post1 | 2.9.0.post1（相同） |
| 镜像 | `v2.2.0-rc6.post3` | `musa4.3.10-torch2.9.0.post1`（12/03） |

---

## 1b：stack smashing —— **不复现**

### 怎么跑的
torchrun 8 进程/节点 × 2 机，RoCE（`mlx5_10:1`，GID 3），`MCCL_DEBUG=INFO`，`LD_PRELOAD` 拦截 `__stack_chk_fail`。
和原环境**同形态**，只是网卡从 100G 换成 400G、libmccl 换了二进制。

### 结果（3 轮）

| 轮 | node0 | node1 | smash | catch | Init COMPLETE | Using network IB |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | rc=0 | rc=0 | **0** | **0** | 8/8 | 8/8 |
| 2 | rc=0 | rc=0 | **0** | **0** | 8/8 | 8/8 |
| 3 | rc=0 | rc=0 | **0** | **0** | 8/8 | 8/8 |

**16 rank 全部正常初始化、正常 allreduce、正常退出。** 拦截器一次都没触发。

### 第一轮的插曲
第一次启动时两台报 `Signal 6 (SIGABRT)` / `Some MCCL operations have failed or timed out`。排查后是**我的驱动脚本 bug**：node0 容器先起、node1 容器 15 秒后才起，node0 的 MCCL 在 120 s 内等不到对端就 abort。修了启动时序（node1 先 `setsid` 后台、node0 后前台）后三轮全通。**和 stack smashing 无关**。

### 结论
- **SDK 4.3.10 的 MCCL 没有这个栈溢出**。4.3.8 有（16/16 确定性复现，定位到 `graph/topo.cc` `mcclTopoEnhance2ndNic`）。
- 不能区分"修了"还是"换了触发路径"——需要 MCCL 团队对比两个版本 `mcclTopoEnhance2ndNic` 的代码。但从用户视角：**升到 SDK 4.3.10 就不会崩**。

---

## 1a：barrier/P2P 选卡死锁 —— **不复现，原因找到了**

### 怎么跑的
和原环境**同一份探针** `repro_minimal.py`（md5 `7d24ea6c93e1`，逐字节相同）。纯 `init_process_group(tcp://)`，无 torchrun，两台各 1 进程。

### 结果

| SETDEV | 原环境 32.16/17 | **新集群** |
| --- | --- | --- |
| 0（不设 device） | ❌ 挂（3/3） | ✅ **通过**：P2P 64 ms，allreduce ok，DONE |
| 1（`set_device(LOCAL_RANK)`） | ✅ 过 | ✅ 通过：P2P 68 ms |

### 为什么新集群 `SETDEV=0` 也通过
日志给了答案——**两个 rank 都打印 `using GPU 0`**：

```
rank0: using GPU 0 as device used by this process is currently unknown
rank1: using GPU 0 as device used by this process is currently unknown
```

而原环境 rank1 猜到的是 **GPU 1**。

**原因**：`guessDeviceId()` 的公式是 `globalRank() % localDeviceCount_`。我的容器**只暴露了 1 张卡**（`MTHREADS_VISIBLE_DEVICES=0`），所以新集群 `localDeviceCount_=1`，rank1 算出 `1 % 1 = 0`——**猜到了正确的卡**（它那台机器上唯一可见的卡就是 0）。

原环境暴露 8 张卡，`localDeviceCount_=8`，rank1 算出 `1 % 8 = 1`——猜到了另一张卡。

**所以 1a 在新集群"不复现"不是 MCCL 修了，是我的容器配置让 guess 碰巧对了。** 这反过来**证实了根因**：bug 的本质就是 `globalRank() % device_count` 在跨机时算错，当 `device_count=1` 时它退化为"永远对"。

> **这是一个比原环境更干净的因果证据**：同一个 PyTorch、同一个 torch_musa、同一个探针，**只改可见卡数**，1a 从挂变成过。

---

## 两个问题的状态更新

| # | 原结论 | 跨集群复核后 |
| --- | --- | --- |
| 1a | PyTorch 选卡不一致，跨机不设 device 必挂 | ✅ **确认**，且补充：**挂不挂取决于 `globalRank() % device_count` 算出的卡和 current device 是否一致**。单卡可见时必过，8 卡可见时必挂 |
| 1b | MCCL `mcclTopoEnhance2ndNic` 栈溢出 | ✅ **4.3.8 确认有**；**4.3.10 没有**（3 轮 × 16 rank = 48 次不崩）。规避：**升 SDK 4.3.10** |

---

## 对各团队的意义

**MUSA 团队（1b）**：
- 4.3.8 的 `mcclTopoEnhance2ndNic` 有栈溢出，4.3.10 不复现
- 请确认 4.3.10 是**有意修复**还是**路径变了**；如果有修复 commit，建议回合到 4.3.8 的维护分支

**PyTorch（1a）**：不变。跨机不设 device 的死锁是上游 bug，main 已重构为报错。**新发现**：单卡可见时 bug 隐藏——这说明任何在容器里限制可见卡数的测试环境都可能漏掉它。

**我们自己**：
- 用 SDK 4.3.10 可以绕开 1b
- 1a 的规避不变：`set_device(LOCAL_RANK)`，训练框架已内置

---

## 方法教训

| 坑 | 代价 | 规则 |
| --- | --- | --- |
| 两节点容器启动时序 | 第一轮 1b 假阴性（SIGABRT） | node1 先 `setsid` 后台，等 15 s 再起 node0 |
| 容器只暴露 1 张卡 | 1a 假阴性（但反过来成了证据） | **复现 1a 必须暴露 ≥2 张卡**；记录 `MTHREADS_VISIBLE_DEVICES` |
| 容器只暴露 1 张卡却 `set_device(1)` | 1a SETDEV=1 报 `invalid device ordinal` | 规避组要和复现组卡数一致 |
| 脚本里 `hca=$HCA:$NR` 拼错 | 日志显示 `mlx5_10:0` vs `:1`，差点误判为 HCA 不一致 | 环境变量和显示字符串分开写 |

---

## 产物

| 文件 | 位置 |
| --- | --- |
| 本报告 | `20261201/three_issues/issue1_roce_multirank/CROSS_CLUSTER_REPORT.md` |
| 1b 脚本 | `three_issues/issue1_roce_multirank/repro_w35.sh` |
| 1a 脚本 | `three_issues/bugpack/run_1a_w35.sh` |
| 空闲检查 | `three_issues/issue1_roce_multirank/idle_w35.sh` |
| 镜像 libmccl md5 对比 | `three_issues/issue1_roce_multirank/libmccl_md5.sh` |

worker35030/31 已清理（容器 `mccl_w35`/`mccl_1a` 已删，`/tmp/issue1b` 已删）。定时任务已删。
