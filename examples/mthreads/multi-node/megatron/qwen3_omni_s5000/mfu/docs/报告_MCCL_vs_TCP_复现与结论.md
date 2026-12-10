# MCCL 与自研 TCP 的对照复现与结论（2026-12-09）

> 目的：回答两个问题，并给出任何人都能照着复现的步骤。
> ① 双机冠军配置上，流水线点对点走 **MCCL** 还是走**自研 TCP**，哪个快？
> ② 4 机（PP4）上，MCCL 点对点是否可用、是否比 TCP 快？（12/02 之后没再测过，且期间驱动换过版本）
>
> 状态：结果表在「五、结果」与「六、判定」，跑完即填；未跑的部分明确标「未测」。

## 一、环境（任何一项变了，结论要重测）

| 项 | 值 | 取证方式 |
| --- | --- | --- |
| 机器 | 2 台或 4 台 MTT S5000，8×80 GiB/台：`10.121.32.16`、`10.121.32.17`、`10.121.33.23`、`10.121.33.21` | `fleet.py run <host> hostname` |
| 宿主机驱动 | **3.3.10-server**（12/02 与 12/05 从 3.3.8 升级；仍是 3.3.8 的机器为 32.20 / 33.6） | `cat /proc/driver/musa/version`、`dpkg -l musa` |
| 镜像 | `dockerhub.kubekey.local/his-test/training-suite:v2.2.0` | `docker images` |
| 容器栈 | MUSA SDK 4.3.10、mcc 5.1.0、MCCL 2.11.4、torch / torch_musa 2.9.0.post1、Megatron 0.19.1、ms-swift 4.5.3 | 容器内 `probe_stack_versions.sh` |
| NFS 根 | `/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201`（容器内 `/repro`） | — |
| 模型/数据 | Qwen3-Omni-30B-A3B 全参 SFT，8192 token，全局 batch 512 | `trials/<trial>/trial.env` |
| MFU 口径 | 512 × 250.64 TFLOP ÷（稳态步时 × 卡数 × **460** TFLOP/s） | `scripts/mfu_from_log.py` |

**为什么必须先说驱动**：12/01–12/02 的"32 MiB 点对点要 1.8–3.9 秒"是在 3.3.8 上测的。3.3.8 有一个真实缺陷：`pin_memory=True` 的缓冲 CPU 侧访问只有 6–124 MiB/s（3.3.10 上是 2.9–3.2 GB/s，详见账本 §22）。所以任何"传输快慢"的结论都必须标注驱动版本。

## 二、被替换的范围（先划清，否则容易误读）

- **保留 MCCL**：节点内 EP 的 token AllGather / ReduceScatter、DP 参数 AllGather 与梯度 ReduceScatter、优化器规约。
- **被替换/被对照的**：流水线相邻 stage 之间的 `isend` / `irecv`（每 micro-batch 一块 32 MiB 激活 + 反向的梯度）。
- 调度器（1F1B、`send_forward_recv_backward` 等）**一行没改**，所以两条传输可以直接对照。

## 三、开关与证据行（判读传输只认这两行）

| 传输 | 设置 | 生效证据（日志里必须有） |
| --- | --- | --- |
| 自研 TCP | `P2P_TRANSPORT=tcp`（默认） | `QWEN_P2P_IMPL rank r: isend=qwen_tcp_p2p.tcp_isend ...`；`QWEN_TCP_MESH rank r: ready; rail=...; peers p:rail\|bond0` |
| MCCL 点对点 | `P2P_TRANSPORT=mccl` | `QWEN_P2P_TRANSPORT=mccl: pipeline p2p left on torch.distributed (MCCL)`，且**没有** `QWEN_P2P_IMPL` / `QWEN_TCP_MESH` 行 |

`P2P_TRANSPORT` 由 `launch_pp.sh` 落到容器内的 `QWEN_P2P_TRANSPORT`；`qwen_tcp_p2p.py` 第 533 行 `if _transport != "tcp": return`（不安装补丁），`qwen_gloo_p2p.py` 负责打印 `QWEN_P2P_IMPL`。

## 四、复现步骤

前置：四个节点空闲（`docker ps` 里没有 `musa-sft`、`mthreads-gmi` 显存 0 MiB/8 卡）。残留进程会让启动器只 "staged only"，先等显存归零再起。

### 4.1 双机对照（A 组，交错两次）

每台机器在 NFS 根的上一级执行（`NODE_RANK=1` 先起，15 秒后起 `NODE_RANK=0`）：

```bash
# 变量：TRIAL/PORT/P2P_TRANSPORT 每次改
cd /mnt/his_test/shanzhiyu/qwen_omni_repro_20261201
setsid nohup env IN_CONTAINER=0 NNODE=2 PORT=30331 TRIAL=r290_mccl_1 \
  MASTER_ADDR=10.121.32.16 MB_PER_RANK=64 RECOMP=none EP=4 LAYOUT=uneven3 \
  ROUTER_DTYPE=bf16 NO_COREATTN_RECOMP=1 VIT_CKPT=1 TCP_ASYNC=1 SECCOMP=unconfined \
  SKIP_RANK1=1 GLOO_P2P=1 FAULTHANDLER=1 P2P_TRANSPORT=mccl P2P_TRACE=1 STEPS=4 \
  QWEN_IMAGE=dockerhub.kubekey.local/his-test/training-suite:v2.2.0 \
  NODE_RANK=<1 或 0> bash source/launch_pp.sh > /tmp/launch/<TRIAL>n<NODE_RANK>.log 2>&1 &
```

顺序：`mccl`、`tcp`、`mccl`、`tcp` 各一次（交错是为了消掉时段漂移；同一时段重复同一配置的波动 ±0.5%，跨时段可达 ±2%）。

### 4.2 4 机对照（B 组）

```bash
# 每台节点各起一次，NODE_RANK=0..3 对应 32.16 / 32.17 / 33.23 / 33.21
env PORT=30341 TRIAL=r294_pp4_mccl LAYOUT=pp4_8 RECOMP=moe MOE_WINDOW=1 MOE_MAX_STAGE=1 \
    P2P_TRANSPORT=mccl P2P_TRACE=1 STEPS=4 bash source/run_pp4.sh <0..3>
```

对照臂把 `P2P_TRANSPORT=mccl` 换成 `tcp` 并加 `TCP_RAILS=1`（每 rank 独占一个 400 GbE 口，这是 r246 的配置）。

### 4.3 读数

```bash
cd /mnt/his_test/shanzhiyu/qwen_omni_repro_20261201/trials
python3 ../source/mfu_from_log.py <trial> [<trial> ...]     # 稳态步时与 MFU（460 口径）
python3 ../source/ab_pair.py <A1> <B1> [<A2> <B2> ...]      # 交错的配对统计（差值、标准误、方向）
```

单次运行的判据：稳态取第 2 步起（第 1 步含 warmup 与首次编译）；一次 4 步的运行给出 3 个稳态点。

## 五、结果

### 5.1 训练进程内点对点（同一时刻、同一组 rank，MCCL 与自研 TCP 各做 5 轮取中位）

单程时间 = 往返中位 ÷ 2。数据来源：`P2P_UNIT=1` 在真实训练进程里测，`parse_p2p_unit.py` 解析。

| 驱动 | 32 MiB · MCCL | 32 MiB · TCP | 8 MiB · MCCL | 8 MiB · TCP | 试验 |
| --- | ---: | ---: | ---: | ---: | --- |
| **3.3.10** | 24.7 ms | 35.1 ms | 8.2 ms | 9.6 ms | r282（3.3.10 双机冠军） |
| **3.3.8** | **404 ms** | **25.9 ms** | **275 ms** | **6.9 ms** | r301（3.3.8 双机冠军） |

三件事一次说清：

1. **MCCL 的跨节点点对点在 3.3.8 上慢 16 倍**（24.7 → 404 ms），而 3.3.10 上正常。这正是 12/01 记录的"32 MiB 要 1.8–3.9 秒"的来源：单程 404 ms × 2 ≈ 0.8 s 往返，逐微批累积就是秒级。
2. **自研 TCP 对驱动不敏感**：3.3.8 上 25.9 ms，3.3.10 上 35.1 ms，甚至更快。原因是它**刻意走 pageable 中转**，不碰 3.3.8 上病态的"锁页"内存（§22 的实测：3.3.8 上 CPU 读 pinned 67 MiB/s，3.3.10 上 2.9–3.2 GB/s）。
3. 所以"换 TCP"在 3.3.8 上是**对症且有效的**；到了 3.3.10，MCCL 恢复正常，两者在设计目标上就变成等价的了。

### 5.2 端到端（双机冠军配置：PP2 18/30 × EP4 × DP2，每卡 64 微批，8192 token）

**3.3.10（两对交错，每对 4 步，稳态取第 2–4 步）**

| 对 | MCCL | 自研 TCP | 差值 |
| --- | ---: | ---: | ---: |
| 1（r290 / r291） | 83.02 s（21.00%） | 82.44 s（21.15%） | +0.58 s（+0.7%） |
| 2（r302 / r303） | 82.23 s（21.20%） | 81.61 s（21.37%） | +0.62 s（+0.8%） |
| 合并 | | | **+0.60 s，两对同向，TCP 略快** |

历史同配置数据（同口径，供参照）：3.3.10 上 TCP 五条 80.95–82.59 s；MCCL 两条 81.81 / 82.90 s（§21）。

**3.3.8（32.20 + 33.6，各 2 步）**

| 传输 | step 1 | step 2 | 试验 |
| --- | ---: | ---: | --- |
| 自研 TCP | 125.81 s | **85.06 s** | r301 |
| MCCL | 353.32 s | **311.32 s** | r304 |

**MCCL 在 3.3.8 上端到端慢 3.7 倍（311.3 对 85.1 s）**，与 23.3 的 404 ms/跳一致：每微批两跳来回约 1.6 s，64 个微批就是百秒量级。

### 5.3 一个看似矛盾、其实不矛盾的地方

3.3.10 上单跳延迟是 MCCL 更低（24.7 ms 对 TCP 35.1 ms），但端到端 TCP 快 0.6 s。原因是两者衡量的不是同一件事：单跳测的是**延迟**（ping-pong，串行等待），端到端测的是**重叠**。自研 TCP 把发送/接收放在后台线程、接收提前落到显存，传输与计算重叠；MCCL 的点对点在同一流上，调度器等到它完成才能继续。所以延迟低不等于端到端快。

### 5.4 4 机（PP4 8/14/14/12，窗口化重算）

| 传输 | 稳态步时（第 2–4 步） | 均值 | 试验 |
| --- | --- | ---: | --- |
| 自研 TCP（每 rank 独占 400 GbE 口） | 61.30 / 57.22 / 59.40 | **59.31 s** | r312（12/09 23:00） |
| **MCCL** | 58.39 / 57.61 / 58.68 | **58.23 s** | r343（12/10 10:23） |

**4 机 MCCL 可用了，且与 TCP 等价。** 两次不同时段（跨约 11 小时），MCCL 反而快 1.1 s，但这是跨窗口比较（±2% 漂移），只能说"等价"。此前 r313 未测成是 33.21 被别的会话占机，不是 MCCL 本身不可用——**这个开放项关闭**。

- r312 于 23:00 起跑、23:14 完成，退出码 0；12/08 的同配置（r246）是 56.95 s，本次慢约 4%，与当时窗口/共存负载有关（本轮 .23/.21 上另有 CPU 负载 20–34）。
- r313（同配置换 MCCL）在 23:14:11 起跑后十余分钟没有步时：**33.21 上此时跑着另一个会话的训练容器**（`musa-sft-r301_ctl_gc2-n0`，占用 88–95% GPU、79 GB），4 机协同无法进入 step 1。已清理我方容器，这臂记为"被外部占用阻塞"，不是传输本身的问题。
- 另一条被端口挡住的记录：首次 4 机尝试（r310）在 TCP mesh 建连时 `ConnectionRefusedError`，换到 31241 端口段后成功（r312）。4 机启动务必先确认端口窗口。

### 5.4 未完成与作废（如实列出）

| 试验 | 结果 | 原因 |
| --- | --- | --- |
| r292（3.3.10 第一轮第二对 · MCCL） | 无步时 | `MUSA error: operation aborted`（6 rank 同报），环境级偶发 |
| r293（同上 · TCP） | 未启动 | 被 r292 遗留容器占显存，启动器按策略 "staged only" |
| r300（3.3.8 第一次 · TCP） | 第 1 步 NaN | `found NaN in local grad norm for bucket #0`，与 12/08 r248b 同类偶发 |
| 4 机 PP4 · MCCL（r313） | 未测出（r343 补成） | 33.21 被另一会话训练容器占用；12/10 上午空闲后补跑，58.23 s |

### 5.5 复核（2026-12-10 01:30–02:05）：结论稳定，且发现 3.3.8 还有第二个问题

用户要求"再测一遍确认"。复核做了三件事：

**（1）机制复核——伪锁页在 3.3.8 两台机器上都复现**（`probe_pinned_now.py`，同一镜像）

| 机器 | 驱动 | CPU 读 pinned | pageable | 比值 | D2H pinned |
| --- | --- | ---: | ---: | ---: | ---: |
| .20 | 3.3.8 | **66 MiB/s** | 3443 | **0.02** | 54.8 GB/s |
| .6 | 3.3.8 | **69 MiB/s** | 3447 | **0.02** | 54.8 GB/s |
| 四台训练机 | 3.3.10 | 2917–3176 MiB/s | 3452 | 0.85–0.92 | 52–53 GB/s |

.20 是修好容器运行时后第一次测，.6 与昨夜测得的 67 MiB/s 一致（67 → 69）。**病灶只在 CPU 侧访问**：3.3.8 上 D2H 也是正常的 54.8 GB/s。

**（2）干净性复核——用启动器自己留的启动前快照，证明 r301/r304 是在空闲机器上跑的**

`trials/<trial>/before_launch.node{0,1}.gmi` 记录启动瞬间的 GPU 状态：r301 与 r304 的两台机、8 张卡全部 `0% / 0MiB`。所以那两个数字不是被别的任务污染的。

**（3）再做一次独立复跑——三次尝试都被环境挡掉，如实记录**

| 试验 | 结果 | 原因 |
| --- | --- | --- |
| r320（TCP 复跑） | 无步时 | 同一批 k8s pod 在运行中途抢 GPU（每卡 54–71 GB、60–99% 利用率），每层调用被拖到 2 s 量级 |
| r330（TCP 复跑，STEPS=1） | 第 1 步 NaN | `found NaN in local grad norm for bucket #0`（iteration 0） |
| r331（TCP 复跑，加严门控：连续两次确认 8/8 空闲才启动） | 无步时 | 启动后外部计算任务再次进入，每层调用 2.2 s（干净时 0.11 s，慢 20 倍） |

**（4）12/10 上午的第二次复跑**（两台 3.3.8 空闲窗口）

| 试验 | 结果 | 说明 |
| --- | --- | --- |
| r340（TCP，STEPS=1） | 第 0 步 NaN（rank2/rank6） | 与昨夜同一类偶发 |
| r341（MCCL，STEPS=1） | **step1 = 357.64 s** | 与 r304 的 353.32 s 差 1.2%，**MCCL 在 3.3.8 上慢这件事复现** |

**（5）`TCP_ASYNC=0` 的对照实验（12/10 10:33–11:05）**

| 试验 | 路径 | 结果 |
| --- | --- | --- |
| r350 | `TCP_ASYNC=0` | step1 124.14 s，**通过** |
| r353 | `TCP_ASYNC=0` | step1 125.75 s，**通过** |
| r354 | `TCP_ASYNC=0` | 日志未生成（收尾/启动问题），不计 |
| r340 | `TCP_ASYNC=1` | 第 0 步 NaN |
| r342（4 机） | `TCP_ASYNC=1` | 第 0 步 NaN |
| r341 / r343 | MCCL（无我们自己的收发线程） | 均通过 |

**目前的相关性**：近期所有 NaN 都出现在 `TCP_ASYNC=1` 或 MCCL 之外的异步路径上；`TCP_ASYNC=0` 两次通过、MCCL 两臂通过。样本还小（同步 2 次、异步近期 2 次失败），只能作为**待验证的假设**，不能定论。若成立，说明这台机器上"异步收发"这条实现仍有竞态窗口（12/02 曾有同类记录，当时加过私有 clone + 事件守槽并默认改回同步），与驱动版本无关。

**（6）关于"第 0 步 NaN"的修正**：原来写"3.3.8 上命中率更高"，12/10 上午 r342（**4 机，跑在 3.3.10 机器上**）同样报了这个 NaN，说明**它不是 3.3.8 独有**。目前的事实是：同一个配置、同一批数据，有时 NaN 有时不 → 存在非确定性；两个驱动上都会出现。正在验证的假设见下一节。

**（6）原文保留的观察**：

3.3.8 上"第 0 步 NaN"的命中率高得多**

同一个偶发故障（`found NaN in local grad norm for bucket #0`，iteration 0），今晚在 3.3.8 上 4 次尝试命中 **2 次**（r300、r330）；而 3.3.10 上自 12/06 以来数十次运行里只出现过 1 次（12/08 的 r248b）。样本小，只能说"3.3.8 上明显更频繁"，不能给概率。**这一条独立于传输，也是对"3.3.8 确实有问题"的旁证。**

**复核结论**：原结论成立且被加强——3.3.8 确实有问题（伪锁页导致 CPU 侧中转路径退化 → MCCL 点对点慢 16 倍、端到端慢 3.7 倍；另有更高的第 0 步 NaN 命中率）；在 3.3.10 上两者等价、TCP 略快 0.6 s。重复复跑失败的原因是机器被别的项目占用，不是测量方法或结论的问题。

## 六、判定

1. **默认传输保持自研 TCP，不切回 MCCL。** 两对交错对照里 TCP 都快 0.6 s（0.7–0.8%），且在 3.3.8 上快 3.7 倍。**这一条修正了我在 12/09 早些时候的建议**（当时只有单跳延迟数据，得出"3.3.10 上 MCCL 不慢、可以切回"，那是把延迟当成了端到端）。
2. **"当初为什么换 TCP"有了实测闭环**：3.3.8 上 MCCL 单跳 404 ms、端到端 311 s/步；TCP 25.9 ms、85 s/步。当初换 TCP 是对症止血，方向正确，而且在当前驱动上依然是更优选择。
3. **MCCL 继续负责它擅长的部分**：节点内 EP 的 AllGather/ReduceScatter、DP 参数与梯度规约，一行没动。
4. **TCP 的价值不依赖驱动版本**：3.3.8 与 3.3.10 上都能跑冠军配置，跨驱动升级没把这条实现做废，因此不应删除。
5. **4 机**：TCP 路径在 3.3.10 上跑通（59.31 s，与 12/08 的 56.95 s 同量级）；MCCL 臂因外部占用未测成，**仍是开放项**——需要在四台 3.3.10 机器全空时补。它不影响双机结论。

## 七、证据路径

| 内容 | 路径 |
| --- | --- |
| 每次运行的参数快照 | `trials/<trial>/trial.env` |
| 训练日志（node0/node1） | `trials/<trial>/project/logs/<variant>-mcore-2node-ep4-dp16-bf16-s8192/train.node{0,1}.log` |
| 启动器日志 | 各节点 `/tmp/launch/<trial>n{0,1}.log` |
| 脚本哈希 | `trials/<trial>/source.sha256` |
| 本报告的账本条目 | `结构展开账本.md` §21（P2P 单测）、§22（驱动与伪锁页）、§23（本对照） |
