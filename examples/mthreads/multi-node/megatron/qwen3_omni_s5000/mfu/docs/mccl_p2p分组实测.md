# mccl-test 的 P2P 分组实测：16 rank 一组 vs 8 对 2-rank 组

**环境**：`10.121.32.16` + `10.121.32.17`，各 8×MTT S5000（全部空闲）；容器镜像
`dockerhub.kubekey.local/his-test/training-suite:v2.2.0`（`/usr/local/musa/mccl_test` 自带
`sendrecv_perf`、`p2pBandwidthLatencyTest`）；OpenMPI 5.0.6，`mpirun -hostfile`，两节点 8+8 rank。
环境变量按交付文档：`MCCL_PROTOS=2 MCCL_ALGOS=1 MCCL_BUFFSIZE=41943040 MCCL_IB_GID_INDEX=3
MCCL_CROSS_NIC=1 MUSA_USERQ=1 MCCL_NET_SHARED_BUFFERS=0`，`--mca btl_tcp_if_include bond0`。

**路径已确认**：两种分组下 MCCL 日志均为 `via NET/IB/<n>/GDRDMA`，`NET/Socket` 出现 0 次
（16-rank 组跨用 NET/IB/0,3,4,5,6,9；2-rank 组只用 NET/IB/0）。

## 结论

1. **mccl-test 的 P2P 测试本身是"一个 communicator 内两两配对"**：
   `sendrecv_perf -np 16` 就是一个 **16-rank 组**（nccl-test 口径下 rank i ↔ i+8，即 8 对跨机配对
   在同一个 comm 内并发）；`p2pBandwidthLatencyTest` 同理（16×16 矩阵，每 rank 打印自己那份）。
2. **8 对独立 2-rank 组**必须用 8 个 `mpirun -np 2`（各自 2-rank comm）来测。
3. 两种分组**都能跑通**，但**每对带宽差很多**，PP 跨机应选 **8 对 2-rank 组**。

## 数据（每对 P2P，`sendrecv_perf -g 1`）

| 分组 | 8 MiB | 32 MiB（PP 单次张量） | 512 MiB（稳态） |
| --- | --- | --- | --- |
| 一个 16-rank 组（8 对并发于同一 comm） | 407 µs / 20.6 GB/s | **1511 µs / 22.2 GB/s** | 13.6 ms / 39.5 GB/s |
| 8 对并发，各自 2-rank 组 | 298–303 µs / 27.7–28.3 GB/s | **926–934 µs / 35.9–36.2 GB/s** | 11.6 ms / 46.2 GB/s |
| 单对独跑，2-rank 组 | 305 µs / 27.5 GB/s | 931 µs / 36.0 GB/s | 46.2 GB/s |

- **32 MiB：2-rank 组 0.93 ms vs 16-rank 组 1.51 ms，快 38%**；512 MiB 高 17%。
- 8 对并发时每一对数值一致（±1%），无错误、无超时。
- 单对独跑与 8 对并发几乎同速 ⇒ 2-rank 组之间互不干扰。

**推断的原因**：16-rank 组里 8 对共享同一个 comm 的通道与网卡分配（跨多张 NIC），
2-rank 组每对独占一条 NIC 通道，所以小消息（32 MiB 及以下）优势明显。

## 对 R74 复现的含义

跨机 PP 传输按 **8 对 2-rank MCCL 组**实现：这正是本战役 12/09 已验收的形态
（每对同编号 GPU 一条独立 2-rank RoCE 通道，主进程保持 EP/DP 的 MCCL）。16-rank 单组
可用但会牺牲约 38% 的 32 MiB 带宽。

## 复现命令

```bash
# 一个 16-rank 组
export PATH=/usr/local/openmpi/bin:$PATH
mpirun --allow-run-as-root -hostfile /root/hostfile_mccl -np 16 \
  --mca plm_rsh_args "-p 2222" --mca btl_tcp_if_include bond0 --map-by ppr:8:node \
  -x MCCL_PROTOS=2 -x MCCL_ALGOS=1 -x MCCL_BUFFSIZE=41943040 -x MCCL_IB_GID_INDEX=3 \
  -x MCCL_CROSS_NIC=1 -x MUSA_USERQ=1 -x MCCL_NET_SHARED_BUFFERS=0 \
  /usr/local/musa/mccl_test/sendrecv_perf -b 8M -e 512M -f 2 -g 1

# 8 对独立 2-rank 组（每对独占 GPU i，两侧各一个 rank）
for i in 0 1 2 3 4 5 6 7; do
  mpirun --allow-run-as-root --host 10.121.32.16:1,10.121.32.17:1 -np 2 \
    --map-by ppr:1:node --oversubscribe \
    --mca plm_rsh_args "-p 2222" --mca btl_tcp_if_include bond0 \
    -x MCCL_PROTOS=2 -x MCCL_ALGOS=1 -x MCCL_BUFFSIZE=41943040 -x MCCL_IB_GID_INDEX=3 \
    -x MCCL_CROSS_NIC=1 -x MUSA_USERQ=1 -x MCCL_NET_SHARED_BUFFERS=0 \
    -x MUSA_VISIBLE_DEVICES=$i -x MTHREADS_VISIBLE_DEVICES=$i \
    /usr/local/musa/mccl_test/sendrecv_perf -b 8M -e 512M -f 2 -g 1 &
done; wait
```

原始日志（NFS）：
`/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201/collect/mccl_p2p/`
（`A_sendrecv_16rank.log`、`B_p2pmatrix_16rank.log`、`C_sendrecv_2rank_pair0.log`、
`D2_pair0..7.log`、`E_path_2rank.log`、`F_path_16rank.log`）

## 环境备注（本次自建，非集群默认）

两台测试机之间**没有免密 ssh**，且只有 `.17` 装有宿主机 MUSA/mpirun。因此测试是在
两个常驻容器里跑的：`--network=host --ipc=host --runtime=mthreads --device=/dev/infiniband
--ulimit memlock=-1 -v /mnt/his_test:/mnt/his_test`，容器内 `sshd -p 2222`（避开宿主机 22），
`.16` 容器生成密钥并把公钥装进 `.17` 容器；`mpirun` 用 `-mca plm_rsh_args "-p 2222"` 跨机。
测试完成后容器已删除。
