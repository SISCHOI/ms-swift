# ⚠️ 已作废：本文件结论错误，请看 `ISSUE_pytorch.md`

本文件此前声称"归属 torch_musa、CUDA/NCCL 不受影响"。**该结论错误，已撤回。**

错因：当时 H200 上的 `repro_minimal.py` 是**旧版本**（md5 `7b362e26`），第 30 行无条件执行
`set_device(RANK)`，所以 `SETDEV=0` 时实际上仍然设了 device。"CUDA 不设 device 通过 3/3"是假结果。

换成正确版本（md5 `e557a92a`，`if SETDEV: set_device(dev)`）后，**CUDA 不设 device 3/3 挂**，与 MUSA 完全一致。

**正确结论**：这是 **PyTorch 上游** `ProcessGroupNCCL` 的缺陷，`ProcessGroupMCCL` 是同一份代码的移植。
见 `ISSUE_pytorch.md`。

保留本文件只为记录这次误判的过程，防止再踩同一个坑：**验证"不设 X 是否触发"时，必须确认脚本真的没设 X，
不能只看环境变量开关。**
