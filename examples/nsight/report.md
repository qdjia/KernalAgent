# softmax 性能报告

GPU 为 NVIDIA GeForce RTX 4060 Laptop GPU。输入形状 `[4096, 2048]`，dtype 为 `float32`。
运行环境为 `Linux-6.6.87.2-microsoft-standard-WSL2-x86_64-with-glibc2.39`、PyTorch `2.11.0+cu128` 和 CUDA `12.8`。

| 实现 | 中位延迟 (ms) | 样本数 |
|---|---:|---:|
| [torch_builtin](<baseline.json>) | 0.295936 | 50 |
| [torch_eager](<candidate.json>) | 1.045472 | 50 |

候选加速比（基线 / 候选）为 **0.2831×**。两份结果均通过正确性检查。

使用同一份[实验配置](<../softmax.json>)重跑。

## Nsight Systems 证据

- 基线有 50 次 CUDA kernel 调用，累计 14.917846 ms，累计耗时最高的 kernel 为 `softmax_warp_forward`。采样区间内有 400 条 CPU CUDA API 事件。[CPU/GPU 时间线](<profile-baseline/timeline.json>) [原始 Profiler 记录](<profile-baseline/capture.nsys-rep>)
- 候选有 250 次 CUDA kernel 调用，累计 61.700678 ms，累计耗时最高的 kernel 为 `elementwise_kernel`。采样区间内有 600 条 CPU CUDA API 事件。[CPU/GPU 时间线](<profile-candidate/timeline.json>) [原始 Profiler 记录](<profile-candidate/capture.nsys-rep>)

按每次算子调用折算，候选的 GPU kernel 时间比基线相差 +0.935657 ms，kernel 调用数相差 +4 次。以上差值来自追踪运行。

下一轮固定输入、dtype 和采样参数，只更换候选实现，测试合并 GPU kernel 后调用次数和中位延迟的变化。
