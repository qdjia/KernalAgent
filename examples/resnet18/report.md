# softmax 性能报告

GPU 为 NVIDIA GeForce RTX 4060 Laptop GPU。输入形状 `[1, 1000]`，dtype 为 `float32`。
运行环境为 `Windows-11-10.0.26300-SP0`、PyTorch `2.11.0+cu128` 和 CUDA `12.8`。

| 实现 | 中位延迟 (ms) | 样本数 |
|---|---:|---:|
| [torch_builtin](<baseline.json>) | 0.010240 | 50 |
| [torch_eager](<candidate.json>) | 0.056752 | 50 |

候选加速比（基线 / 候选）为 **0.1804×**。两份结果均通过正确性检查。

输入来自 `TorchVision ResNet-18 IMAGENET1K_V1` 对实际图像的推理，记录文件的 SHA-256 为 `f275eac8d9ef7ebf6aae219772bdb08a3629ae1ab34fc85560895c19d57139bc`。
模型输入形状为 `[1, 3, 224, 224]`，首选类别为 `Samoyed`。

使用同一份[实验配置](<config.json>)重跑。

下一轮固定输入、dtype 和采样参数，补采两种实现的 CUDA kernel 和 CPU 提交时间线，定位延迟差距。
