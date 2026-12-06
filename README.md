# KernalAgent

KernalAgent 在 Windows 上运行 GPU 推理算子的可复现实验。它支持 Softmax、Matmul 和 LayerNorm 的 CUDA 基准测试、离线比较、Nsight Systems 时间线和自然语言实验请求。

## 运行 Softmax 实验

在装有 NVIDIA 驱动的 Windows x64 上，进入仓库根目录。项目使用 Python 3.12，`cuda` 可选依赖从[南京大学 PyTorch 镜像](https://mirrors.nju.edu.cn/pytorch/whl/cu128/torch/)安装锁定的 `torch==2.11.0+cu128`。

```powershell
uv sync --locked --extra cuda
uv run --locked --extra cuda kernalagent bench examples/softmax.json --implementation torch_builtin --output results/builtin.json
uv run --locked --extra cuda kernalagent bench examples/softmax.json --implementation torch_eager --output results/eager.json
uv run --offline --no-sync kernalagent compare results/builtin.json results/eager.json
```

`examples/softmax.json` 可配置 `shape`、`dtype`、`warmup`、`samples` 和 `seed`。`dtype` 支持 `float32`、`float16` 和在 GPU 上原生支持的 `bfloat16`。固定种子生成 CPU `float32` 正态输入，再转换为所需 dtype 并放到 GPU。

`torch_builtin` 直接调用 `torch.softmax`。`torch_eager` 用 PyTorch 张量操作实现减最大值、指数、求和和除法，以 `float32` 计算并转换回输入 dtype。两者都先根据内置实现校验形状、dtype 和数值。失败时保存正确性诊断并返回非零退出码，采样数组为空。

每个样本用同一 CUDA stream 上的两个事件围住一次算子调用，单位为毫秒。输入准备、输出校验和已配置的预热均在采样之前完成。该区间可以包含主机提交操作时的间隙。驱动、电源状态和后台负载可能造成重复运行之间的延迟波动。CUDA events 的计时细节见 [PyTorch CUDA semantics](https://docs.pytorch.org/docs/2.11/notes/cuda.html)。

## 离线复核

`compare` 用 `latencies_ms` 的原始样本计算中位数和样本数。加速比为基线中位数除以候选中位数，小于 1 表示候选更慢。工具会检查算子、配置、GPU、运行环境、计时方法和正确性条件，条件不一致或样本无效时返回非零退出码。

安装过项目即可离线比较，比较命令只用 Python 标准库。仓库附带 RTX 4060 Laptop GPU 的两份实测结果，各包含 50 个样本。

```powershell
uv run --offline --no-sync kernalagent compare examples/results/softmax-torch-builtin.json examples/results/softmax-torch-eager.json
```

## 批量实验

`suite` 配置指定 `operator`、`baseline`、`candidate` 和 `cases`。每个用例有独立的形状、dtype、预热次数、采样次数和种子。`matmul` 的形状 `[M,K,N]` 对应 `[M,K] @ [K,N]`，参考为 `torch.mm`，候选为等价的 `torch.einsum`。`layernorm` 在末维计算，固定 `eps=1e-5`，无仿射参数。

```powershell
uv run --locked --extra cuda kernalagent suite examples/matmul-suite.json --output-dir results/matmul
uv run --locked --extra cuda kernalagent suite examples/layernorm-suite.json --output-dir results/layernorm
```

每个用例保存配置、两份原始结果和报告，根目录的 `report.md` 汇总所有形状。算子实现在 `operators.py` 中注册，配置校验、CLI 和报告流程共用。

## Nsight Systems 采集和离线导入

安装 [NVIDIA Nsight Systems](https://developer.nvidia.com/nsight-systems/get-started)，使 `nsys.exe` 在 PATH 上，或将它的完整路径赋给 `$env:KERNALAGENT_NSYS`。采集会为每次基准测试标注唯一 NVTX 区间，导出 SQLite 并根据 CUDA correlation ID 关联该区间内的 CPU API 和 GPU kernel。

```powershell
uv run --locked --extra cuda kernalagent profile examples/softmax.json --implementation torch_builtin --output-dir results/softmax-profile-base
uv run --locked --extra cuda kernalagent profile examples/softmax.json --implementation torch_eager --output-dir results/softmax-profile-eager
uv run --offline --no-sync kernalagent report results/softmax-profile-base/run.json results/softmax-profile-eager/run.json --profiles results/softmax-profile-base/timeline.json results/softmax-profile-eager/timeline.json --config examples/softmax.json --output results/softmax-profile-report.md
```

报告会核对 Profiler 运行和性能结果的实验条件。可先在同一环境执行 `bench`，把独立于追踪采集的性能结果作为报告的前两个参数。离线导入可使用 `import-profile run.json timeline.sqlite --output imported.json`。直接导入 `.nsys-rep` 需要本机 Nsight Systems 执行 SQLite 导出。

[Softmax 追踪报告](examples/nsight/report.md)随附两份原始 Nsight 记录、SQLite 导出和逐事件时间线。该组数据在本机 RTX 4060 Laptop GPU 的 WSL2 环境采集，并在 Windows 上完成离线导入复核。

## 用一句话启动真实模型实验

```powershell
uv run --locked --extra cuda --extra model kernalagent agent '用 ResNet-18 对实际图像做推理，比较分类 logits 的 Softmax，float32，预热 20 次，采样 50 次' --output-dir results/resnet18
```

实验使用 [TorchVision ResNet-18](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.resnet18.html) 的 `IMAGENET1K_V1` 权重和 PyTorch Hub 的示例图像。首次运行下载并校验文件，也可用 `--image` 指定本地图像。模型实际运行 CUDA 推理，将 logits 和 workload 来源保存到 `logits.json`。Softmax 在这份实际输入上调用两种实现。报告中的性能数字描述 Softmax 后处理。

`agent` 在本地用规则解析中英文请求并按意图执行。合成实验可写成 `测试 LayerNorm 512x1024，float32，预热 20，采样 50`。写明 `采集 Nsight` 可同时生成两份 Profiler 记录。用 `agent '比较已有实验' --results <baseline.json> <candidate.json>` 可离线分析历史结果，附加 `--profiles <baseline-timeline.json> <candidate-timeline.json>` 会在报告中引用时间线。

模型实验会留下 `plan.json`、`config.json`、`logits.json`、两份结果和 `report.md`。用保存的 `config.json` 分别执行 `bench` 即可复跑算子，配置里的 `input_file` 相对于配置本身解析。批量实验、Profiler 和 Agent 输出目录需是新目录，每次运行可保留完整结果。

仓库附带一次 RTX 4060 Laptop GPU 上的 [ResNet-18 实测报告](examples/resnet18/report.md)，同目录包含可直接使用的配置和真实 logits。
