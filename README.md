# KernalAgent

KernalAgent 在 Windows 上运行 GPU 推理算子的可复现实验。它支持 Softmax、Matmul 和 LayerNorm 的 CUDA 基准测试、离线比较、Nsight Systems 时间线和自然语言实验请求。

## 可续跑的 Softmax Agent 任务

`task` 使用 LangGraph 和 SQLite 在本机运行规则决策。下面的计划回放已保存的 ResNet-18 logits，以 `torch_builtin` 和 `nvrtc_fused` 对比。两组 A/A 和一组 A/B 各有两轮，共 6 个初始配对。预算按完成的唯一配对计数，包含初始计划。

```powershell
$run = [guid]::NewGuid().ToString('N')
uv run --locked --extra graph --extra cuda kernalagent task start examples/softmax-task.json --goal '复核 ResNet-18 logits 的 Softmax 优化收益' --budget 8 --run-id $run
uv run --locked --extra graph --extra cuda kernalagent task status $run
uv run --locked --extra graph --extra cuda kernalagent task resume $run
```

`--root` 默认是 `results/tasks`，三个命令使用同一个根目录。`--run-id` 可省略，启动时会输出生成的 ID。状态 JSON 显示已完成轮数、剩余预算、待执行动作和最后一次决策。另开 PowerShell 时可用同一个 `run_id` 查看或续跑。

| 位置 | 用途 |
|---|---|
| `<root>/checkpoints.sqlite3` | LangGraph 检查点，`thread_id` 等于 `run_id`，保存目标、待执行动作、已验证轮次引用、预算和判定。 |
| `<root>/<run_id>/plan.json` | 已封存的初始计划和配置、输入指纹。 |
| `<root>/<run_id>/<场景>/aa` 和 `ab` | 配对规格、原始计时样本和 `complete.json`。 |
| `<root>/<run_id>/decisions.json`、`summary.json` 和 `report.md` | 完成后导出的动作、依据、证据和报告。`local_gpu` 为实测，`test_fixture` 为测试夹具。 |

图以同步持久化先提交 `NextAction`，随后才调用配对工具。进程在配对产物提交后退出时，续跑会重用同一轮次 ID 和已验证结果，按动作 ID 计数。补测只追加一个 A/B 动作，沿用下一轮编号和交替顺序。证据达到原有判定规则就结束，预算用完仍不明确时报告“当前数据不足以确认收益”。规则接受 `DecisionContext` 并返回 `NextAction`，任务入口校验动作参数及证据引用。每次调用配对工具都持有同一 Windows 用户共享的 GPU 锁，跨不同 `--root` 生效。争用时命令会提示重试，待执行动作保留在 SQLite。该命令的有效计划只执行配对测量，Nsight 采集仍可通过实验入口运行。[LangGraph SQLite 检查点](https://reference.langchain.com/python/langgraph.checkpoint.sqlite/SqliteSaver)

```powershell
uv run --locked --extra graph --extra cuda python -m unittest discover -s tests -v
```

## Softmax 多轮实验

[演示计划](examples/softmax-experiment.json)在同一次运行中测量合成 `[4096, 2048]` 输入和已保存的 ResNet-18 `[1, 1000]` logits。两者使用 `float32`，分别把 `nvrtc_fused` 和 `torch_builtin`、`torch_eager` 比较。Windows 原生 Nsight 采集只针对合成场景的主基线和候选。

```powershell
uv run --locked --extra cuda kernalagent experiment examples/softmax-experiment.json --output-dir results/softmax-demo
```

如果 `nsys.exe` 位于自定义安装目录，可以先把其完整路径赋给 `$env:KERNALAGENT_NSYS`。计划的 `baseline`、`candidate`、`also_compare` 和 `profile` 可通过 `--baseline`、`--candidate`、`--also-compare` 和 `--profile` 或 `--no-profile` 覆盖。每个场景的 `config` 相对于计划文件解析，场景的 `profile` 可关闭全局开启的采集。输出目录须为新目录。

结果目录含可直接复跑的 `plan.json`、`summary.json`、`report.md`、每轮结果和 Nsight 产物。保存的计划记录配置和实际输入的 SHA-256。可用它在新目录复跑，例如只采集独立性能数据。

```powershell
uv run --locked --extra cuda kernalagent experiment results/softmax-demo/plan.json --output-dir results/softmax-repeat --no-profile
```

### 续跑和单轮工具

实验进程中断后，在原运行目录继续。续跑使用该目录中保存的计划和运行 ID。配置或输入的 SHA-256 发生变化时，需要用新目录启动实验。

```powershell
uv run --locked --extra cuda kernalagent experiment --resume results/softmax-demo
```

每轮的 ID 由 `run_id/场景/aa 或 ab/对照实现/轮次` 组成。轮次目录内保存 `spec.json`、编号独立的 `attempts/` 和原子提交的 `complete.json`。完成记录包含两份原始结果的相对路径及 SHA-256。两份结果已落盘且均可验证时，续跑补写完成记录。只有一份有效结果或身份不匹配时，续跑按原顺序重测整对并保留旧尝试。轮次和实验入口使用进程退出后自动释放的系统文件锁。旧格式结果仍可用 `compare` 读取。续跑旧运行目录时，已有的平铺结果会保留，配对轮次按新格式重新采样。

主控或审查程序可以调用 `kernalagent.pair.measure_pair()`，也可以执行一份保存好的轮次规格。`pair` 的标准输出是一份 JSON，包含轮次 ID、尝试编号、两次执行的位置、原始结果路径、中位延迟、计时口径和正确性。`disposition` 表示实测 `measured`、已有结果 `reused` 或补记完成 `recovered`。

```powershell
uv run --locked --extra cuda kernalagent pair results/softmax-demo/synthetic/ab/torch_builtin/1/spec.json --run-dir results/softmax-demo
```

每个场景先测各实现的 A/A 复测，再按 `A→B`、`B→A` 交替执行 A/B。报告用两种实现各自 A/A 的最大绝对差的两倍作为该对照组的阈值，并展示 A/B 的逐轮配对差。各轮方向一致且配对差中位数的绝对值超过阈值时，才判定候选更快或更慢。延迟结论取自无追踪运行。原生 Nsight 失败时报告标记待验收，`capture.json` 保存命令、版本和错误诊断。

合成场景每次放入一个调用，短算子场景每个样本放入 64 个调用。分块样本的 `block_elapsed_ms` 保存整块事件时长，`latencies_ms` 保存除以 `block_size` 后的每调用平均时长。两种方法都可以包含主机提交间隙。`bench` 和 `profile` 也支持通过 `--block-size` 选择分块大小。

`nvrtc_fused` 使用 PyTorch CUDA wheel 随附的 NVRTC，把末维 Softmax 的归约与归一化融合为每行一个 CUDA block。它支持 Windows 上连续、末维宽度不超过 8192 的 `float32` 输入。结果记录架构、编译参数、源码摘要、编译和模块加载时间，以及正确性检查之前的首调及同步时间。CUDA C++ 和运行时编译接口见 [NVIDIA NVRTC 文档](https://docs.nvidia.com/cuda/archive/12.8.0/nvrtc/index.html)。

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

`agent` 在本地用规则解析中英文请求并按意图执行。可写成 `测试 Softmax 4096x2048，基线 torch_builtin，候选 nvrtc_fused，不要采集 Nsight`。`--baseline`、`--candidate`、`--profile` 和 `--no-profile` 也可直接指定。`do not profile` 和 `不要采集 Nsight` 均会把采集开关设为关闭。用 `agent '比较已有实验' --results <baseline.json> <candidate.json>` 可离线分析历史结果，附加 `--profiles <baseline-timeline.json> <candidate-timeline.json>` 会在报告中引用时间线。

模型实验会留下 `config.json`、`logits.json` 和 `experiment/` 下的执行计划、逐轮样本及报告。用保存的 `config.json` 执行 `bench` 可复跑单个实现，或者用 `experiment/plan.json` 复跑多轮实验。配置里的 `input_file` 相对于配置本身解析。批量实验、Profiler 和 Agent 输出目录需是新目录，每次运行可保留完整结果。

仓库附带一次 RTX 4060 Laptop GPU 上的 [ResNet-18 实测报告](examples/resnet18/report.md)，同目录包含可直接使用的配置和真实 logits。
