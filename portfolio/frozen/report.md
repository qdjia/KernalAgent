# Softmax 多轮实验

[执行计划](plan.json) · [结构化汇总](summary.json)

数据来自 Windows RTX 4060 Laptop 的可核验 CUDA 配对。
原始样本和计时条件保留，重新封存了相对路径和配对身份。
已执行 13 个配对，模式为 `planner+reviewer`。
**当前数据不足以确认收益**。 [决策记录](decisions.json) · [复跑配置](rerun.json) · [原始 SHA-256](origin.json)

主基线 `torch_builtin`，候选 `nvrtc_fused`，初始每组 2 轮。
计划中的 Nsight 开关为 `false`。延迟判断使用独立的无追踪运行。
阈值取基线和候选各自 A/A 轮内中位延迟差绝对值最大值的 2 倍。
只有 A/B 各轮方向一致，且配对差值的中位数绝对值超过阈值时，才判断更快或更慢。

## synthetic

形状 `[4096, 2048]`，`float32`，每次运行 50 个样本，每个样本 1 次调用。计时方式 `cuda_events_single_call_ms`。[输入配置](<inputs/synthetic/config.json>)
GPU 为 NVIDIA GeForce RTX 4060 Laptop GPU，驱动 `617.71`。运行环境为 `Windows-11-10.0.26300-SP0`、PyTorch `2.11.0+cu128` 和 CUDA `12.8`。

| 比较 | 加速比中位数 | 配对差中位数 (µs) | 轮间配对差范围 (µs) | A/A 阈值 (µs) | 判定 |
|---|---:|---:|---:|---:|---|
| `torch_builtin` / `nvrtc_fused` | 1.0077× | +2.288 | [-1.536, +6.112] | 3.552 | 当前数据不足以确认收益 |

各实现的 A/A 最大绝对差为 `torch_builtin` 1.024 µs、`nvrtc_fused` 1.776 µs。
A/A 差为第一次减第二次。A/B 差为基线减候选。下表中的所有运行均通过正确性校验。

### A/A

| 对照组 | 轮 | 实际顺序 | 第一次中位数 (µs) | 第二次中位数 (µs) | 配对差 (µs) |
|---|---:|---|---:|---:|---:|
| `torch_builtin` | [1](<synthetic/aa/torch_builtin/1/complete.json>) | `torch_builtin` → `torch_builtin` | [296.944](<synthetic/aa/torch_builtin/1/attempts/000001/1-torch_builtin.json>) | [296.960](<synthetic/aa/torch_builtin/1/attempts/000001/2-torch_builtin.json>) | -0.016 |
| `torch_builtin` | [2](<synthetic/aa/torch_builtin/2/complete.json>) | `torch_builtin` → `torch_builtin` | [296.960](<synthetic/aa/torch_builtin/2/attempts/000001/1-torch_builtin.json>) | [297.984](<synthetic/aa/torch_builtin/2/attempts/000001/2-torch_builtin.json>) | -1.024 |
| `nvrtc_fused` | [1](<synthetic/aa/nvrtc_fused/1/complete.json>) | `nvrtc_fused` → `nvrtc_fused` | [298.832](<synthetic/aa/nvrtc_fused/1/attempts/000001/1-nvrtc_fused.json>) | [297.984](<synthetic/aa/nvrtc_fused/1/attempts/000001/2-nvrtc_fused.json>) | +0.848 |
| `nvrtc_fused` | [2](<synthetic/aa/nvrtc_fused/2/complete.json>) | `nvrtc_fused` → `nvrtc_fused` | [300.784](<synthetic/aa/nvrtc_fused/2/attempts/000001/1-nvrtc_fused.json>) | [299.008](<synthetic/aa/nvrtc_fused/2/attempts/000001/2-nvrtc_fused.json>) | +1.776 |

### A/B

| 对照组 | 轮 | 实际顺序 | 第一次中位数 (µs) | 第二次中位数 (µs) | 配对差 (µs) |
|---|---:|---|---:|---:|---:|
| `torch_builtin` | [1](<synthetic/ab/torch_builtin/1/complete.json>) | `torch_builtin` → `nvrtc_fused` | [305.104](<synthetic/ab/torch_builtin/1/attempts/000001/1-torch_builtin.json>) | [298.992](<synthetic/ab/torch_builtin/1/attempts/000001/2-nvrtc_fused.json>) | +6.112 |
| `torch_builtin` | [2](<synthetic/ab/torch_builtin/2/complete.json>) | `nvrtc_fused` → `torch_builtin` | [298.864](<synthetic/ab/torch_builtin/2/attempts/000001/1-nvrtc_fused.json>) | [297.328](<synthetic/ab/torch_builtin/2/attempts/000001/2-torch_builtin.json>) | -1.536 |

候选初始化使用 NVRTC `12.8`，目标 `sm_89`。编译 106.860 ms，加载模块 0.455 ms，首调及同步 0.402 ms。稳态采样前执行正确性检查和预热。

该场景未采集 Nsight。

## resnet18

形状 `[1, 1000]`，`float32`，每次运行 50 个样本，每个样本 64 次调用。计时方式 `cuda_events_block_mean_ms`。[输入配置](<inputs/resnet18/config.json>)
GPU 为 NVIDIA GeForce RTX 4060 Laptop GPU，驱动 `617.71`。运行环境为 `Windows-11-10.0.26300-SP0`、PyTorch `2.11.0+cu128` 和 CUDA `12.8`。

| 比较 | 加速比中位数 | 配对差中位数 (µs) | 轮间配对差范围 (µs) | A/A 阈值 (µs) | 判定 |
|---|---:|---:|---:|---:|---|
| `torch_builtin` / `nvrtc_fused` | 1.0824× | +0.768 | [-1.727, +19.032] | 6.053 | 当前数据不足以确认收益 |

各实现的 A/A 最大绝对差为 `torch_builtin` 3.027 µs、`nvrtc_fused` 2.268 µs。
A/A 差为第一次减第二次。A/B 差为基线减候选。下表中的所有运行均通过正确性校验。

### A/A

| 对照组 | 轮 | 实际顺序 | 第一次中位数 (µs) | 第二次中位数 (µs) | 配对差 (µs) |
|---|---:|---|---:|---:|---:|
| `torch_builtin` | [1](<resnet18/aa/torch_builtin/1/complete.json>) | `torch_builtin` → `torch_builtin` | [10.316](<resnet18/aa/torch_builtin/1/attempts/000001/1-torch_builtin.json>) | [7.290](<resnet18/aa/torch_builtin/1/attempts/000001/2-torch_builtin.json>) | +3.027 |
| `torch_builtin` | [2](<resnet18/aa/torch_builtin/2/complete.json>) | `torch_builtin` → `torch_builtin` | [7.440](<resnet18/aa/torch_builtin/2/attempts/000001/1-torch_builtin.json>) | [9.994](<resnet18/aa/torch_builtin/2/attempts/000001/2-torch_builtin.json>) | -2.554 |
| `nvrtc_fused` | [1](<resnet18/aa/nvrtc_fused/1/complete.json>) | `nvrtc_fused` → `nvrtc_fused` | [8.365](<resnet18/aa/nvrtc_fused/1/attempts/000001/1-nvrtc_fused.json>) | [10.632](<resnet18/aa/nvrtc_fused/1/attempts/000001/2-nvrtc_fused.json>) | -2.268 |
| `nvrtc_fused` | [2](<resnet18/aa/nvrtc_fused/2/complete.json>) | `nvrtc_fused` → `nvrtc_fused` | [8.728](<resnet18/aa/nvrtc_fused/2/attempts/000001/1-nvrtc_fused.json>) | [9.442](<resnet18/aa/nvrtc_fused/2/attempts/000001/2-nvrtc_fused.json>) | -0.714 |

### A/B

| 对照组 | 轮 | 实际顺序 | 第一次中位数 (µs) | 第二次中位数 (µs) | 配对差 (µs) |
|---|---:|---|---:|---:|---:|
| `torch_builtin` | [1](<resnet18/ab/torch_builtin/1/complete.json>) | `torch_builtin` → `nvrtc_fused` | [10.079](<resnet18/ab/torch_builtin/1/attempts/000001/1-torch_builtin.json>) | [9.311](<resnet18/ab/torch_builtin/1/attempts/000001/2-nvrtc_fused.json>) | +0.768 |
| `torch_builtin` | [2](<resnet18/ab/torch_builtin/2/complete.json>) | `nvrtc_fused` → `torch_builtin` | [11.311](<resnet18/ab/torch_builtin/2/attempts/000001/1-nvrtc_fused.json>) | [9.584](<resnet18/ab/torch_builtin/2/attempts/000001/2-torch_builtin.json>) | -1.727 |
| `torch_builtin` | [3](<resnet18/ab/torch_builtin/3/complete.json>) | `torch_builtin` → `nvrtc_fused` | [34.856](<resnet18/ab/torch_builtin/3/attempts/000001/1-torch_builtin.json>) | [15.824](<resnet18/ab/torch_builtin/3/attempts/000001/2-nvrtc_fused.json>) | +19.032 |

候选初始化使用 NVRTC `12.8`，目标 `sm_89`。编译 38.986 ms，加载模块 0.325 ms，首调及同步 0.027 ms。稳态采样前执行正确性检查和预热。

该场景未采集 Nsight。
