# Softmax 多轮实验

[执行计划](plan.json) · [结构化汇总](summary.json)

数据来自 Windows RTX 4060 Laptop 的可核验 CUDA 配对。
原始样本和计时条件保留，重新封存了相对路径和配对身份。
已执行 13 个配对，模式为 `adaptive`。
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
| `torch_builtin` / `nvrtc_fused` | 0.9564× | -14.384 | [-24.608, -4.160] | 90.144 | 当前数据不足以确认收益 |

各实现的 A/A 最大绝对差为 `torch_builtin` 45.072 µs、`nvrtc_fused` 1.024 µs。
A/A 差为第一次减第二次。A/B 差为基线减候选。下表中的所有运行均通过正确性校验。

### A/A

| 对照组 | 轮 | 实际顺序 | 第一次中位数 (µs) | 第二次中位数 (µs) | 配对差 (µs) |
|---|---:|---|---:|---:|---:|
| `torch_builtin` | [1](<synthetic/aa/torch_builtin/1/complete.json>) | `torch_builtin` → `torch_builtin` | [313.328](<synthetic/aa/torch_builtin/1/attempts/000001/1-torch_builtin.json>) | [358.400](<synthetic/aa/torch_builtin/1/attempts/000001/2-torch_builtin.json>) | -45.072 |
| `torch_builtin` | [2](<synthetic/aa/torch_builtin/2/complete.json>) | `torch_builtin` → `torch_builtin` | [359.408](<synthetic/aa/torch_builtin/2/attempts/000001/1-torch_builtin.json>) | [358.816](<synthetic/aa/torch_builtin/2/attempts/000001/2-torch_builtin.json>) | +0.592 |
| `nvrtc_fused` | [1](<synthetic/aa/nvrtc_fused/1/complete.json>) | `nvrtc_fused` → `nvrtc_fused` | [362.400](<synthetic/aa/nvrtc_fused/1/attempts/000001/1-nvrtc_fused.json>) | [362.496](<synthetic/aa/nvrtc_fused/1/attempts/000001/2-nvrtc_fused.json>) | -0.096 |
| `nvrtc_fused` | [2](<synthetic/aa/nvrtc_fused/2/complete.json>) | `nvrtc_fused` → `nvrtc_fused` | [365.056](<synthetic/aa/nvrtc_fused/2/attempts/000001/1-nvrtc_fused.json>) | [364.032](<synthetic/aa/nvrtc_fused/2/attempts/000001/2-nvrtc_fused.json>) | +1.024 |

### A/B

| 对照组 | 轮 | 实际顺序 | 第一次中位数 (µs) | 第二次中位数 (µs) | 配对差 (µs) |
|---|---:|---|---:|---:|---:|
| `torch_builtin` | [1](<synthetic/ab/torch_builtin/1/complete.json>) | `torch_builtin` → `nvrtc_fused` | [308.224](<synthetic/ab/torch_builtin/1/attempts/000001/1-torch_builtin.json>) | [332.832](<synthetic/ab/torch_builtin/1/attempts/000001/2-nvrtc_fused.json>) | -24.608 |
| `torch_builtin` | [2](<synthetic/ab/torch_builtin/2/complete.json>) | `nvrtc_fused` → `torch_builtin` | [315.392](<synthetic/ab/torch_builtin/2/attempts/000001/1-nvrtc_fused.json>) | [311.232](<synthetic/ab/torch_builtin/2/attempts/000001/2-torch_builtin.json>) | -4.160 |

候选初始化使用 NVRTC `12.8`，目标 `sm_89`。编译 87.239 ms，加载模块 0.421 ms，首调及同步 0.405 ms。稳态采样前执行正确性检查和预热。

该场景未采集 Nsight。

## resnet18

形状 `[1, 1000]`，`float32`，每次运行 50 个样本，每个样本 64 次调用。计时方式 `cuda_events_block_mean_ms`。[输入配置](<inputs/resnet18/config.json>)
GPU 为 NVIDIA GeForce RTX 4060 Laptop GPU，驱动 `617.71`。运行环境为 `Windows-11-10.0.26300-SP0`、PyTorch `2.11.0+cu128` 和 CUDA `12.8`。

| 比较 | 加速比中位数 | 配对差中位数 (µs) | 轮间配对差范围 (µs) | A/A 阈值 (µs) | 判定 |
|---|---:|---:|---:|---:|---|
| `torch_builtin` / `nvrtc_fused` | 1.3177× | +3.187 | [-0.816, +13.880] | 18.274 | 当前数据不足以确认收益 |

各实现的 A/A 最大绝对差为 `torch_builtin` 2.025 µs、`nvrtc_fused` 9.137 µs。
A/A 差为第一次减第二次。A/B 差为基线减候选。下表中的所有运行均通过正确性校验。

### A/A

| 对照组 | 轮 | 实际顺序 | 第一次中位数 (µs) | 第二次中位数 (µs) | 配对差 (µs) |
|---|---:|---|---:|---:|---:|
| `torch_builtin` | [1](<resnet18/aa/torch_builtin/1/complete.json>) | `torch_builtin` → `torch_builtin` | [9.112](<resnet18/aa/torch_builtin/1/attempts/000001/1-torch_builtin.json>) | [9.280](<resnet18/aa/torch_builtin/1/attempts/000001/2-torch_builtin.json>) | -0.168 |
| `torch_builtin` | [2](<resnet18/aa/torch_builtin/2/complete.json>) | `torch_builtin` → `torch_builtin` | [9.144](<resnet18/aa/torch_builtin/2/attempts/000001/1-torch_builtin.json>) | [7.119](<resnet18/aa/torch_builtin/2/attempts/000001/2-torch_builtin.json>) | +2.025 |
| `nvrtc_fused` | [1](<resnet18/aa/nvrtc_fused/1/complete.json>) | `nvrtc_fused` → `nvrtc_fused` | [15.008](<resnet18/aa/nvrtc_fused/1/attempts/000001/1-nvrtc_fused.json>) | [19.272](<resnet18/aa/nvrtc_fused/1/attempts/000001/2-nvrtc_fused.json>) | -4.264 |
| `nvrtc_fused` | [2](<resnet18/aa/nvrtc_fused/2/complete.json>) | `nvrtc_fused` → `nvrtc_fused` | [18.161](<resnet18/aa/nvrtc_fused/2/attempts/000001/1-nvrtc_fused.json>) | [9.024](<resnet18/aa/nvrtc_fused/2/attempts/000001/2-nvrtc_fused.json>) | +9.137 |

### A/B

| 对照组 | 轮 | 实际顺序 | 第一次中位数 (µs) | 第二次中位数 (µs) | 配对差 (µs) |
|---|---:|---|---:|---:|---:|
| `torch_builtin` | [1](<resnet18/ab/torch_builtin/1/complete.json>) | `torch_builtin` → `nvrtc_fused` | [13.218](<resnet18/ab/torch_builtin/1/attempts/000001/1-torch_builtin.json>) | [10.031](<resnet18/ab/torch_builtin/1/attempts/000001/2-nvrtc_fused.json>) | +3.187 |
| `torch_builtin` | [2](<resnet18/ab/torch_builtin/2/complete.json>) | `nvrtc_fused` → `torch_builtin` | [7.999](<resnet18/ab/torch_builtin/2/attempts/000001/1-nvrtc_fused.json>) | [7.183](<resnet18/ab/torch_builtin/2/attempts/000001/2-torch_builtin.json>) | -0.816 |
| `torch_builtin` | [3](<resnet18/ab/torch_builtin/3/complete.json>) | `torch_builtin` → `nvrtc_fused` | [34.272](<resnet18/ab/torch_builtin/3/attempts/000001/1-torch_builtin.json>) | [20.392](<resnet18/ab/torch_builtin/3/attempts/000001/2-nvrtc_fused.json>) | +13.880 |

候选初始化使用 NVRTC `12.8`，目标 `sm_89`。编译 34.294 ms，加载模块 0.363 ms，首调及同步 0.028 ms。稳态采样前执行正确性检查和预热。

该场景未采集 Nsight。
