# SDPA Attention 配对实验

[执行计划](plan.json) · [结构化汇总](summary.json)

数据来自可核验的 CUDA 配对，GPU 和运行时版本见各场景。
原始样本和计时条件保留，重新封存了相对路径和配对身份。
已执行 13 个配对，模式为 `adaptive`。
**当前数据不足以确认收益**。 [决策记录](decisions.json) · [复跑配置](rerun.json) · [原始 SHA-256](origin.json)

主基线 `torch_builtin`，默认候选 `sdpa_math`，初始每组 2 轮。
计划中的 Nsight 开关为 `false`。延迟判断使用独立的无追踪运行。
阈值取基线和候选各自 A/A 轮内中位延迟差绝对值最大值的 2 倍。
只有 A/B 各轮方向一致，且配对差值的中位数绝对值超过阈值时，才判断更快或更慢。

## prefill

形状 `[1, 9, 264, 64]`，`float16`，每次运行 50 个样本，每个样本 8 次调用。计时方式 `cuda_events_block_mean_ms`。[输入配置](<inputs/prefill/config.json>)
GPU 为 NVIDIA GeForce RTX 4060 Laptop GPU，驱动 `617.71`。运行环境为 `Windows-11-10.0.26300-SP0`、PyTorch `2.11.0+cu128` 和 CUDA `12.8`。

| 比较 | 加速比中位数 | 配对差中位数 (µs) | 轮间配对差范围 (µs) | A/A 阈值 (µs) | 判定 |
|---|---:|---:|---:|---:|---|
| `torch_builtin` / `sdpa_math` | 0.2075× | -152.865 | [-158.648, -147.082] | 37.496 | 候选更慢 |

各实现的 A/A 最大绝对差为 `torch_builtin` 1.450 µs、`sdpa_math` 18.748 µs。
A/A 差为第一次减第二次。A/B 差为基线减候选。下表中的所有运行均通过正确性校验。

### A/A

| 对照组 | 轮 | 实际顺序 | 第一次中位数 (µs) | 第二次中位数 (µs) | 配对差 (µs) |
|---|---:|---|---:|---:|---:|
| `torch_builtin` | [1](<prefill/aa/torch_builtin/1/complete.json>) | `torch_builtin` → `torch_builtin` | [42.022](<prefill/aa/torch_builtin/1/attempts/000001/1-torch_builtin.json>) | [41.534](<prefill/aa/torch_builtin/1/attempts/000001/2-torch_builtin.json>) | +0.488 |
| `torch_builtin` | [2](<prefill/aa/torch_builtin/2/complete.json>) | `torch_builtin` → `torch_builtin` | [43.208](<prefill/aa/torch_builtin/2/attempts/000001/1-torch_builtin.json>) | [41.758](<prefill/aa/torch_builtin/2/attempts/000001/2-torch_builtin.json>) | +1.450 |
| `sdpa_math` | [1](<prefill/aa/sdpa_math/1/complete.json>) | `sdpa_math` → `sdpa_math` | [217.516](<prefill/aa/sdpa_math/1/attempts/000001/1-sdpa_math.json>) | [236.264](<prefill/aa/sdpa_math/1/attempts/000001/2-sdpa_math.json>) | -18.748 |
| `sdpa_math` | [2](<prefill/aa/sdpa_math/2/complete.json>) | `sdpa_math` → `sdpa_math` | [186.934](<prefill/aa/sdpa_math/2/attempts/000001/1-sdpa_math.json>) | [187.158](<prefill/aa/sdpa_math/2/attempts/000001/2-sdpa_math.json>) | -0.224 |

### A/B

| 对照组 | 轮 | 实际顺序 | 第一次中位数 (µs) | 第二次中位数 (µs) | 配对差 (µs) |
|---|---:|---|---:|---:|---:|
| `torch_builtin` | [1](<prefill/ab/torch_builtin/1/complete.json>) | `torch_builtin` → `sdpa_math` | [40.344](<prefill/ab/torch_builtin/1/attempts/000001/1-torch_builtin.json>) | [198.992](<prefill/ab/torch_builtin/1/attempts/000001/2-sdpa_math.json>) | -158.648 |
| `torch_builtin` | [2](<prefill/ab/torch_builtin/2/complete.json>) | `sdpa_math` → `torch_builtin` | [186.724](<prefill/ab/torch_builtin/2/attempts/000001/1-sdpa_math.json>) | [39.642](<prefill/ab/torch_builtin/2/attempts/000001/2-torch_builtin.json>) | -147.082 |

### SDPA 后端证据

`HuggingFaceTB/SmolLM2-135M-Instruct`，revision `c134cb42e51e0d1f29041149173377c623c99b25`，第 6 层。模型 Q/KV 头数 9/3，实际 SDPA 头数 9/9。
Q/KV 长度 264/264，左 padding 8，参数 `{'scale': 0.125, 'is_causal': False, 'enable_gqa': False}`。
GPU 显存 8585216000 B，cuDNN `91900`，每次运行预热 30 次。原始输入 SHA-256 `f6ae47c89e8c88bfc49cd2c3f37d3a9649d72aebce16f94733060eda45c3d3be`。
计时范围为稳态 SDPA 算子调用。KV cache 构造、模型前向其他算子和恢复输入 layout 在计时区间之外。

| 请求后端 | 探测与实际 ATen 路径 |
|---|---|
| `torch_builtin` | `sdpa_efficient` · `aten::_scaled_dot_product_efficient_attention` |
| `sdpa_flash` | No available kernel. Aborting execution.；Memory efficient kernel not used because:；Memory Efficient attention has been runtime disabled.；Flash attention kernel not used because:；Torch was not compiled with flash attention.；cuDNN attention kernel not used because:；cuDNN attention has been runtime disabled. |
| `sdpa_efficient` | `sdpa_efficient` · `aten::_scaled_dot_product_efficient_attention` |
| `sdpa_cudnn` | dispatch identity or output validation failed；math_check 最大绝对误差 2.31640625；capture_check 最大绝对误差 2.31640625 |
| `sdpa_math` | `sdpa_math` · `aten::_scaled_dot_product_attention_math` |

`torch_builtin` 首轮算子峰值显存增量为 443904 B，计时前输入恢复和 layout 准备耗时 31.897 ms。
`sdpa_math` 首轮算子峰值显存增量为 8222208 B，计时前输入恢复和 layout 准备耗时 5.275 ms。

保留 `torch_builtin`，候选在配对实测中更慢。

该场景未采集 Nsight。

## decode

形状 `[1, 9, 1, 64]`，`float16`，每次运行 50 个样本，每个样本 32 次调用。计时方式 `cuda_events_block_mean_ms`。[输入配置](<inputs/decode/config.json>)
GPU 为 NVIDIA GeForce RTX 4060 Laptop GPU，驱动 `617.71`。运行环境为 `Windows-11-10.0.26300-SP0`、PyTorch `2.11.0+cu128` 和 CUDA `12.8`。

| 比较 | 加速比中位数 | 配对差中位数 (µs) | 轮间配对差范围 (µs) | A/A 阈值 (µs) | 判定 |
|---|---:|---:|---:|---:|---|
| `torch_builtin` / `sdpa_cudnn` | 1.4267× | +25.663 | [+23.654, +42.643] | 64.222 | 当前数据不足以确认收益 |

各实现的 A/A 最大绝对差为 `torch_builtin` 32.111 µs、`sdpa_cudnn` 8.804 µs。
A/A 差为第一次减第二次。A/B 差为基线减候选。下表中的所有运行均通过正确性校验。

### A/A

| 对照组 | 轮 | 实际顺序 | 第一次中位数 (µs) | 第二次中位数 (µs) | 配对差 (µs) |
|---|---:|---|---:|---:|---:|
| `torch_builtin` | [1](<decode/aa/torch_builtin/1/complete.json>) | `torch_builtin` → `torch_builtin` | [107.513](<decode/aa/torch_builtin/1/attempts/000001/1-torch_builtin.json>) | [75.402](<decode/aa/torch_builtin/1/attempts/000001/2-torch_builtin.json>) | +32.111 |
| `torch_builtin` | [2](<decode/aa/torch_builtin/2/complete.json>) | `torch_builtin` → `torch_builtin` | [76.340](<decode/aa/torch_builtin/2/attempts/000001/1-torch_builtin.json>) | [64.018](<decode/aa/torch_builtin/2/attempts/000001/2-torch_builtin.json>) | +12.322 |
| `sdpa_cudnn` | [1](<decode/aa/sdpa_cudnn/1/complete.json>) | `sdpa_cudnn` → `sdpa_cudnn` | [52.730](<decode/aa/sdpa_cudnn/1/attempts/000001/1-sdpa_cudnn.json>) | [54.286](<decode/aa/sdpa_cudnn/1/attempts/000001/2-sdpa_cudnn.json>) | -1.556 |
| `sdpa_cudnn` | [2](<decode/aa/sdpa_cudnn/2/complete.json>) | `sdpa_cudnn` → `sdpa_cudnn` | [56.778](<decode/aa/sdpa_cudnn/2/attempts/000001/1-sdpa_cudnn.json>) | [65.583](<decode/aa/sdpa_cudnn/2/attempts/000001/2-sdpa_cudnn.json>) | -8.804 |

### A/B

| 对照组 | 轮 | 实际顺序 | 第一次中位数 (µs) | 第二次中位数 (µs) | 配对差 (µs) |
|---|---:|---|---:|---:|---:|
| `torch_builtin` | [1](<decode/ab/torch_builtin/1/complete.json>) | `torch_builtin` → `sdpa_cudnn` | [79.090](<decode/ab/torch_builtin/1/attempts/000001/1-torch_builtin.json>) | [55.435](<decode/ab/torch_builtin/1/attempts/000001/2-sdpa_cudnn.json>) | +23.654 |
| `torch_builtin` | [2](<decode/ab/torch_builtin/2/complete.json>) | `sdpa_cudnn` → `torch_builtin` | [55.443](<decode/ab/torch_builtin/2/attempts/000001/1-sdpa_cudnn.json>) | [81.106](<decode/ab/torch_builtin/2/attempts/000001/2-torch_builtin.json>) | +25.663 |
| `torch_builtin` | [3](<decode/ab/torch_builtin/3/complete.json>) | `torch_builtin` → `sdpa_cudnn` | [182.804](<decode/ab/torch_builtin/3/attempts/000001/1-torch_builtin.json>) | [140.161](<decode/ab/torch_builtin/3/attempts/000001/2-sdpa_cudnn.json>) | +42.643 |

### SDPA 后端证据

`HuggingFaceTB/SmolLM2-135M-Instruct`，revision `c134cb42e51e0d1f29041149173377c623c99b25`，第 6 层。模型 Q/KV 头数 9/3，实际 SDPA 头数 9/9。
Q/KV 长度 1/265，左 padding 8，参数 `{'scale': 0.125, 'is_causal': False, 'enable_gqa': False}`。
GPU 显存 8585216000 B，cuDNN `91900`，每次运行预热 30 次。原始输入 SHA-256 `90d133d4759e372306c17b7f2a3802d8e7527fd6df5b4f2ff3471bdf2857d25e`。
计时范围为稳态 SDPA 算子调用。KV cache 构造、模型前向其他算子和恢复输入 layout 在计时区间之外。

| 请求后端 | 探测与实际 ATen 路径 |
|---|---|
| `torch_builtin` | `sdpa_efficient` · `aten::_scaled_dot_product_efficient_attention` |
| `sdpa_flash` | No available kernel. Aborting execution.；Memory efficient kernel not used because:；Memory Efficient attention has been runtime disabled.；Flash attention kernel not used because:；Torch was not compiled with flash attention.；cuDNN attention kernel not used because:；cuDNN attention has been runtime disabled. |
| `sdpa_efficient` | `sdpa_efficient` · `aten::_scaled_dot_product_efficient_attention` |
| `sdpa_cudnn` | `sdpa_cudnn` · `aten::_scaled_dot_product_cudnn_attention` |
| `sdpa_math` | `sdpa_math` · `aten::_scaled_dot_product_attention_math` |

`torch_builtin` 首轮算子峰值显存增量为 2560 B，计时前输入恢复和 layout 准备耗时 3.524 ms。
`sdpa_cudnn` 首轮算子峰值显存增量为 3584 B，计时前输入恢复和 layout 准备耗时 3.743 ms。

继续使用默认策略，当前配对证据不足以确认替换收益。

该场景未采集 Nsight。
