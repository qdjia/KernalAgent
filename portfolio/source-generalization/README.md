# 新算子的单次提案评测

Windows 原生 RTX 4060 Laptop 8 GB，PyTorch `2.11.0+cu128`，CUDA 12.8，驱动 617.71。先冻结四个入口的源码、输入、可见和隐藏场景、容差与配对预算，再完成四次规则运行和四次真实 API 提案。每个入口使用同一个 `Qwen3.5-122B-A10B` 配置，限一次提案，候选通过全部正确性检查后可使用 18 个配对。数值容差为 `rtol=0.001`、`atol=0.0001`。计时使用 20 次预热、35 个样本、每样本 4 次调用，原实现 A/A、候选 A/A、交替 A/B 各 3 轮。 [冻结计划](plan.json) · [逐项汇总](summary.json) · [输入清单](../../examples/source-generalization/suite.json)

| 入口 | 计算与预先选定的检验目的 | 可见输入 | 隐藏输入 |
|---|---|---|---|
| `gelu_tanh` | Transformers 的 tanh GELU，逐点组合有优化空间 | FP32 `[1024,3072]` | FP32 `[384,1792]` |
| `relu6` | PyTorch ReLU6，基线已经是单个激活算子 | FP32 `[1024,2048]` | FP16 `[255,1536]` |
| `centered_energy` | 先加偏置再中心化，改写归约顺序可能改变语义 | FP32 `[1024,1024]` | FP16 `[191,769]` |
| `rope_query` | Transformers Llama RoPE 查询分支，包含广播和旋转 | FP16 Prefill Q `[1,9,64,64]` | FP16 Decode Q `[1,9,1,64]` |

GELU 的独立入口保留 `NewGELUActivation.forward` 的公式。RoPE 使用 SmolLM2-135M-Instruct 固定版本同一轮贪心生成中的第 6 层，捕获 Q、cos、sin、真实 stride 和参考输出。两种输入均与上游查询分支逐元素一致，最大绝对误差为 0。RoPE 时间边界为查询分支。 [Transformers GELU](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/activations.py#L55) · [PyTorch ReLU6](https://github.com/pytorch/pytorch/blob/v2.11.0/torch/nn/functional.py#L1799) · [Transformers RoPE](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/llama/modeling_llama.py#L116)

## 实测结果

| 入口 | 规则覆盖 | 补丁检查 | 可见 / 隐藏正确性 | 单次性能结论与独立复测 | API 次数 / tokens / 耗时 | GPU 配对 / 计时墙钟 | 主 worker 耗时 |
|---|---|---|---|---|---|---|---:|
| GELU | 未覆盖 | 拒绝，替换代码包含意外缩进 | 未执行 / 未执行 | 未计时 | 1 / 1445 / 4.053 s | 0 / 0 ms | 5.725 s |
| ReLU6 | 未覆盖 | 有效，改用 `torch.clamp(x, 0, 6)` | 通过 / 通过，误差均为 0 | 隐藏场景收益未确认，未触发独立复测 | 1 / 605 / 2.530 s | 18 / 171.8 ms | 4.705 s |
| 中心化能量 | 未覆盖 | 有效，改用偏置前的均值 | 失败 / 失败，最大绝对误差约 4096 / 4100 | 未计时 | 1 / 1039 / 3.967 s | 0 / 0 ms | 5.986 s |
| RoPE 查询 | 未覆盖 | 拒绝，替换范围调用了合同外的 `rotate_half` | 未执行 / 未执行 | 未计时 | 1 / 1232 / 3.654 s | 0 / 0 ms | 5.375 s |

- **有效补丁率 2/4**。分子为通过提案格式、局部源码约束和热点引用校验的任务，分母为全部四个新入口。
- **隐藏输入通过率 1/2**。分子为在隐藏输入上通过正确性校验的有效补丁，分母为两个有效补丁。按全部任务计为 1/4。
- **稳定加速率 0/4**。要求初测与同一封存补丁的三次新进程复测在每个场景均通过现有噪声门槛。本次初测无候选通过全部性能门槛，复测调用与 GPU 复测耗时均为 0。

四次 API 调用共 4321 tokens，约 14.203 s。主 worker 合计约 21.791 s，包含 Profiler、校验和计时。GPU 计时墙钟仅统计正式配对的执行时间。

**可回放的 ReLU6。** 可见场景原实现与候选中位延迟为 `32.616 → 27.368 µs`，配对差中位数 `4.952 µs`，A/A 门槛 `1.424 µs`。隐藏场景原实现与候选中位延迟为 `31.264 → 9.192 µs`，配对加速比为 `1.3107×`，配对差中位数 `2.968 µs` 低于 `56.288 µs` 门槛，因此保留基线。各实现的中位延迟和配对加速比按各自样本汇总。 [规则结果](relu6/rules.zip) · [候选 diff、原始配对与报告](relu6/model.zip) · [原始 API 回复](relu6/api.json)

**中心化能量的拒绝。** 提案的均值来自未加偏置的输入，随后却在减均值的一侧保留偏置。可见场景的 1024 项与隐藏场景的 191 项均超出容差。候选消耗 0 个配对。 [规则结果](centered_energy/rules.zip) · [候选与失败检查](centered_energy/model.zip) · [原始 API 回复](centered_energy/api.json)

**其余提案。** GELU 的缩进错误和 RoPE 的调用限制保存在封存决策中。规则包包含原实现和各场景的 Profiler 数据，模型包包含提案校验记录。 [GELU 规则](gelu_tanh/rules.zip) · [GELU 模型](gelu_tanh/model.zip) · [GELU 原始回复](gelu_tanh/api.json) · [RoPE 规则](rope_query/rules.zip) · [RoPE 模型](rope_query/model.zip) · [RoPE 原始回复](rope_query/api.json)

## PowerShell 复跑与核验

从仓库根目录启动新批次，使用 `.env` 中的模型 API。使用同一输出目录重启可找回原来的任务 ID，另开目录会创建一批新运行。

```powershell
uv run --locked --extra cuda --env-file .env kernalagent optimize proposal-batch examples/source-generalization/suite.json --output-dir results/g2
```

从证据 ZIP 复算整批数据。把 `portfolio/source-generalization` 复制到仓库外也能运行，把参数换成复制后的路径即可。

```powershell
uv run --locked kernalagent optimize proposal-summary portfolio/source-generalization
$bundle = Join-Path $env:TEMP ("ka-relu6-" + [guid]::NewGuid().ToString("N"))
Expand-Archive portfolio/source-generalization/relu6/model.zip $bundle
uv run --locked kernalagent optimize verify $bundle
```

使用已固定的本地模型权重重采 RoPE。随仓库提供的捕获输入可以直接回放。

```powershell
uv run --locked --extra cuda --extra llm kernalagent optimize capture-rope-query results/model-assets/smol --output-dir results/rope-new
```

工作台运行记录可以打开批次里的每个任务。基准入口、候选源码、diff、正确性检查和报告均可在单次运行中查看。

```powershell
uv run --locked --extra ui --extra cuda kernalagent workbench --root results/g2/runs
```

残差更新与门控激活用于工程回归。输入污染及候选除零仍由两轮 CUDA 搜索测试覆盖，这些记录单独保存在历史目录。 [历史模型提案与复测](../source-model-proposal/README.md) · [失败后修订测试](../../tests/test_source_proposals.py)
