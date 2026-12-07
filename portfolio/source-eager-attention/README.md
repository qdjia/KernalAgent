# SmolLM2 Eager Attention 双输出回放

这是第二个官方源码算例。上游是 Transformers `v4.57.6` 的 `eager_attention_forward` 和它调用的 `repeat_kv`。基线保留计算顺序，将 `module.num_key_value_groups` 与 `module.training` 变为显式参数，省去上游函数体未读取的 `**kwargs`。安装文件与已核验 tag 源码的 SHA-256 为 `31bf660a663259134324bc65da4e155951dc89c5ca46471d2325a9938e859e26`。 [官方入口，第 171 行](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/llama/modeling_llama.py#L171) · [上游许可](../source-rmsnorm/LICENSE-TRANSFORMERS)

使用锁定的 `HuggingFaceTB/SmolLM2-135M-Instruct` ModelScope 版本 `c134cb42e51e0d1f29041149173377c623c99b25`。一次 greedy 生成在第 6 层 `model.layers.6.self_attn` 捕获 RoPE 和 KV cache 更新后的输入，Q/K/V 在 `repeat_kv` 之前记录。样例为仓库的气象站 prompt，Prefill 的 128 个位置含 8 个左 padding。两个场景均保存真实的 FP16 添加型 mask、`scale=0.125`、GQA 分组 3、dropout 0、`training=False`，以及确切 token ID、输入布局与官方输出。 [公开样例与模型装载](../../src/kernalagent/attention_capture.py)

| 场景 | Q | K 与 V 各自形状 | Mask | 返回 output / weights |
|---|---|---|---|---|
| Prefill | `[1, 9, 128, 64]` | `[1, 3, 128, 64]` | `[1, 1, 128, 128]` | `[1, 128, 9, 64]` / `[1, 9, 128, 128]` |
| 缓存单 token Decode | `[1, 9, 1, 64]` | `[1, 3, 129, 64]` | `[1, 1, 1, 129]` | `[1, 1, 9, 64]` / `[1, 9, 1, 129]` |

重放保留 stride。例如 Prefill Q 的 stride 是 `[73728, 64, 576, 1]`。薄适配基线与捕获时官方调用的两个输出，在两个场景中的最大绝对误差均为 0。候选的 Prefill output 和 weights 误差均为 0，Decode 分别为 `5.96046e-8` 和 0。比较同时校验结构、shape、dtype、stride 和数值，计时前完成。`operator_replay_v1` 的 `output` 增加命名的两张量 tuple 表示，沿用单张量格式、张量恢复和现有比较器。 [捕获输入和首轮原始样本](evidence.zip)

## 改写与 Profiler

基线 Profiler 在适配源码第 16 行的 `repeat_kv` reshape 观察到扩头 `aten.clone`，该行在 Prefill 和 Decode 的 3 次观测中分别累计约 16.5 和 16.2 µs。候选 `llama_gqa:L20` 将同一 KV 头对应的多组 Q 折叠到矩阵行，QK 和 PV 直接与 3 个原 KV 头做分组矩阵乘法。保留显式 mask、FP32 softmax、dropout 参数、两个输出及最后的 `transpose().contiguous()`。该规则匹配固定 eager 函数体，要求 FP16 的 Q/K/V、可广播的添加型 mask、匹配的 GQA 分组和无 dropout 推理。完整入口 CUDA Events 包含 `reshape` 可能触发的复制和结果整理。 [候选 diff](candidate.patch)

独立 trace 的每个块包含 16 次调用。Prefill 的 `aten::clone` 从 48 降到 32，Decode 从 32 降到 0。CUDA kernel 活动计数分别从 144 降到 128、128 降到 96。Prefill 的非连续 Q 仍可能在分组 reshape 时复制。正式配对独立于 tracing。 [Profiler 索引与时间范围](timing/profile.json) · [四份时间线的 SHA-256](timing/SHA256SUMS)

## Windows RTX 4060 实测

四个独立 worker 使用相同源码、捕获数据、候选和 PyTorch `2.11.0+cu128`。每次预热 20 次，每块 16 次完整调用、40 个样本，每场景做 3 个原实现 A/A、3 个候选 A/A、3 个交替 A/B。保持现有判定。下表的加速比是配对比值的中位数，配对差一列同时给出中位数与当次 A/A 阈值。

| 运行末两位 | 场景 | 原实现 → 候选中位数 | 配对差 / A/A 阈值 | 加速比 | 判定 |
|---|---|---:|---:|---:|---|
| [71](evidence.zip) | Prefill | 214.859 → 181.599 µs | 32.148 / 21.932 µs | 1.179× | 候选更快 |
| 71 | Decode | 194.167 → 146.105 µs | 46.810 / 12.610 µs | 1.320× | 候选更快 |
| [72](72.zip) | Prefill | 234.537 → 195.829 µs | 38.819 / 30.444 µs | 1.198× | 候选更快 |
| 72 | Decode | 207.919 → 159.663 µs | 52.087 / 13.592 µs | 1.326× | 候选更快 |
| [73](73.zip) | Prefill | 243.643 → 207.036 µs | 28.422 / 37.450 µs | 1.137× | 收益未确认 |
| 73 | Decode | 209.958 → 157.117 µs | 46.074 / 23.470 µs | 1.289× | 候选更快 |
| [74](74.zip) | Prefill | 233.729 → 200.208 µs | 32.127 / 25.314 µs | 1.160× | 候选更快 |
| 74 | Decode | 212.221 → 160.941 µs | 51.280 / 30.080 µs | 1.319× | 候选更快 |

**Decode 4/4 通过，Prefill 3/4 通过。** 本轮数据支持该 Decode 输入上的局部优化。Prefill 的跨运行收益仍未确认，暂缓对两个场景统一应用补丁。当前范围是单层 eager 函数，整模型生成与其他形状的收益待核实。 [机器可读汇总](summary.json) · [工作台截图](workbench.png)

## 采集、回放和核验

从仓库根目录运行。模型资产沿用 [SmolLM2 权重与哈希说明](../../README.md#从固定权重采集并运行)。指定新目录重新采集。

```powershell
uv run --locked --extra cuda --extra llm kernalagent optimize capture-eager-attention results/model-assets/smol --output-dir results/eager-capture
```

证据包包含张量、基线和候选源码以及原始配对。以下命令使用发布的输入直接回放。工作台可选 **优化源码 → SmolLM2 Eager Attention 实测输入**。逐次结果可在 `report.md`、候选证据和热点表查看。

```powershell
$replay = Join-Path $env:TEMP ('ka-eager-' + [guid]::NewGuid().ToString('N'))
Expand-Archive portfolio/source-eager-attention/evidence.zip $replay
uv run --locked kernalagent optimize verify $replay
uv run --locked --extra cuda kernalagent optimize start "$replay/original.py" --entry llama_eager_attention --inputs "$replay/input-spec.json" --max-candidates 1 --pair-budget 18 --mode rules
```

重新核验四次原始测量并生成汇总。

```powershell
$root = Join-Path $env:TEMP ('ka-eager-batch-' + [guid]::NewGuid().ToString('N'))
$names = @('evidence', '72', '73', '74')
$bundles = @($names | ForEach-Object {
    $target = Join-Path $root $_
    Expand-Archive "portfolio/source-eager-attention/$_.zip" $target
    $target
})
uv run --locked kernalagent optimize summarize @bundles
```

首次验收后，将 RMSNorm 和 eager 的两套采集实现合并。版本与权重固定、prompt、生成、参考重放校验和写入只走一条路径，两种算子分别只保留必要的适配和挂钩。两份重新采集的源码和输入都与各自首次归档逐字节一致。恢复验收在第一个配对落盘后退出，随后用原运行 ID 续跑，复用 1 个已提交配对，最终为 18 个唯一配对。 [恢复记录](recovery.json) · [恢复证据](recovery.zip)

Windows 全量 56 项测试、16 份历史证据核验通过。清理后重跑了真实单张量 RMSNorm 的 18 个配对和旧 SDPA 采集。四次 eager 证据和工作台导出的第 73 次均在仓库外复算。
