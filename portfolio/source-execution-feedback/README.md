# 执行事实如何影响第二次提案

Windows RTX 4060 Laptop 8 GB、驱动 617.71、PyTorch 2.11.0+cu128、CUDA 12.8。两种条件使用同一配置的 Qwen3.5-122B-A10B，各任务各一次真实修订调用，四次调用合计。两组共用首轮代码、正确性、配对、失败原因、基线热点和可见输入。执行证据组额外收到可见场景的 ATen 序列、源码行、可观察复制和输出存储、设备 kernel 数量及活动时间，并须引用原样的执行事实 ID。正式配对沿用默认未追踪 CUDA Events，每块 4 次调用，20 次预热、35 个样本、每组 3 轮原实现 A/A、候选 A/A 和交替 A/B。本地选择输入不进入提示。 [冻结计划](study.json) · [离线汇总](summary.json)

## 归档复验

以下是单独在可见场景重采的 Profiler 数据。kernel 数量和活动时长按 **三次入口调用** 计。ATen 行与输出存储观察按一次调用呈现。输出使用不同于该操作输入的张量存储是物化线索，不能据此推断总分配量或内存流量。正式延迟结论依据未追踪配对。

| 归档候选 | 可见操作变化 | CUDA kernel 数 | kernel 活动合计 µs | 诊断墙钟 |
|---|---|---:|---:|---:|
| Normalized Blend 首轮 | 第 9 行由 aten.div.Tensor 改为 aten.div.Tensor_mode。ATen 仍为每次 5 项，观察到的独立输出仍为 5 项 | 15 → 15 | 494.589 → 559.294 | 1.677 s |
| Normalized Blend 第二轮 | 第 8 行少一次 aten.clamp 以及对应的独立输出。历史可见和本地选择的配对差仍低于各自门槛 | 15 → 12 | 490.622 → 636.158 | 1.666 s |
| 历史残差更新 | 原第 5、6 行的 aten.mul 和 aten.add 由第 5 行的 aten.addcmul 替代，独立输出由 2 项降至 1 项 | 6 → 3 | 2861.495 → 1650.992 | 1.802 s |

Normalized Blend 第二轮减少了 kernel 数，但该次 trace 的活动时长仍较高。独立进程的计时研究也未确认该补丁收益。 [首轮追踪](archived-traces/blend-first.json) · [第二轮追踪](archived-traces/blend-second.json) · [残差追踪](archived-traces/residual.json) · [计时对照](../source-timing-study/README.md)

## 共用首轮的真实修订

Normalized Blend 使用历史真实模型首轮 proposal-1，两个场景正确性通过，原收益未确认。Gated Logits 是新增的 SmolLM2 logits 后处理案例。用固定模型资产捕获 37 个 Prefill 位置和同一次推理的缓存 Decode，取前 2048 个词表值，FP16 张量为 [1,37,2048] 和 [1,1,2048]。它的首轮由固定测试回复把 Python 乘法改成显式 torch.mul，真实 CUDA 检查的两场景误差均为 0，收益未确认。该固定回复不计入四次真实修订。 [历史首轮](../source-proposal-revision/normalized_blend/evidence.zip) · [Gated Logits 首轮与捕获输入](gated-seed.zip) · [Gated Logits 源码](../../examples/source-execution-feedback/gated_logits.py)

| 任务与条件 | 有效补丁及相对首轮的执行变化 | 可见 / 本地正确性和正式判定 | tokens / API 耗时 | 决策追踪 / 事后追踪 | CUDA 配对 |
|---|---|---|---|---|---:|
| Normalized Blend · 现有反馈 | 有。去掉 clamp，可见 kernel 15 → 12 | 通过 / 通过，最大误差 0。可见更快，本地收益未确认 | 1815 / 28.270 s | 0 / 1449.495 ms | 18 |
| Normalized Blend · 加执行事实 | 原始回复也提出去掉 clamp，遗漏执行事实 ID，验证拒绝 | 未执行 / 未执行 | 2346 / 2.719 s | 85.064 / 0 ms | 0 |
| Gated Logits · 现有反馈 | 有。替换为显式 torch.square 和 torch.mul，执行签名相同，可见 kernel 仍为 11 | 通过 / 通过，最大误差 0。两场景收益未确认 | 1545 / 4.732 s | 0 / 22.656 ms | 18 |
| Gated Logits · 加执行事实 | 有。内联两处 scores.float()，多一次 aten._to_copy，可见 kernel 11 → 14 | 通过 / 通过，最大误差 0。两场景均判回退 | 2074 / 4.406 s | 22.032 / 23.064 ms | 18 |

Normalized Blend 现有反馈组的可见配对差为 5.856 µs，超过 3.056 µs 门槛。其本地选择差为 9.984 µs，低于 44.592 µs 门槛。Gated Logits 执行证据组声称内联可融合内核，Profiler 实际观测到更多转换。Prefill 和 Decode 的配对差中位数分别为 −16.528 和 −20.992 µs，均越过各自负向噪声门槛 11.872 和 18.928 µs。 [Normalized Blend 现有反馈](normalized_blend/existing/evidence.zip) · [Normalized Blend 执行证据组](normalized_blend/execution/evidence.zip) · [Gated Logits 现有反馈](gated_logits/existing/evidence.zip) · [Gated Logits 执行证据组](gated_logits/execution/evidence.zip)

执行证据组的有效率为 1/2，现有反馈组为 2/2。在通过验证且进入计时的修订中，执行未变化由 1/2 变为 0/1。额外的引用要求挡下一条与对照实际提出同一删除操作的回复；通过的一条增加了操作并发生回退。这两例没有证据支持修订质量提高。两组均无补丁通过所有场景的性能门槛，保留原实现，未触发三次独立复测。

两组各用 2 次模型调用。执行证据组额外用 **1060 tokens、107.096 ms 决策追踪**，正式配对从 36 降至 18，差来自一次提案被拒绝。API 墙钟实测为现有反馈 33.001 s、执行证据 7.125 s，每个条件每例只采一次，API 耗时差未做复测。事后追踪单列，未进入模型提示或正式计时。 [Normalized Blend 被拒绝的原始回复](normalized_blend/execution/api.json) · [Gated Logits 回退的原始回复](gated_logits/execution/api.json) · [Gated Logits 事后执行追踪](gated_logits/execution/evaluation-trace.json)

## Windows 复跑

从仓库根目录使用已封存首轮做同起点修订。复用相同输出目录会读取已提交的提案、追踪与配对。

~~~powershell
uv run --locked --extra cuda --env-file .env kernalagent optimize revision-study examples/source-execution-feedback/study.json --output-dir results/execution-study
uv run --locked kernalagent optimize revision-summary portfolio/source-execution-feedback
~~~

普通模型任务可给 optimize start 追加 --execution-feedback。首轮正确且收益未确认、预算仍可覆盖修订时才做可见输入追踪。独立执行对照用 optimize execution-diff，指定已解包证据和已测候选 ID。每组修订 ZIP 可解包后用 optimize verify 验证，内嵌首轮包。

若需从固定本地 SmolLM2 权重重新采集 Gated Logits，可用以下命令生成新起点证据。对照发布结果继续绑定已归档的首轮包。

~~~powershell
$fixture = 'examples/source-execution-feedback'
uv run --locked --extra cuda --extra llm python examples/source-proposal-quality/capture_logits.py results/model-assets/smol results/gated-inputs.json --source "$fixture/gated_logits.py" --entry gated_logits --tokens 37
uv run --locked --extra cuda python "$fixture/prepare_seed.py" results/gated-inputs.json results/gated-seed.zip
~~~
