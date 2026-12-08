# 模型首轮提案的同预算对照

三项新入口在模型调用前冻结源码、输入、目标、容差和预算。Windows RTX 4060 Laptop 8 GB，PyTorch `2.11.0+cu128`，CUDA 12.8，驱动 617.71。两版均用环境中的 `Qwen3.5-122B-A10B`，每例调用一次，无审查。每个可测候选拥有 18 个配对预算。两版均使用 20 次预热、35 个样本、每样本 4 次调用、各 3 轮的原实现 A/A、候选 A/A 和交替 A/B，数值容差为 `rtol=0.001`、`atol=0.0001`。 [评测集](../../examples/source-proposal-quality/suite.json) · [原版冻结计划](legacy/plan.json) · [上下文版冻结计划](contextual/plan.json)

| 入口 | 可见输入 | 隐藏输入 |
|---|---|---|
| Squareplus | FP32 `[1536,2048]` | FP32 `[767,1229]` |
| L1 距离 | 两个 FP32 `[2048,1536]` | 两个 FP16 `[1103,1027]` |
| Logit Softcap | SmolLM2 Prefill 的 24 个位置，FP16 `[1,24,2048]` | 同次推理缓存单 token Decode，FP16 `[1,1,2048]` |

Logit Softcap 是作用于真实模型输出的独立后处理。采集保留 SmolLM2 最终 logits 的前 2048 个词表值、步幅 `[1179648,49152,1]` 和 `[49152,49152,1]`、贪心接续 token、模型及资产指纹。两种张量回放与捕获参考的最大绝对误差均为 0。 [捕获脚本](../../examples/source-proposal-quality/capture_logits.py) · [捕获输入](../../examples/source-proposal-quality/logit_softcap.json)

## 逐例结果

| 策略 | 入口 | 有效补丁 | 可见 / 隐藏正确性 | 首轮性能 | API 耗时 / tokens | GPU 配对 |
|---|---|---|---|---|---|---:|
| 原版 | Squareplus | 是 | 失败 / 失败，`addcmul` 首参是标量 | 0 配对 | 3.394 s / 1048 | 0 |
| 上下文版 | Squareplus | 是 | 通过 / 通过，误差均为 0 | 0.9798× / 0.9683×，两场景均落在噪声内 | 9.948 s / 1172 | 18 |
| 原版 | L1 距离 | 是 | 通过 / 通过，误差均为 0 | 1.3706× / 1.2159×，隐藏收益未确认 | 3.273 s / 929 | 18 |
| 上下文版 | L1 距离 | 是 | 通过 / 通过，误差均为 0 | 1.3417× / 1.4766×，隐藏收益未确认 | 3.359 s / 1094 | 18 |
| 原版 | Logit Softcap | 否，`torch.div` 超出允许调用 | 未执行 / 未执行 | 0 配对 | 3.597 s / 930 | 0 |
| 上下文版 | Logit Softcap | 否，`torch.div` 超出允许调用 | 未执行 / 未执行 | 0 配对 | 4.265 s / 1082 | 0 |

上下文版的 Squareplus 真实回复带一致的前导缩进。程序归一化后保留公式，将 `x * x` 换成 `torch.square(x)`。隐藏差值中位数为 `-5.416 µs`，A/A 门槛为 `186.832 µs`，收益未确认。L1 距离的两版都把 `max(d,-d)` 改为 `abs(d)`。上下文版隐藏场景的点估计为 `1.4766×`，配对差中位数只有 `16.160 µs`，低于 `143.456 µs` 门槛。 [Squareplus 对照证据](legacy/squareplus/model.zip) · [Squareplus 上下文版证据和原始回复](contextual/squareplus/model.zip) · [上下文版 API 回复](contextual/squareplus/api.json) · [L1 距离原版](legacy/l1_distance/model.zip) · [L1 距离上下文版](contextual/l1_distance/model.zip)

| 指标 | 原版 | 上下文版 | 变化 |
|---|---:|---:|---:|
| 整批用例 / 已有规则覆盖 / 实际发起模型提案 | 3 / 0 / 3 | 3 / 0 / 3 | 0 / 0 / 0 |
| 有效补丁 / 实际发起提案 | 2/3 | 2/3 | 有效补丁数不变 |
| 隐藏正确性通过 / 有效补丁 | 1/2 | 2/2 | 多通过 1 例 |
| 稳定加速 / 整批用例 | 0/3 | 0/3 | 0 |
| 稳定加速 / 模型受评 | 0/3 | 0/3 | 0 |
| API 次数 / tokens | 3 / 2907 | 3 / 3348 | 0 / +441 |
| API 耗时 | 10.264 s | 17.572 s | +7.308 s |
| GPU 配对 / 配对计时墙钟 | 18 / 1.033 s | 36 / 2.306 s | +18 / +1.273 s |
| 主 worker 合计耗时 | 18.003 s | 26.954 s | +8.952 s |

本次 API 耗时差主要来自 Squareplus 单次调用。两版均有候选通过数值验证，但没有候选在全部场景越过首轮性能门槛，三次独立复测没有触发。结果限于这三例和当前运行条件。 [原版机器可读结果](legacy/summary.json) · [上下文版机器可读结果](contextual/summary.json)

## 修订与开发回归

- 单列的 Logit Softcap 修订任务用了两次真实 API 调用。首次提案改变 FP32 输出为 FP16，被可见和隐藏正确性检查拒绝。第二次提案重复首次改动，拒绝原因为 `revision repeated the previous proposal`。修订额外用了 1221 tokens、3.126 s 和 0 个配对，两轮合计 2282 tokens、10.030 s 和 0 个配对，36 个配对预算全数保留。 [修订证据](revision.zip) · [API 记录](revision-api.json)
- 早期四例作为开发回归。归档 GELU 的缩进兼容后仍会报告 `math.sqrt` 超出允许调用。RoPE 可保留 `rotate_half(q)`，原归档补丁仍在数值检查失败。中心化能量归档补丁同样数值失败，两例均为 0 配对。ReLU6 的隐藏场景仍判收益未确认。 [历史证据](../source-generalization/README.md)
- 混合回归用官方 RMSNorm 规则与历史 ReLU6 模型证据复算。2 个用例中 1 个有规则覆盖，1 个实际发起模型提案。有效补丁为 1/1，稳定加速分别以 2 个整批用例和 1 个模型受评用例为分母。 [混合批次测试](../../tests/test_source_generalization.py)

## PowerShell 复跑

```powershell
$suite = 'examples/source-proposal-quality/suite.json'
foreach ($strategy in 'legacy','contextual') {
    uv run --locked --extra cuda --env-file .env kernalagent optimize proposal-batch $suite --proposal-strategy $strategy --output-dir "results/pq-$strategy"
}
```

离线汇总会解包每一项源码证据并调用现有校验器。两份目录可以复制到仓库外核验。

```powershell
uv run --locked kernalagent optimize proposal-summary portfolio/source-proposal-quality/legacy
uv run --locked kernalagent optimize proposal-summary portfolio/source-proposal-quality/contextual
```

捕获数据随仓库提供。重新采集需要已固定的本地 SmolLM2 权重。

```powershell
uv run --locked --extra cuda --extra llm python examples/source-proposal-quality/capture_logits.py results/model-assets/smol results/logit-softcap-recapture.json
```
