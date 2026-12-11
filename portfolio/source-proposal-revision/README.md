# 第二次提案能修复什么

在 Windows RTX 4060 Laptop 8 GB、PyTorch `2.11.0+cu128`、CUDA 12.8、驱动 617.71 上实测。两个新入口分别使用同一个 `Qwen3.5-122B-A10B`，各一次初提案和一次修订，预算各为 36 个配对。源码、输入、目标与预算在调用前固定。每个通过正确性的候选在两组选择输入上做各 3 轮原实现 A/A、候选 A/A、交替 A/B，共 18 个配对。每个基准使用 20 次预热、35 个样本、每样本 4 次入口调用，容差为 `rtol=0.001`、`atol=0.0001`。 [冻结计划](plan.json) · [输入与源码](../../examples/source-proposal-revision)

| 入口 | 模型可见的选择输入 | 仅供本地验收及选择 | 封存后正确性输入 |
|---|---|---|---|
| Normalized Blend | FP32 `[1024,2048]` 的信号与残差 | FP16 `[511,1237]` | FP16 `[63,1031]` |
| Rational Squash | FP32 `[192,1024]` | FP16 `[511,257]` | 固定了 FP32 `[73,517]`，两轮均被拒绝，未执行 |

本地选择输入的正确性及性能参与是否修订与是否推荐。提示只带可见场景的布局、热点、错误和配对数据。第三组输入在候选代码和选择结果封存后用于检查正确性，消耗 0 个配对。

## 同一次任务的首轮与最终结果

| 入口与阶段 | 有效补丁 | 可见 / 本地选择正确性 | 性能判定 | API 调用 / tokens / 耗时 | GPU 配对 / 配对墙钟 |
|---|---|---|---|---|---|
| Normalized Blend 首轮 | 有，把 `/` 改为 `torch.div(..., rounding_mode=None)` | 通过 / 通过，误差均为 0 | 两场景收益未确认 | 1 / 1342 / 10.214 s | 18 / 1.001 s |
| Normalized Blend 修订 | 有，删掉 `abs(signal) + 1.0` 后的 `clamp(min=1.0)` | 通过 / 通过，误差均为 0 | 两场景收益未确认 | 1 / 1802 / 4.753 s | 18 / 1.194 s |
| Rational Squash 首轮 | 无，`x >= 0` 超出允许表达式 | 未执行 / 未执行 | 未计时 | 1 / 949 / 4.086 s | 0 / 0 ms |
| Rational Squash 修订 | 无，再次提交相同的比较表达式 | 未执行 / 未执行 | 未计时 | 1 / 1096 / 4.168 s | 0 / 0 ms |

Normalized Blend 的第二次调用收到了首轮可见配对差中位数 `-0.256 µs`、A/A 门槛 `7.984 µs` 和整段计时范围。新补丁去掉了实际源码中的限幅步骤。第二轮的可见配对差中位数为 `6.824 µs`、A/A 门槛 `442.096 µs`，本地选择场景分别为 `10.096 µs` 和 `193.136 µs`。两个加速比点估计为 `1.0315×` 和 `1.1499×`。差值未越过各自门槛，保留原实现。冻存的第二轮补丁在第三组输入上最大绝对误差为 `0`。 [Normalized Blend 证据](normalized_blend/evidence.zip) · [原始 API 回复](normalized_blend/api.json) · [封存后正确性](normalized_blend/unseen.json)

Rational Squash 的第二次调用收到了第 5 行的拒绝原因。第二次仍提交同一个比较表达式，未生成可执行候选。两项任务都在用完两次提案额度后以 `all_candidates_attempted` 结束。Normalized Blend 的配对预算剩余 0，Rational Squash 剩余 36。两项均无推荐补丁，未触发三次独立复测。两次额外调用合计 **2898 tokens、8.922 s、18 个 CUDA 配对**。 [Rational Squash 证据](rational_squash/evidence.zip) · [原始 API 回复](rational_squash/api.json)

## 开发回归

- 重复定义的辅助函数按入口实际绑定的最后一个顶层定义校验。最后定义无法通过检查时，候选不能引用同名早期定义作为依据。历史 RoPE 的 `rotate_half(q)` 回归仍通过。
- 两份 Logit Softcap 归档回复分别复验了 `out=None` 和不支持的 `out_dtype`。前者进入真实 CUDA 正确性检查，因改变 FP32 输出而被拒绝，消耗 0 个配对。后者在提案边界被拒绝，反馈给出允许的 `/` 与 `torch.div` 写法。
- 固定回复复验了中心化能量的数值误差、ReLU6 的可见配对差与阈值，以及 Logit Softcap 的拒绝范围。测试断言本地选择场景从提示中排除，重复代码在计时前被拒绝。保留了输入污染和候选运行错误的两轮 CUDA 回归。 [开发回归与记录](../../tests/test_source_proposals.py) · [历史证据](../source-proposal-quality/README.md)

## Windows 复跑

在仓库根目录启动任务，用输出中的 `run_id` 查询状态。将入口改为 `rational_squash` 可用同样参数复跑另一项，新任务使用另一个 `run_id`。

```powershell
$entry = 'normalized_blend'
$root = 'examples/source-proposal-revision'
uv run --locked --extra cuda --env-file .env kernalagent optimize start "$root/$entry.py" --entry $entry --inputs "$root/$entry.json" --goal 'Reduce whole-entry eager CUDA time. Preserve full output dtype, layout and values.' --mode planner --model-proposal --holdout held_out --max-candidates 2 --pair-budget 36
```

核验和复跑封存后的正确性检查：

```powershell
$bundle = Join-Path $env:TEMP ('ka-revision-' + [guid]::NewGuid().ToString('N'))
Expand-Archive portfolio/source-proposal-revision/normalized_blend/evidence.zip $bundle
uv run --locked kernalagent optimize verify $bundle
uv run --locked --extra cuda python examples/source-proposal-revision/validate_sealed.py $bundle proposal-2 examples/source-proposal-revision/normalized_blend-unseen.json
```
