# KernalAgent 作品集证据

## 初版复核与真实模型对照

- [两条可离线演示的源码优化路径](model-transfer/README.md#初版复核)涵盖残差更新的局部稳定加速和 Normalized Blend 的保留原实现结论。
- [SmolLM2 模型对照](model-transfer/README.md#放回真实模型)记录第 6 层 LlamaRMSNorm 的局部与整阶段复测，结论为保留原实现。[可复算证据包](model-transfer/evidence.zip)

## 真实 LLM Attention

- [SmolLM2 Prefill / Decode 实测报告与原始样本](attention/report.md)
- [模型决策与事实](attention/decisions.json) · [最小复跑计划](attention/rerun.json) · [SHA-256 清单](attention/SHA256SUMS)
- [冻结规则和自适应对照](attention-studies/frozen-models.json) · [真实 CUDA 中断恢复核对](attention-studies/recovery.json)

Attention 包只保存一次真实生成的两组 SDPA 输入、捕获输出和实验产物。`uv run --locked kernalagent evidence verify portfolio/attention` 可离线核验。报告的 CUDA Events 延迟覆盖单层 SDPA 调用。 [固定权重下载、采集与运行命令](../README.md#smollm2-prefill--decode-后端实验)

## Softmax

三个来源分别记录，便于核对每个数字的含义。

| 来源 | 内容 | 入口 |
|---|---|---|
| 脚本化测试 | 九个版本化用例、四种策略、原始基准调用计数和进程恢复结果 | [逐用例 JSON](evaluation/scripted.json) · [标签依据](../examples/decision-cases.json) |
| 真实模型读冻结证据 | Qwen2.5-Coder 1.5B 和 Qwen3.5 4B 对相同的 12 个初始配对决策，分别给出一轮和零轮剩余预算 | [逐用例原始模型回复](evaluation/frozen-models.json) · [冻结 CUDA 报告和样本](frozen/report.md) |
| 真实模型触发 CUDA 执行 | RTX 4060 Laptop 上完成的自适应任务。主控选择 ResNet-18 第 3 轮，审查接受，预算耗尽后直接结束 | [报告和样本](live/report.md) · [事实表与审计](live/decisions.json) · [最小复跑计划](live/rerun.json) |

`live` 和 `frozen` 各自独立，均包含相对路径、配对规格、原始样本、`SHA256SUMS` 和原始产物指纹 `origin.json`。导出时重新封存了配置路径与配对身份，测量样本和计时条件保留。决策审计中的事实 ID 指向同一包内的完成记录。冻结回放的证据路径相对于 `frozen`。真实模型、SQLite 和 CUDA 测量可通过仓库的任务命令复跑。

### 离线核验

在仓库根目录执行。也可把 `portfolio/live` 复制到其他目录，然后把该路径传给命令。验证输出必须写在证据包外。

```powershell
uv run --locked kernalagent evidence verify portfolio/live --output results/recomputed.json
uv run --locked kernalagent evidence verify portfolio/frozen
```

重新导出自己的一次已完成任务时，选择一个新的短目录。

```powershell
uv run --locked kernalagent evidence pack "results/v/$id" --output-dir results/b
```

### 真实模型读取冻结证据

Ollama 和模型准备见[仓库 README](../README.md)。冻结回放使用验证过的初始配对，只生成补测建议。

```powershell
uv run --locked --extra graph kernalagent evaluate --frozen portfolio/frozen --output-dir results/f --base-url 'http://127.0.0.1:11439/v1' --planner-model 'kernalagent-reviewer:1.5b' --reviewer-model 'qwen3.5:4b' --model-timeout 100 --max-model-tokens 384 --max-planner-calls 1 --max-reviewer-calls 2 --reasoning-effort none --json-schema
```

四种模式均无误报加速。脚本化评估中，固定和自适应双 Agent 均命中 9/9，各补测 6 对，调用数分别为 21 和 20。冻结证据回放中，固定双 Agent 误选合成场景一次，自适应模式命中 2/2，少执行一次审查。样本规模适合验证工作流和记录本次成本差异。
