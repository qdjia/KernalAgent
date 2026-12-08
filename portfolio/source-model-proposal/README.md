# 陌生算子的真实模型提案

Windows 原生、PyTorch `2.11.0+cu128`、RTX 4060 Laptop。两个公开样例 `residual_update` 和 `gated_activation` 均无现成源码改写规则。规则仍是默认的候选来源。显式选择模型提案时，单个入口至多接受一次初始提案和一次失败后的修订。[残差更新源码](../../examples/source/residual_update.py) · [门控激活源码](../../examples/source/gated_activation.py)

模型收到带行号的源码、入口、目标、**可见**场景的布局、实际 Profiler 热点和尝试反馈。可用 PyTorch 原语提供通用语义说明。模型提交行范围、替换代码、性能假设和热点 ID。替换只接受入口体内的完整语句和允许的直线张量计算。独立 worker 在相同输入上先比较原实现、候选以及输入变更约束，再运行现有的 A/A、交替 A/B 和噪声门槛。修改或拒绝都会记入封存的 `choice.json`，原始模型回复仍记录于本地 SQLite 调用日志。

## 复跑

在仓库根目录运行 PowerShell。真实模型使用项目 `.env` 中已配置的 planner。

```powershell
uv run --locked --extra cuda --env-file .env kernalagent optimize start examples/source/residual_update.py --entry residual_update --inputs examples/source/residual_update.json --model-proposal --holdout held_out --max-candidates 2 --pair-budget 36
```

`optimize status <run_id>` 查看后台进度。工作台选 **优化源码 → 残差更新 · 模型提案样例**，勾选 **让模型为无规则的入口提出补丁**，输入 `held_out`，可查看来源、引用、diff、结果、拒绝原因和 GPU 预算。[工作台截图](workbench.png)

对封存提案复测时，程序复用原提案、热点事实、源码和输入指纹。该入口使用新 worker 和新运行 ID，模型调用数为 0。

```powershell
$saved = Join-Path $env:TEMP ('ka-prop-' + [guid]::NewGuid().ToString('N'))
Expand-Archive portfolio/source-model-proposal/evidence.zip $saved
uv run --locked kernalagent optimize verify $saved
uv run --locked --extra cuda kernalagent optimize start examples/source/residual_update.py --entry residual_update --inputs examples/source/residual_update.json --proposal-from $saved --max-candidates 1 --pair-budget 18 --mode rules
```

`verify` 校验提案、来源源码、候选和 diff 的对应关系，并从原始配对复算统计。在临时目录修改 trial diff 并重算清单后，核验仍会报告 `diff differs from sealed proposal`。要复算下面四次汇总，分别解压 [首轮](evidence.zip)、[85](85.zip)、[86](86.zip)、[87](87.zip)，将四个解压目录一起交给 `uv run --locked kernalagent optimize summarize`。 [机器可读汇总](summary.json)

## 残差更新实测

Qwen3.5-122B-A10B 引用 `visible/op-1` 与 `visible/op-2`，给出 `return torch.addcmul(base, delta, gain)`，合并第 5–6 行的乘法与加法。该轮调用一次，约 2.97 s，731 tokens。额外 Profiler 诊断中，每 4 次调用的 CUDA kernel 数从 8 降为 4，正式测量使用无追踪 CUDA Events。 [模型候选 diff](candidate.patch) · [PyTorch 原语](https://docs.pytorch.org/docs/2.11/generated/torch.addcmul.html) · [Profiler 指标](timing/profile.json)

场景 `visible` 的三个参数是 `[4096, 2048]` FP32 CUDA 张量，`held_out` 是 `[1536, 3584]` FP32 CUDA 张量，两组使用不同的确定性种子。隐藏场景的维度、热点、数值误差及独立性能结果均未发送给模型。两组最大绝对误差分别为 `9.53674e-7` 和 `1.90735e-6`。结果适用于这两组张量和当前 eager 执行条件。

两个场景均以 20 次预热、35 个样本、每个样本 4 次调用进行 3 轮原实现 A/A、3 轮候选 A/A 和 3 轮交替 A/B。每个运行共 18 个配对。

| 运行 | 来源 | 可见原实现 → 候选 | 可见加速比 | 隐藏原实现 → 候选 | 隐藏加速比 |
|---|---|---:|---:|---:|---:|
| 84 | 真实 API 初提案 | 906.616 → 588.728 µs | 1.542× | 604.616 → 367.384 µs | 1.642× |
| 85 | 封存提案复测 | 904.264 → 593.088 µs | 1.527× | 600.272 → 368.152 µs | 1.642× |
| 86 | 封存提案复测 | 906.712 → 591.992 µs | 1.531× | 593.784 → 363.728 µs | 1.626× |
| 87 | 封存提案复测 | 905.528 → 588.352 µs | 1.539× | 598.768 → 368.232 µs | 1.634× |

两个场景各 4/4 越过当次噪声阈值。独立复测实际执行相同候选字节，三个运行均无 API 调用。其他形状、dtype 与端到端模型收益待验证。

## 拒绝与恢复

- 门控激活的两次真实提案分别内联赋值和调换乘法顺序。可见与隐藏输入数值误差均为 0，加速比分别在 0.998–1.021×、0.998–1.002×，两次均未越过噪声门槛，保留原实现。 [两次尝试的原始配对](gated-rejected.zip)
- 残差更新的一次早期尝试把赋值改成内联表达式，实测收益未确认。修订产生相同代码，被拒绝并记录 0 个额外 GPU 配对。另有真实 API 返回未形成有效补丁的记录。 [重复修订记录](inline-rejected.zip) · [无有效补丁记录](invalid.zip)
- 真实恢复用例在第一个配对落盘、进度入账前退出。恢复后的累计 API 调用仍为 1 次，同一提案和配对哈希保持一致。复用 1 个配对，最终 18 个唯一配对，36 个预算还剩 18 个。恢复用例单列。 [恢复记录](recovery.json) · [恢复证据](recovery.zip)

首次验收后，去除了候选发现的重复配置包装、AST 校验中的重复扫描以及报告中的重复提案行。拒绝记录的生成与离线核验使用同一结构。Windows 全量 59 项测试和 21 份历史证据核验通过。官方 GQA 在测试中拒绝带有副作用首语句的 `repeat_kv`，官方版本实际重新跑完 18 个配对。
