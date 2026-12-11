# 初版复核与 SmolLM2 模型对照

**当前保留 SmolLM2 的原实现。** Prefill 和 Decode 同时替换时，模型 logits 超出冻结容差。缩小到缓存 Decode 后，四组真实输入均通过正确性检查，但局部 Decode 只有 2/3 次超过噪声门槛，整模型单步 Decode 为 0/3。[可复算证据包](evidence.zip) · [逐次统计](summary.json)

## 初版复核

| 演示 | 从提案到判定 | 核验入口 |
|---|---|---|
| 残差更新 | 模型把分开的乘法和加法改成 `torch.addcmul`。留出输入最大绝对误差为 `1.91e-6`。首轮加三个独立进程复测均越过各自噪声门槛，可见和留出输入的单次函数调用分别为 **1.527–1.542×**、**1.626–1.642×**。 | [源码与复测](../source-model-proposal/README.md) · [补丁](../source-model-proposal/candidate.patch) |
| Normalized Blend | 修订删去 `abs(signal) + 1.0` 后的 `clamp`。可见和本地选择输入误差均为零，三次追踪调用的 kernel 数从 15 降到 12。两场景正式配对差为 6.824 和 10.096 µs，低于对应的 442.096 和 193.136 µs 门槛。保留原实现。 | [提案、校验与配对](../source-proposal-revision/README.md) · [独立采样协议对照](../source-timing-study/README.md) |

Windows 验收使用独立临时目录中的 Git 快照和本轮修改的工作台源码，新建 uv 虚拟环境，Python 3.12.16，Streamlit 1.68.0。uv 从本地缓存离线安装锁定依赖。清除模型 API 配置并禁用 CUDA 后，CLI 核验了上述五份源码归档，并复算残差更新的四次结果。用 Streamlit AppTest 操作实际页面，两个预设均显示归档核验和预期结论。重新生成模型提案需要 API，重新采样需要 CUDA，重新加载真实模型需要已锁定权重。[干净环境记录](release-review.json)

```powershell
uv sync --offline --locked --python 3.12 --extra cuda --extra llm --extra graph --extra ui
$review = Join-Path $env:TEMP ('kr-' + [guid]::NewGuid().ToString('N').Substring(0,8))
$residual = @('evidence', '85', '86', '87') | ForEach-Object {
    $dir = Join-Path $review $_
    Expand-Archive "portfolio/source-model-proposal/$_.zip" $dir
    uv run --offline --locked kernalagent optimize verify $dir | Out-Host
    $dir
}
uv run --offline --locked kernalagent optimize summarize @residual
$blend = Join-Path $review blend
Expand-Archive portfolio/source-proposal-revision/normalized_blend/evidence.zip $blend
uv run --offline --locked kernalagent optimize verify $blend
uv run --offline --locked --extra ui kernalagent workbench
```

在 **优化源码** 选择案例后，点击 **查看已核验的归档结果**。工作台启动后也可以直接打开结果页。 [残差更新](http://127.0.0.1:8501/?page=results&source_case=residual_update) · [Normalized Blend](http://127.0.0.1:8501/?page=results&source_case=normalized_blend)

### 主张的测量范围

- 源码工作台的 Softmax、拆分 Attention、残差更新及官方算子数据来自候选入口的一次调用或块均摊。模型阶段和总任务墙钟没有使用这些加速比。
- 历史 SDPA 的 Decode `1.4267×` 是一层算子调用的点估计，仍为证据不足。历史 `12.22 s` 是一次 KernalAgent 任务的墙钟。[SDPA 原始报告](../attention/report.md)
- 本轮模型级数据来自独立的 Prefill forward 和缓存 Decode forward。两 token 的 `generate()` 只用于核对 greedy 序列，模型生成吞吐与多用户推理未测。

## 放回真实模型

### 占比与冻结计划

设备为 Windows RTX 4060 Laptop 8 GB，驱动 617.71，PyTorch 2.11.0+cu128，Transformers 4.57.6。使用 `HuggingFaceTB/SmolLM2-135M-Instruct` revision `c134cb42e51e0d1f29041149173377c623c99b25`，FP16，batch 1，第 6 层（从 0 计）。RMSNorm 的主负载用归档天气站 prompt，264 个输入位置含 8 个 padding，Decode 消费固定 token 284。两臂使用同一版本、权重、SDPA、mask、position IDs 和缓存逻辑。计划保存了全部 token、张量布局、官方代码和候选哈希。[占比原始记录](survey.json) · [正式计划](plan.json)

| 官方目标与后端 | Prefill 目标 CUDA 活动占比 | Decode 目标 CUDA 活动占比 | Prefill / Decode 条件式延迟减少估计 |
|---|---:|---:|---:|
| LlamaRMSNorm，第 6 层 input norm，SDPA，264 位置 | 0.290% | 0.339% | 0.0543% / 0.0493% |
| Llama Eager Attention，第 6 层，eager，128 位置 | 0.456% | 0.421% | 0.0326% / 0.0485% |

占比使用同一条 profiler trace 中目标调用与整阶段各自累计的 CUDA 活动。两行各用自己的归档负载。估算另以归档局部基线 CUDA Events 中位数除以相同负载的整阶段 Events 中位数得到 `p`，再用归档局部加速比 `S` 计算 `p × (1 − 1/S)`。这是其他工作耗时不变且不计运行时判断成本的理想估算。RMSNorm 的 Decode 约节省 **0.047 ms**。选择 RMSNorm 便于保留 SDPA，又有独立局部复测和明确的单模块替换边界。

候选把方差、倒平方根及归一化链交给成熟的 `torch.nn.functional.rms_norm` FP32 原语，保留 cast 和乘权重。该原语就是归档候选使用的实现。单独追踪三次实际 Decode 输入，CUDA kernel 数 **24 → 12**，累计 kernel 时间 **46.304 → 24.383 µs**，按 ATen 事件观测到的独立输出存储计数 **24 → 15**。按张量形状估计，被省去的独立 FP32 平方临时量每次有 2,304 字节。DRAM 实际流量未测。诊断中 Prefill 和 Decode 的四次局部追踪合计约 208 ms 墙钟。[Profiler 明细及源码行](diagnosis.json) · [归档源码与候选](../source-rmsnorm/README.md)

### 正确性与覆盖范围

首份计划对两阶段启用补丁。主输入的 Prefill/Decode logits 最大绝对误差为 0.0664/0.0352，河流水位留出输入为 0.0332/0.0977，均未通过冻结的 `rtol=0.001`、`atol=0.02`。两组 greedy token 序列不变。验证器在任何正式性能配对前拦下该方案。[首份计划](rejected-both-plan.json) · [失败记录](rejected-both-diagnosis.json)

第二份计划保持相同容差，只允许目标模块的 FP16 `[1,1,576]`、stride `[576,576,1]` 路径命中。主负载、河流水位留出输入、128 位置的域外负载，以及封存统计后的图书馆 prompt 上，两阶段固定 token logits 的 dtype、shape `[1,1,49152]` 一致，最大绝对误差均为 **0**，两步 greedy token 全部一致。每组单独诊断观察到 Prefill 命中 0 次并回退 1 次，随后 Decode 命中 1 次。这一实验布局判断适用于多 token Prefill 加单 token Decode 的负载。同时具有该布局的单 token Prefill 未测。三类错误候选的回归覆盖错误归约轴、过早 FP16 计算和输入别名，分别断言数值或元数据拒绝，且即使提交有利的性能结果也不得推荐。[诊断](diagnosis.json) · [封存后留出检查](postcheck.json)

### 独立复测

三个独立进程，每个 36 个配对，共 **108**。每个入口每次进程使用原实现 A/A、候选 A/A 各 3 轮及交替 A/B 3 轮。局部计时沿用归档的 20 次预热、40 样本、每样本 16 次，模型计时使用 3 次预热、9 样本、每样本 1 次。无追踪 CUDA Events 覆盖整个阶段 forward 和运行时判断。Prefill 从空 cache 开始并返回末位置 logits。Decode 每个样本用同臂预先构建新 cache，构建完成且同步后才记录起始 Event。各 worker 模型初始化为 15.81–16.46 s，独立于计时。下表全部以 **ms** 为单位，配对差取交替 A/B 每对差值的中位数，正值为候选快。

| 独立进程 | 范围 | 基线 → 候选 | 配对差 | A/A 门槛 | 结果 |
|---:|---|---:|---:|---:|---|
| 1 | 局部 Prefill | 0.3770 → 0.2110 | +0.1678 | 0.0382 | 更快 |
| 2 | 局部 Prefill | 0.3748 → 0.1974 | +0.1773 | 0.0727 | 更快 |
| 3 | 局部 Prefill | 0.3041 → 0.1937 | +0.1243 | 0.0479 | 更快 |
| 1 | 局部 Decode | 0.4181 → 0.2362 | +0.1819 | 0.0748 | 更快 |
| 2 | 局部 Decode | 0.3091 → 0.1890 | +0.1201 | 0.1303 | 未确认 |
| 3 | 局部 Decode | 0.3462 → 0.1757 | +0.1676 | 0.0379 | 更快 |
| 1 | 模型 Prefill（回退） | 107.261 → 108.914 | −3.749 | 19.593 | 未确认 |
| 2 | 模型 Prefill（回退） | 107.993 → 106.529 | +4.973 | 28.571 | 未确认 |
| 3 | 模型 Prefill（回退） | 93.683 → 91.685 | +3.355 | 38.210 | 未确认 |
| 1 | 模型 Decode | 100.233 → 94.576 | +5.000 | 14.942 | 未确认 |
| 2 | 模型 Decode | 91.516 → 95.740 | −1.179 | 31.340 | 未确认 |
| 3 | 模型 Decode | 108.389 → 105.367 | +3.022 | 138.122 | 未确认 |

局部 Prefill 是独立算子的结果，模型将该路径回退。局部 Decode 的方向三次一致，只有两次超过门槛。实际模型 Decode 的最小噪声阈值为 14.94 ms，约为理想减时 0.047 ms 的 320 倍。当前证据支持保留模型原实现，后续优先定位阶段占比更高的子模块。[全部差值与汇总](summary.json) · [逐样本证据](evidence.zip)

## Windows 复跑与核验

在仓库根目录运行以下命令。真实复跑需要 [README 中的固定 SmolLM2 六个文件](../../README.md#smollm2-prefill--decode-后端实验)。选择新的结果目录用于独立实验。使用原目录再次 `run` 可继续该计划并复用已完成进程的结果。

```powershell
$model = 'results/model-assets/smol'
$study = 'results/model-transfer'
uv run --locked --extra cuda --extra llm python -m kernalagent.model_transfer survey $model --output results/model-transfer-survey.json
uv run --locked --extra cuda --extra llm python -m kernalagent.model_transfer plan results/model-transfer-survey.json $study --decode-only
uv run --locked --extra cuda --extra llm python -m kernalagent.model_transfer run $model $study
uv run --offline --locked python -m kernalagent.model_transfer verify $study
```

复算发布的结果只需基本 uv 环境。解压后的目录可放在仓库外。核验读取 SHA-256、封存原始算子包、配对原始样本及计划，并重新计算逐次判定和跨进程结论。

```powershell
$study = Join-Path $env:TEMP ('kr-model-' + [guid]::NewGuid().ToString('N').Substring(0,8))
Expand-Archive portfolio/model-transfer/evidence.zip $study
uv run --offline --locked python -m kernalagent.model_transfer verify $study
```

全量 78 项测试、75 份历史源码归档和 `live`、`frozen`、`attention` 三份任务证据通过。删除了历史修订入口单独解包、建临时目录和启动核验的代码，改用工作台与真实模型对照共用的源码归档入口。有状态 Decode 样本通过现有 CUDA 计时器准备，沿用同一套配对与统计。
