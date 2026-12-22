# 实测证据与复算

在仓库根目录按[快速开始](../README.md#快速开始)安装依赖。已有证据的核验不需要模型 API、权重或 CUDA。命令使用 PowerShell，`--offline --no-sync` 沿用当前 uv 环境。

## 查看案例

Attention 和 Softmax 任务的配对原件及报告分别收在各自的 `records.zip`。核验和工作台会自动展开，沿用原始 SHA-256 清单。其余源码任务可直接用 `kernalagent optimize verify` 读取 ZIP。

| 案例 | 核验对象 |
|---|---|
| [逐元素链的编译推荐](compiled-chain/evidence.zip) | 原源码交给 Inductor，核对 18 对原始测量、独立正确性验证及同缓存条件下的部署成本估算。 |
| [Softmax](source-softmax.zip) · [多候选](source-search/evidence.zip) | 从手写归一化到 `torch.softmax` 的源码、热点、补丁和完整入口计时。多候选包支持 `optimize evaluate` 回放排序。 |
| [残差更新](source-model-proposal/evidence.zip) · [四次汇总](source-model-proposal/summary.json) | 模型将乘法与加法合为 `torch.addcmul`。合成 FP32 可见输入 4096×2048，留出输入 1536×3584。工作台选择 **残差更新 · 模型提案样例**。 |
| [Normalized Blend](source-proposal-revision/normalized_blend/evidence.zip) | 修订去掉冗余 `clamp`，两组输入误差为零。可见和本地选择场景分别节省 6.824、10.096 µs，低于 442.096、193.136 µs 门槛，保留原实现。 |
| [RMSNorm](source-rmsnorm/evidence.zip) · [六次独立复测](source-rmsnorm/calibration/summary.json) | 原权重乘法与类型转换保留，FP32 归一化改用 `rms_norm`。该组独立复测中 Prefill 和 Decode 各 6/6 确认局部加速。 |
| [Eager Attention](source-eager-attention/evidence.zip) · [四次汇总](source-eager-attention/summary.json) | 在 `repeat_kv` 前捕获 Q/K/V，保留 mask 和 scale。候选分组计算，核对输出和注意力权重。Decode 4/4、Prefill 3/4 超过门槛，后者跨运行收益未确认。 |
| [模型阶段对照](model-transfer/README.md) | RMSNorm 补丁移回 SmolLM2 后，分别核对 logits、greedy token 和阶段延迟。 |
| [Attention 任务](attention/records.zip) · [恢复记录](attention-studies/recovery.json) · [Softmax 任务](live/records.zip) | 计划、决策、审查、预算与实测配对。Attention 的第 13 对在登记前已落盘，恢复复用该对。 |

## 离线核验

```powershell
uv run --offline --no-sync kernalagent evidence verify portfolio/attention
uv run --offline --no-sync kernalagent evidence verify portfolio/live
$root = Join-Path $env:TEMP ('ka-' + [guid]::NewGuid().ToString('N'))
$batch = 'source-model-proposal'
$runs = @('evidence','85','86','87') | ForEach-Object {
    $dir = Join-Path $root $_
    Expand-Archive "portfolio/$batch/$_.zip" $dir
    uv run --offline --no-sync kernalagent optimize verify $dir | Out-Host
    $dir
}
uv run --offline --no-sync kernalagent optimize summarize @runs
```

复算其他批次时换用新目录。`source-eager-attention` 对应 `evidence,72,73,74`，`source-rmsnorm/calibration` 对应 `61,62,63,64,65,66`。单个源码 ZIP 解压后直接用 `optimize verify`。工作台的 **准备源码证据包** 使用同一格式。

## 重新测量

以下命令需安装 CUDA 依赖。首条沿用上面的残差更新解包目录，不再调用模型。重新提案时将 `--proposal-from $runs[0] --mode rules` 换成 `--model-proposal --holdout held_out`，加载 API 环境变量。

```powershell
uv run --no-sync kernalagent optimize start examples/source/residual_update.py --entry residual_update --inputs examples/source/residual_update.json --proposal-from $runs[0] --mode rules --max-candidates 1 --pair-budget 18
$replay = Join-Path $env:TEMP ('ka-rms-' + [guid]::NewGuid().ToString('N'))
Expand-Archive portfolio/source-rmsnorm/evidence.zip $replay
uv run --no-sync kernalagent optimize start "$replay/original.py" --entry llama_rms_norm --inputs "$replay/input-spec.json" --mode rules --max-candidates 1 --pair-budget 18
```

Eager Attention 使用 `source-eager-attention/evidence.zip` 和入口 `llama_eager_attention`。两组输入来自 SmolLM2 第 6 层的 [greedy 生成](../src/kernalagent/capture/attention_capture.py)。回放恢复 FP16 张量和 stride，计时覆盖局部入口含布局转换。基线从 Transformers 4.57.6 的 [LlamaRMSNorm](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/llama/modeling_llama.py#L62) 与 [eager_attention_forward](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/llama/modeling_llama.py#L171) 提取，将模块属性改为显式参数。[上游许可](source-rmsnorm/LICENSE-TRANSFORMERS)

重新采集时先[准备权重](../README.md#从固定权重采集并运行)，再运行 `uv run --no-sync kernalagent optimize capture-rmsnorm results/model-assets/smol --output-dir results/rms-capture`，或改用 `capture-eager-attention` 和新的输出目录。

## 研究复现

`optimize proposal-batch` 使用[提案评测集](../examples/source-generalization/suite.json)或[质量对照集](../examples/source-proposal-quality/suite.json)。`revision-study` 使用[可见执行反馈配置](../examples/source-execution-feedback/study.json)，`timing-study` 使用[封存候选与块大小配置](../examples/source-timing-study.json)。命令都需要 `--output-dir`，建议写入 `results/`。

使用[固定提交中的历史研究包](https://github.com/qdjia/KernalAgent/tree/3b6c38de02f3930aec8c1fb576408ead82bda2b0/portfolio)时保留完整目录。将 `source-generalization`、`source-execution-feedback` 或 `source-timing-study` 分别交给 `optimize proposal-summary`、`optimize revision-summary` 或 `optimize timing-summary` 即可离线复算。

在有完整 Git 历史的本地副本中可用以下命令提取研究数据。禁用这次导出的自动换行转换可以保留历史清单引用的原始字节。

```powershell
$history = Join-Path $env:TEMP ('ka-old-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory $history | Out-Null
git -c core.autocrlf=false archive --format=tar -o "$history/data.tar" 3b6c38de02f3930aec8c1fb576408ead82bda2b0 portfolio/source-timing-study
tar -xf "$history/data.tar" -C $history
uv run --offline --no-sync kernalagent optimize timing-summary "$history/portfolio/source-timing-study"
```
