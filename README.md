# KernalAgent

KernalAgent 在 Windows 上运行 GPU 推理算子的可复现实验。它支持 Softmax、Attention、Matmul 和 LayerNorm 的 CUDA 基准测试、离线比较、Nsight Systems 时间线和自然语言实验请求。

作品集中的加速比各自绑定到记录的测量区间。源码优化表是一次候选入口调用，SDPA 后端表是 SmolLM2 第 6 层的一次 Attention 调用，Agent 计时是任务运行开销。模型级 Prefill 和缓存 Decode 的独立对照与局部结果分别发布。[初版验收及 SmolLM2 模型对照](portfolio/model-transfer/README.md)

## 从源码定位并验证优化

修订对照复用了同一份首轮代码和配对记录，只在一组增加可见输入的执行事实。四次真实修订产生三个可执行补丁，其中一个改变执行并在两场景回退，两组均无推荐补丁。[逐轮提案、Profiler 与 CUDA 证据](portfolio/source-execution-feedback/README.md)

CUDA 计时校准对照了原来的每块 4 次调用和预实验选出的每块 16 次调用。RTX 4060 的 18 次独立运行复现了残差更新的稳定加速。Normalized Blend 的可见场景噪声门槛下降，本地选择场景门槛上升，两套协议均未确认该补丁收益。[诊断时间线、逐轮数据与复跑](portfolio/source-timing-study/README.md)

规则覆盖不到的可信 PyTorch 入口可显式启用 `optimize start --model-proposal --holdout <场景>`。模型只看源码、可见场景的布局与热点，程序独立核验提案、隐藏输入和 CUDA 配对。[真实模型提案与独立复测](portfolio/source-model-proposal/README.md)

四个新算子的单次提案评测覆盖激活、归约和位置编码。RTX 4060 实测有效补丁 2/4，隐藏输入通过 1/2，稳定加速 0/4。批量运行与离线复算共用既有源码任务和证据核验入口。[评测集、逐算子结果与复跑命令](portfolio/source-generalization/README.md)

后续三例同预算对照中，上下文版的首轮有效补丁仍为 2/3，隐藏输入通过率从 1/2 提高到 2/2，两版的稳定加速均为 0/3。通过 `--proposal-strategy legacy` 可复跑原策略。[两组原始证据、成本与复跑命令](portfolio/source-proposal-quality/README.md)

两次提案的任务会把首轮可见场景的拒绝原因、数值差异或配对差与 A/A 门槛交给修订模型。新实测中，Normalized Blend 的第二次提案去掉了冗余 `clamp`，两组选择场景和另行保留的第三组输入均通过正确性检查，性能收益仍未确认。[修订证据与复跑命令](portfolio/source-proposal-revision/README.md)

同一个入口有多处可改写时，KernalAgent 在候选与配对预算内逐个验证，每次从同一份原始源码生成一处改写。两处 Softmax 的实测演示、候选对照、模型成本、可应用补丁与恢复记录见作品集。[多候选实测与复跑](portfolio/source-search/README.md)

来源也可以是一次真实推理。**优化源码 → SmolLM2 RMSNorm 实测输入** 会恢复同一层的 Prefill 和单 token Decode 张量，并在计时前核对官方参考输出。作品集包含无需模型权重即可回放的数据、源码和实测结果。[官方 Llama RMSNorm 采集、回放与核验](portfolio/source-rmsnorm/README.md)

同一份 RMSNorm 捕获已按原计时方法做六次独立复测。工作台显示逐次判定和跨运行结论。`optimize summarize` 从解包后的原始配对重新核算，`optimize profile-timing` 单独保存 CPU 提交、CUDA kernel 活动和同步墙钟样本。[计时边界、复跑命令与六次原始记录](portfolio/source-rmsnorm/calibration/README.md)

第二个官方算例是 Transformers 的 **SmolLM2 Eager Attention**。工作台可回放扩头前的 Q/K/V 和显式 mask，并逐项核验 attention output 与 attention weights。RTX 4060 四次独立对比中，Decode 四次通过现有加速门槛，Prefill 有一次被 A/A 波动覆盖。[双输出案例与复跑](portfolio/source-eager-attention/README.md)

在仓库根目录用 PowerShell 启动工作台。Agent 从 `.env` 读取模型配置。 [本地工作台](http://127.0.0.1:8501)

```powershell
uv run --locked --extra ui --extra graph --extra cuda --env-file .env kernalagent workbench
```

在 **优化源码** 上传可信的单文件 PyTorch 源码和 JSON 输入规格，填写入口函数名。可以用 `probabilities` 和仓库的 Softmax 样例复现。源码按照本机当前账户权限在独立进程执行。 [Softmax 样例](examples/source/fused_softmax.py) · [输入规格](examples/source/fused_softmax.json)

工作台先从实际执行的 ATen 操作定位源码行，再由主控从可用的局部改写中选择。候选通过输出结构、数值、输入变更和随机状态校验后，才做整段函数的 A/A 和交替 A/B 计时。只有所有输入场景的整段收益超过噪声阈值才推荐补丁。源码规则涵盖末轴手写 Softmax、符合条件的无 mask 拆分 Attention、官方 LlamaRMSNorm 和符合捕获条件的 Llama Eager GQA。带 mask 的拆分 Attention 样例用于复现保留原实现的结果。 [带 mask 的反例](examples/source/masked_attention.py) · [反例输入规格](examples/source/masked_attention.json)

```powershell
$id = [guid]::NewGuid().ToString('N')
uv run --locked --extra cuda --env-file .env kernalagent optimize start examples/source/fused_softmax.py --entry probabilities --inputs examples/source/fused_softmax.json --run-id $id
uv run --locked kernalagent optimize status $id
```

进程中断后可在运行记录点击 **续跑此任务**，也可运行 `uv run --locked --extra cuda --env-file .env kernalagent optimize resume $id`。完成后下载报告、推荐补丁和证据 ZIP。解压证据包后运行 `uv run --locked kernalagent optimize verify <解压目录>`，复核摘要与原始配对。

Windows RTX 4060 Laptop 的实测包包含原始逐轮样本、代码、输入规格、模型决策与 SHA-256 清单。[Softmax 实测包](portfolio/source-softmax.zip) · [Softmax 推荐补丁](portfolio/source-softmax.patch) · [无 mask SDPA 实测包](portfolio/source-sdpa.zip) · [带 mask 反例证据包](portfolio/source-masked.zip)

| 实测入口与输入 | 原实现中位延迟 | 候选中位延迟 | 各轮加速比中位数 |
|---|---:|---:|---:|
| `probabilities`，`[1024, 2048]`，float32 | 78.629 µs | 18.384 µs | 4.28× |
| `probabilities`，`[2048, 2048]`，float32 | 376.235 µs | 42.448 µs | 9.42× |
| `unmasked_attention`，`[1, 8, 512, 64]`，float16 | 81.976 µs | 54.384 µs | 1.51× |

在仓库根目录用 `git apply --check --directory=examples/source portfolio/source-softmax.patch` 预检 Softmax 补丁。

![源码工作台中的热点、整段函数延迟和推荐补丁](portfolio/source-workbench.png)

## 历史实验与演示

### 离线复核源码优化

用 `uv run --offline --locked --extra ui kernalagent workbench` 启动工作台。需要已缓存的 uv 依赖。在 **优化源码** 选择 **残差更新 · 模型提案样例** 或 **Normalized Blend · 保留原实现**，点击 **查看已核验的归档结果**。页面核验归档后显示候选、阶段判定及原始配对。两例均可在没有模型 API、模型权重和可用 CUDA 的环境中查看。命令行可用 `optimize verify` 核验解包后的证据，残差更新的独立复测用 `optimize summarize` 汇总。 [两条演示、干净环境验收与复跑](portfolio/model-transfer/README.md)

### 后续性能任务的验收标准

1. 开工时冻结目标负载、基线版本、目标调用占比、预期消除的开销和停止条件。估算的字节或整段收益与实测数据分别记录。
2. 写清补丁允许的 shape、dtype、stride、阶段及域外行为。正式计时前验证留出输入、预测结果和相关错误候选的拒绝路径，记录失败原因。
3. 局部入口和整段部署路径分别做独立复测。保存原始样本、A/A 阈值、计时区间和环境。域判断包含在部署计时内，初始化、采集、诊断追踪和缓存准备按各自边界报告。
4. 报告分别说明哪些范围支持采纳，哪些应保留原实现，以及依据。公开最短复跑和离线核验步骤，引用可追溯的代码、输入和原始证据。

![KernalAgent 的 Prefill 和 Decode 结果页](portfolio/workbench.png)

1. 点击 **打开实测演示**，查看已核验的 Attention 证据。展开 **Agent 动作与审查** 可查看第 3 轮 Decode 的补测请求、事实 ID 和原始配对。 [Attention 证据包](portfolio/attention/report.md)
2. 在 **新建实验** 选择 Attention 或 Softmax、目标与策略。Attention 的总预算设为 `13` 时，页面预览 12 个初始配对和 1 个补测预算。点击 **启动实验** 后，保存带 `run_id` 的页面地址即可重新打开运行记录。
3. 查看 **运行记录** 中的实际进度和决策。任务显示 **可恢复** 时，点击 **续跑此任务**。已提交的配对由原任务核验并复用。
4. 完成后点击 **查看分场景结果**，再点击 **准备证据包** 和 **下载证据包 ZIP**。解压后运行 `uv run --locked kernalagent evidence verify <解压目录>`，核对 SHA-256 并复算统计。

只演示已有证据时，启动命令可以简化为 `uv run --locked --extra ui kernalagent workbench`。默认监听 `127.0.0.1`，浏览器任务写入 `results/w`。可用 `--port` 和 `--root` 调整监听端口和任务目录。

## SmolLM2 Prefill / Decode 后端实验

同一次 greedy 生成采集 `HuggingFaceTB/SmolLM2-135M-Instruct` 第 6 层的 SDPA 输入和输出。`float16` 输入有 264 个 prompt 位置，其中 8 个是左 padding。Prefill 的 Q/KV 长度是 264/264，缓存 decode 是 1/265。模型有 9 个 Q 头和 3 个 KV 头。采集保存 Transformers 送入 PyTorch 的实际张量及显式 mask，包括模型在该 mask 下展开的 9 个 KV 头。重放恢复原始 stride。采集时两个 SDPA 输出的重放最大绝对误差均为 0。 [SmolLM2 模型卡](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) · [PyTorch SDPA 文档](https://docs.pytorch.org/docs/main/generated/torch.nn.functional.scaled_dot_product_attention.html)

测量区间是预热后的单层 SDPA 调用。PyTorch ATen profiler 单独确认实际分派路径，显存峰值增量和计时前的 layout 准备成本单独记录。KV cache 构造、投影层和整模型生成不在该计时区间。报告中保留探测不支持、输出校验失败和收益不确定的情况。

### 从固定权重采集并运行

下面的 PowerShell 命令下载约 270 MB 的权重和 tokenizer。`capture` 会核对锁定版本的六个 SHA-256，权重留在本地 `results/`。模型加载使用 Transformers 4.57.6，复算已生成的包可直接用 `evidence verify`。 [ModelScope 权重镜像](https://www.modelscope.cn/models/HuggingFaceTB/SmolLM2-135M-Instruct)

```powershell
$revision = 'c134cb42e51e0d1f29041149173377c623c99b25'
$model = 'results/model-assets/smol'
New-Item -ItemType Directory -Force $model | Out-Null
foreach ($name in @('config.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json','generation_config.json','model.safetensors')) {
    curl.exe -fL --retry 1 -o "$model/$name" "https://www.modelscope.cn/api/v1/models/HuggingFaceTB/SmolLM2-135M-Instruct/repo?Revision=$revision&FilePath=$name"
    if ($LASTEXITCODE -ne 0) { throw "Download failed for $name" }
}
uv run --locked --extra cuda --extra graph --extra llm kernalagent attention capture $model --output-dir results/at2
uv run --locked --extra cuda --extra graph kernalagent attention plan results/at2 --output results/at2/plan.json
```

`attention plan` 探测每个场景的默认 SDPA、Math、Efficient、Flash 与 cuDNN，优先选择通过数学参考及捕获输出校验的不同分派。`--prefill-candidate` 和 `--decode-candidate` 可指定强制后端。若探测失败，命令会保留诊断并拒绝把该后端加入计划。每个场景测量计划中各自选定的一个候选，Agent 的补测选择限定在这些经过校验的比较中。

启动下节所述的 Ollama 服务后，在仓库根目录运行以下命令。换用 `portfolio/attention/rerun.json` 可以直接回放发布包中的 Q/K/V，无需重新下载权重。`task resume` 应沿用开始时使用的 `run_id` 和根目录。

```powershell
$id = [guid]::NewGuid().ToString('N')
uv run --locked --extra cuda --extra graph kernalagent task start results/at2/plan.json --goal 'Prioritize cached single-token decode. Use the final pair for the verified decode candidate if its interval is near the measured noise.' --budget 13 --mode adaptive --run-id $id --root results/a --base-url 'http://127.0.0.1:11439/v1' --planner-model 'kernalagent-reviewer:1.5b' --reviewer-model 'qwen3.5:4b' --reasoning-effort none --json-schema --model-timeout 90 --max-model-tokens 384
uv run --locked --extra cuda --extra graph kernalagent task resume $id --root results/a
uv run --locked kernalagent evidence verify portfolio/attention --output results/attention-recomputed.json
```

冻结回放读取同一批 12 个已验证初始配对，分别评估 prefill 优先、decode 优先、Flash 探测失败和噪声内且无剩余预算的情况。真实模型只生成决策，回放没有发起新的 CUDA 配对。

```powershell
uv run --locked --extra graph kernalagent evaluate --frozen portfolio/attention --output-dir results/af --base-url 'http://127.0.0.1:11439/v1' --planner-model 'kernalagent-reviewer:1.5b' --reviewer-model 'qwen3.5:4b' --reasoning-effort none --json-schema --model-timeout 90 --max-model-tokens 384
```

### RTX 4060 Laptop 验收

Windows，PyTorch `2.11.0+cu128`，CUDA `12.8`，cuDNN `9.19.0`，驱动 `617.71`。两种场景的默认请求实际均走 Efficient SDPA。当前 PyTorch 未编译 FlashAttention。强制 cuDNN 在 prefill 的输出校验失败，仅进入 decode 的性能比较。 [实测报告和探测证据](portfolio/attention/report.md)

| 场景 | 对照 | A/B 轮数 | 默认／候选中位延迟 (µs) | 候选加速比中位数 | 配对差／A/A 阈值 (µs) | 部署结论 |
|---|---|---:|---:|---:|---:|---|
| Prefill 264/264 | Efficient／Math | 2 | 39.99／192.86 | 0.2075× | −152.865／37.496 | 保留默认 |
| Decode 1/265 | Efficient／cuDNN | 3 | 81.11／55.44 | 1.4267× | +25.663／64.222 | 当前证据不足以替换 |

`qwen3.5:4b` 引用 decode 的配对差和噪声阈值，请求第 3 轮补测。配对提交后主动结束进程，恢复从 12 个已记账配对、一轮待执行开始，最终计入 13 对。39 个原始结果及完成记录哈希一致，审查记录也保持一致。发布包从仓库外目录验证了 75 个文件，并重算了 13 个配对。 [恢复核对记录](portfolio/attention-studies/recovery.json)

四个冻结用例中，规则与自适应均命中 3/4，均为零误报加速。自适应发起两次真实调用，共 1,676 token、17.09 秒。两种策略在 prefill 优先用例均选了 decode。自适应审查选择停止，但裁决与所引用的充分证据原因不一致，程序回退到了规则动作。 [冻结回放原始回复和成本](portfolio/attention-studies/frozen-models.json)

## 可复核的双 Agent 作品集

```mermaid
flowchart LR
    Plan[封存计划] --> Graph[LangGraph]
    Graph <--> DB[(SQLite 检查点与模型调用记录)]
    Facts[程序计算的事实表] --> Graph
    Graph -->|存在实质选择| Planner[主控选择动作与事实]
    Planner -->|审查可能改变决策| Review[独立审查]
    Planner --> Gate[校验原因与事实引用]
    Graph -->|固定轮次或快速路径| Gate
    Review --> Gate
    Gate -->|补测| Pair[PairSpec 与 CUDA 配对工具]
    Pair -->|已验证原始样本| Facts
    Gate -->|停止| Report[统计报告与 SHA-256 证据包]
```

演示对比 `torch_builtin` 与 `nvrtc_fused`，覆盖合成 Softmax `[4096, 2048]` 和 ResNet-18 真实 logits `[1, 1000]`。预算 13 包含 12 个初始配对和最多 1 个补测。程序从已验证配对生成带 ID、单位和产物引用的事实表。模型返回动作 ID、原因代码和事实 ID。数值、单位与统计判定由程序填入报告。无效引用、非法动作或超时触发规则回退，原始模型回复保存在决策审计中。

`rules`、`planner`、`planner+reviewer` 和 `adaptive` 共用 `task start`。固定轮次和唯一合法执行动作由程序调度。`adaptive` 也会直接执行唯一可用的补测，并在预算耗尽且无替换建议时跳过审查。拟推荐替换、场景判定冲突或仍可补测且指标接近噪声时，审查可以调整合法动作或保留不确定结论。

用 `--base-url`、`--planner-model` 和 `--reviewer-model` 指定同一 OpenAI 兼容接口上的两种模型。也可使用 `KERNALAGENT_BASE_URL`、`KERNALAGENT_PLANNER_MODEL` 和 `KERNALAGENT_REVIEWER_MODEL`。凭据读自 `KERNALAGENT_API_KEY` 或 `API_KEY`。`uv run --env-file .env` 可以载入本地配置，`BASE_URL` 和 `MODEL` 也可作为主控配置来源。远程网关默认使用 HTTPS，回环地址可使用 HTTP。校园网关需要使用 HTTP 时，在 `.env` 设置 `KERNALAGENT_HTTP_GATEWAY_HOST=aigw.dlut.edu.cn`。该配置仅授权这个主机名，HTTP 请求中的凭据和请求内容以明文传输。[Chat Completions 接口](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create)

### 本机双模型演示

在一个 PowerShell 窗口启动 Ollama。通过 CPU 推理隔离模型服务与 CUDA 测量。模型放在自定义目录时可设置 `OLLAMA_MODELS`。

```powershell
$env:OLLAMA_HOST = '127.0.0.1:11439'
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:OLLAMA_VULKAN = 'false'
$env:OLLAMA_CONTEXT_LENGTH = '4096'
ollama serve
```

<details>
<summary>加载验收使用的两个模型</summary>

在第二个 PowerShell 窗口执行。已有模型可直接复用。导入的 Qwen2.5-Coder 使用 Qwen 官方的 Q4_K_M 权重，模型别名为 `kernalagent-reviewer:1.5b`，可分配给任一角色。[Qwen 模型文件](https://www.modelscope.cn/models/Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF) · [Ollama 兼容接口](https://docs.ollama.com/api/openai-compatibility)

```powershell
$env:OLLAMA_HOST = '127.0.0.1:11439'
ollama pull qwen3.5:4b
New-Item -ItemType Directory -Force results/portfolio-ollama | Out-Null
$gguf = 'results/portfolio-ollama/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf'
curl.exe -fL -o $gguf 'https://www.modelscope.cn/api/v1/models/Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF/repo?Revision=master&FilePath=qwen2.5-coder-1.5b-instruct-q4_k_m.gguf'
if ((Get-FileHash $gguf).Hash -ne 'CC324AF070C2ECBFD324A30884D2F951A7FF756ABA85CB811A6EC436933BB046') { throw 'Reviewer GGUF checksum mismatch' }
@('FROM ./qwen2.5-coder-1.5b-instruct-q4_k_m.gguf', 'PARAMETER num_gpu 0', 'PARAMETER temperature 0') | Set-Content -Encoding Ascii results/portfolio-ollama/Modelfile
ollama create kernalagent-reviewer:1.5b -f results/portfolio-ollama/Modelfile
```

</details>

```powershell
$id = [guid]::NewGuid().ToString('N')
uv run --locked --extra graph --extra cuda kernalagent task start portfolio/live/rerun.json --goal 'For deployment prioritize the ResNet-18 logits if evidence is inconclusive. With one pair left, the ResNet-18 follow-up can change the deployment decision.' --budget 13 --mode adaptive --run-id $id --root results/v --base-url 'http://127.0.0.1:11439/v1' --planner-model 'kernalagent-reviewer:1.5b' --reviewer-model 'qwen3.5:4b' --model-timeout 100 --max-model-tokens 384 --max-planner-calls 1 --max-reviewer-calls 2 --reasoning-effort none --json-schema
uv run --locked --extra graph --extra cuda kernalagent task status $id --root results/v
uv run --locked --extra graph --extra cuda kernalagent task resume $id --root results/v
```

`--model-timeout`、`--max-planner-calls`、`--max-reviewer-calls` 和 `--max-model-tokens` 控制调用预算。`--reasoning-effort` 和 `--json-schema` 可用于支持这些参数的 API。SQLite 在每次模型请求前保留一次尝试，已验证响应可在恢复时复用。超时、非法输出、调用中断和配置不可用转回规则策略。图用同步检查点保存待执行动作，已提交的配对按同一 ID 读取。`decisions.json` 记录动作、证据、模型 ID、回退和 token 用量。报告保留统计判定与审查后的结论。

### 验收与结果

脚本化用例的预期集合和标签依据收入仓库。下面的命令生成 Markdown、JSON 和逐用例任务产物。评估使用短目录层级，Windows 路径过长时会要求换用 `results/e` 或 `D:\ka` 一类短目录。每次用新的输出目录。 [版本化用例](examples/decision-cases.json)

```powershell
uv run --locked --extra graph kernalagent evaluate --output-dir results/e
```

| 策略 | 脚本化命中 | 脚本化调用 | 冻结证据命中 | 真实模型调用 | token | 模型秒数 |
|---|---:|---:|---:|---:|---:|---:|
| `rules` | 7/9 | 0 | 1/2 | 0 | 0 | 0.00 |
| `planner` | 8/9 | 6 | 1/2 | 1 | 546 | 1.76 |
| `planner+reviewer` | 9/9 | 21 | 1/2 | 3 | 1,453 | 10.04 |
| `adaptive` | 9/9 | 20 | 2/2 | 2 | 1,145 | 3.22 |

脚本化回放的四种模式均有 6 个补测、零误报加速、零重复配对及扣减。在两道冻结 CUDA 证据用例上，真实模型的自适应策略少发一次审查请求。固定双 Agent 在单轮预算用例的审查返回了不兼容的裁决并回退。调用数和耗时取自该批运行，模型结果会随采样和服务负载变化。 [可分享证据与逐用例记录](portfolio/README.md)

RTX 4060 Laptop 的自适应演示完成 13 个 CUDA 配对。主控选择 ResNet-18 第 3 轮，审查接受。预算耗尽时程序直接结束。两次真实请求共 1,181 token、7.91 秒，配对采样的 CUDA 事件累计 0.862 秒，KernalAgent 任务墙钟 12.22 秒。以下两组中位差均低于各自的 A/A 阈值。 [实测报告](portfolio/live/report.md) · [决策和调用记录](portfolio/live/decisions.json)

| CUDA 场景 | A/B 轮数 | 加速比中位数 | 基线减候选中位数 (µs) | A/A 阈值 (µs) | 结论 |
|---|---:|---:|---:|---:|---|
| 合成 Softmax `[4096, 2048]` | 2 | 0.9564× | -14.384 | 90.144 | 当前数据不足以确认收益 |
| ResNet-18 logits `[1, 1000]` | 3 | 1.3177× | +3.187 | 18.274 | 当前数据不足以确认收益 |

离线验证会检查清单和配对身份，再用原始样本重算统计。可把 `portfolio/live` 复制到其他目录验证。 [证据包清单](portfolio/live/SHA256SUMS)

```powershell
uv run --locked kernalagent evidence verify portfolio/live --output results/recomputed.json
```

## 可续跑的 Softmax Agent 任务

`task` 使用 LangGraph 和 SQLite 在本机运行规则决策。下面的计划回放已保存的 ResNet-18 logits，以 `torch_builtin` 和 `nvrtc_fused` 对比。两组 A/A 和一组 A/B 各有两轮，共 6 个初始配对。预算按完成的唯一配对计数，包含初始计划。

```powershell
$run = [guid]::NewGuid().ToString('N')
uv run --locked --extra graph --extra cuda kernalagent task start examples/softmax-task.json --goal '复核 ResNet-18 logits 的 Softmax 优化收益' --budget 8 --run-id $run
uv run --locked --extra graph --extra cuda kernalagent task status $run
uv run --locked --extra graph --extra cuda kernalagent task resume $run
```

`--root` 默认是 `results/tasks`，三个命令使用同一个根目录。`--run-id` 可省略，启动时会输出生成的 ID。状态 JSON 显示已完成轮数、剩余预算、待执行动作和最后一次决策。另开 PowerShell 时可用同一个 `run_id` 查看或续跑。

| 位置 | 用途 |
|---|---|
| `<root>/checkpoints.sqlite3` | LangGraph 检查点，`thread_id` 等于 `run_id`，保存目标、待执行动作、已验证轮次引用、预算和判定。 |
| `<root>/<run_id>/plan.json` | 已封存的初始计划和配置、输入指纹。 |
| `<root>/<run_id>/<场景>/aa` 和 `ab` | 配对规格、原始计时样本和 `complete.json`。 |
| `<root>/<run_id>/decisions.json`、`summary.json` 和 `report.md` | 完成后导出的动作、依据、证据和报告。`local_gpu` 为实测，`test_fixture` 为测试夹具。 |

图以同步持久化先提交 `NextAction`，随后才调用配对工具。进程在配对产物提交后退出时，续跑会重用同一轮次 ID 和已验证结果，按动作 ID 计数。补测只追加一个 A/B 动作，沿用下一轮编号和交替顺序。证据达到原有判定规则就结束，预算用完仍不明确时报告“当前数据不足以确认收益”。规则接受 `DecisionContext` 并返回 `NextAction`，任务入口校验动作参数及证据引用。每次调用配对工具都持有同一 Windows 用户共享的 GPU 锁，跨不同 `--root` 生效。争用时命令会提示重试，待执行动作保留在 SQLite。该命令的有效计划只执行配对测量，Nsight 采集仍可通过实验入口运行。[LangGraph SQLite 检查点](https://reference.langchain.com/python/langgraph.checkpoint.sqlite/SqliteSaver)

```powershell
uv run --locked --extra graph --extra cuda python -m unittest discover -s tests -v
```

## Softmax 多轮实验

[演示计划](examples/softmax-experiment.json)在同一次运行中测量合成 `[4096, 2048]` 输入和已保存的 ResNet-18 `[1, 1000]` logits。两者使用 `float32`，分别把 `nvrtc_fused` 和 `torch_builtin`、`torch_eager` 比较。Windows 原生 Nsight 采集只针对合成场景的主基线和候选。

```powershell
uv run --locked --extra cuda kernalagent experiment examples/softmax-experiment.json --output-dir results/softmax-demo
```

如果 `nsys.exe` 位于自定义安装目录，可以先把其完整路径赋给 `$env:KERNALAGENT_NSYS`。计划的 `baseline`、`candidate`、`also_compare` 和 `profile` 可通过 `--baseline`、`--candidate`、`--also-compare` 和 `--profile` 或 `--no-profile` 覆盖。每个场景的 `config` 相对于计划文件解析，场景的 `profile` 可关闭全局开启的采集。输出目录须为新目录。

结果目录含可直接复跑的 `plan.json`、`summary.json`、`report.md`、每轮结果和 Nsight 产物。保存的计划记录配置和实际输入的 SHA-256。可用它在新目录复跑，例如只采集独立性能数据。

```powershell
uv run --locked --extra cuda kernalagent experiment results/softmax-demo/plan.json --output-dir results/softmax-repeat --no-profile
```

### 续跑和单轮工具

实验进程中断后，在原运行目录继续。续跑使用该目录中保存的计划和运行 ID。配置或输入的 SHA-256 发生变化时，需要用新目录启动实验。

```powershell
uv run --locked --extra cuda kernalagent experiment --resume results/softmax-demo
```

每轮的 ID 由 `run_id/场景/aa 或 ab/对照实现/轮次` 组成。轮次目录内保存 `spec.json`、编号独立的 `attempts/` 和原子提交的 `complete.json`。完成记录包含两份原始结果的相对路径及 SHA-256。两份结果已落盘且均可验证时，续跑补写完成记录。只有一份有效结果或身份不匹配时，续跑按原顺序重测整对并保留旧尝试。轮次和实验入口使用进程退出后自动释放的系统文件锁。旧格式结果仍可用 `compare` 读取。续跑旧运行目录时，已有的平铺结果会保留，配对轮次按新格式重新采样。

主控或审查程序可以调用 `kernalagent.pair.measure_pair()`，也可以执行一份保存好的轮次规格。`pair` 的标准输出是一份 JSON，包含轮次 ID、尝试编号、两次执行的位置、原始结果路径、中位延迟、计时口径和正确性。`disposition` 表示实测 `measured`、已有结果 `reused` 或补记完成 `recovered`。

```powershell
uv run --locked --extra cuda kernalagent pair results/softmax-demo/synthetic/ab/torch_builtin/1/spec.json --run-dir results/softmax-demo
```

每个场景先测各实现的 A/A 复测，再按 `A→B`、`B→A` 交替执行 A/B。报告用两种实现各自 A/A 的最大绝对差的两倍作为该对照组的阈值，并展示 A/B 的逐轮配对差。各轮方向一致且配对差中位数的绝对值超过阈值时，才判定候选更快或更慢。延迟结论取自无追踪运行。原生 Nsight 失败时报告标记待验收，`capture.json` 保存命令、版本和错误诊断。

合成场景每次放入一个调用，短算子场景每个样本放入 64 个调用。分块样本的 `block_elapsed_ms` 保存整块事件时长，`latencies_ms` 保存除以 `block_size` 后的每调用平均时长。两种方法都可以包含主机提交间隙。`bench` 和 `profile` 也支持通过 `--block-size` 选择分块大小。

`nvrtc_fused` 使用 PyTorch CUDA wheel 随附的 NVRTC，把末维 Softmax 的归约与归一化融合为每行一个 CUDA block。它支持 Windows 上连续、末维宽度不超过 8192 的 `float32` 输入。结果记录架构、编译参数、源码摘要、编译和模块加载时间，以及正确性检查之前的首调及同步时间。CUDA C++ 和运行时编译接口见 [NVIDIA NVRTC 文档](https://docs.nvidia.com/cuda/archive/12.8.0/nvrtc/index.html)。

## 运行 Softmax 实验

在装有 NVIDIA 驱动的 Windows x64 上，进入仓库根目录。项目使用 Python 3.12，`cuda` 可选依赖从[南京大学 PyTorch 镜像](https://mirrors.nju.edu.cn/pytorch/whl/cu128/torch/)安装锁定的 `torch==2.11.0+cu128`。

```powershell
uv sync --locked --extra cuda
uv run --locked --extra cuda kernalagent bench examples/softmax.json --implementation torch_builtin --output results/builtin.json
uv run --locked --extra cuda kernalagent bench examples/softmax.json --implementation torch_eager --output results/eager.json
uv run --offline --no-sync kernalagent compare results/builtin.json results/eager.json
```

`examples/softmax.json` 可配置 `shape`、`dtype`、`warmup`、`samples` 和 `seed`。`dtype` 支持 `float32`、`float16` 和在 GPU 上原生支持的 `bfloat16`。固定种子生成 CPU `float32` 正态输入，再转换为所需 dtype 并放到 GPU。

`torch_builtin` 直接调用 `torch.softmax`。`torch_eager` 用 PyTorch 张量操作实现减最大值、指数、求和和除法，以 `float32` 计算并转换回输入 dtype。两者都先根据内置实现校验形状、dtype 和数值。失败时保存正确性诊断并返回非零退出码，采样数组为空。

每个样本用同一 CUDA stream 上的两个事件围住一次算子调用，单位为毫秒。输入准备、输出校验和已配置的预热均在采样之前完成。该区间可以包含主机提交操作时的间隙。驱动、电源状态和后台负载可能造成重复运行之间的延迟波动。CUDA events 的计时细节见 [PyTorch CUDA semantics](https://docs.pytorch.org/docs/2.11/notes/cuda.html)。

## 离线复核

`compare` 用 `latencies_ms` 的原始样本计算中位数和样本数。加速比为基线中位数除以候选中位数，小于 1 表示候选更慢。工具会检查算子、配置、GPU、运行环境、计时方法和正确性条件，条件不一致或样本无效时返回非零退出码。

安装过项目即可离线比较，比较命令只用 Python 标准库。仓库附带 RTX 4060 Laptop GPU 的两份实测结果，各包含 50 个样本。

```powershell
uv run --offline --no-sync kernalagent compare examples/results/softmax-torch-builtin.json examples/results/softmax-torch-eager.json
```

## Matmul 与 LayerNorm

Matmul 和 LayerNorm 继续支持 `bench`、`compare` 和 `experiment`。Matmul 形状 `[M,K,N]` 对应 `[M,K] @ [K,N]`。LayerNorm 固定 `eps=1e-5`，在末维执行无仿射参数的归一化。

## Nsight Systems 采集和离线导入

安装 [NVIDIA Nsight Systems](https://developer.nvidia.com/nsight-systems/get-started)，使 `nsys.exe` 在 PATH 上，或将它的完整路径赋给 `$env:KERNALAGENT_NSYS`。采集会为每次基准测试标注唯一 NVTX 区间，导出 SQLite 并根据 CUDA correlation ID 关联该区间内的 CPU API 和 GPU kernel。

```powershell
uv run --locked --extra cuda kernalagent profile examples/softmax.json --implementation torch_builtin --output-dir results/softmax-profile-base
uv run --locked --extra cuda kernalagent profile examples/softmax.json --implementation torch_eager --output-dir results/softmax-profile-eager
uv run --offline --no-sync kernalagent report results/softmax-profile-base/run.json results/softmax-profile-eager/run.json --profiles results/softmax-profile-base/timeline.json results/softmax-profile-eager/timeline.json --config examples/softmax.json --output results/softmax-profile-report.md
```

报告会核对 Profiler 运行和性能结果的实验条件。可先在同一环境执行 `bench`，把独立于追踪采集的性能结果作为报告的前两个参数。离线导入可使用 `import-profile run.json timeline.sqlite --output imported.json`。直接导入 `.nsys-rep` 需要本机 Nsight Systems 执行 SQLite 导出。

[Softmax 追踪报告](examples/nsight/report.md)随附两份原始 Nsight 记录、SQLite 导出和逐事件时间线。该组数据在本机 RTX 4060 Laptop GPU 的 WSL2 环境采集，并在 Windows 上完成离线导入复核。

## ResNet-18 冻结证据

历史 Softmax 实验及评估使用同目录的配置和冻结 logits。`input_file` 相对于配置文件解析。 [RTX 4060 上的 ResNet-18 实测报告](examples/resnet18/report.md)
