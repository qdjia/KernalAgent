# KernalAgent

在 Windows 上分析 PyTorch 推理源码，用真实 GPU 测量决定是否采用补丁。输入一个可信的 Python 文件、入口函数名和 JSON 样例，输出热点、候选 diff、正确性结果、逐轮延迟和可离线核验的证据包。

- **优化源码** 支持多候选搜索、模型提案与一次修订。可使用确定性合成输入，或回放 SmolLM2 推理时捕获的张量。
- **新建实验** 支持 Softmax 与 Attention 计划。Agent 可在预算内补测，运行记录显示选择依据、工具调用、审查与回退。
- **结果与证据** 可查看每个场景的配对、噪声门槛与建议，下载证据包和已推荐的补丁。

![工作台中的 Prefill 与 Decode 结果](portfolio/workbench.png)

## 快速开始

在 Windows x64 安装 Python 3.12 和 uv，在仓库根目录运行 PowerShell。只看已有案例无需 CUDA、模型权重或 API 密钥。

```powershell
uv run --locked --extra ui kernalagent workbench
```

打开 [本地工作台](http://127.0.0.1:8501)。点击 **打开实测演示** 查看 Attention 任务。也可以在 **优化源码** 选择残差更新或 Normalized Blend，点击 **查看已核验的归档结果**，对比推荐和保留原实现的依据。

## 在本机优化 Softmax

实际测量需要 NVIDIA GPU 和兼容 CUDA 12.8 的驱动。以下命令安装全部可选依赖，随后沿用该环境。仅运行可信代码，独立进程拥有当前用户权限。

```powershell
uv sync --locked --python 3.12 --all-extras
$id = [guid]::NewGuid().ToString('N')
uv run --no-sync kernalagent optimize start examples/source/fused_softmax.py --entry probabilities --inputs examples/source/fused_softmax.json --mode rules --run-id $id
uv run --no-sync kernalagent optimize status $id
```

在工作台用 `uv run --no-sync kernalagent workbench` 打开 **运行记录**。默认任务目录为 `results/w`。中断后点击 **续跑此任务** 或执行 `uv run --no-sync kernalagent optimize resume $id`。恢复时核对封存输入和已提交配对。

也可上传 [源码](examples/source/fused_softmax.py) 和 [输入规格](examples/source/fused_softmax.json)，填写 `probabilities`。指定参数顺序、shape、dtype、种子和采样条件，或提供捕获记录。目前需要显式指定入口和场景。规则覆盖末轴手写 Softmax、满足条件的无 mask Attention、Llama RMSNorm 和 Eager GQA。[带 mask 的反例](examples/source/masked_attention.py) 可用于检查适用边界。

## Agent 如何做决定

1. PyTorch Profiler 将实际 ATen 活动关联到源码。每次从原文件生成一处改写，用 `--max-candidates` 和 `--pair-budget` 限制尝试与测量。
2. 规则未覆盖时，可显式启用 `--model-proposal --holdout held_out`。模型接收源码、可见输入摘要和热点，失败后最多修订一次。隐藏场景留在本地参与验收。候选限定为入口内的 PyTorch 改写。
3. 先核对结构、shape、dtype、布局、数值和输入变更。通过后用无追踪 CUDA Events 测量预热后的完整入口。块采样按调用次数均摊，分别做同实现 A/A 和交替顺序 A/B。全部场景通过收益门槛才推荐。
4. 计划任务由 LangGraph 和 SQLite 记录待执行动作与检查点。Planner 和 Reviewer 只能在合法动作内选择。程序核对证据、预算和最终判定。`rules` 模式无需模型。

使用兼容 API 时，在本地 `.env` 配置 `KERNALAGENT_BASE_URL`、`KERNALAGENT_API_KEY`、`KERNALAGENT_PLANNER_MODEL` 和 `KERNALAGENT_REVIEWER_MODEL`，建议使用 HTTPS。运行 `uv run --no-sync --env-file .env kernalagent workbench`。仅向获准接收源码的服务发送提案。

## RTX 4060 Laptop 实测

下表是归档样例的结果。前三行测量单次入口调用，最后一行测量模型阶段。模型吞吐量需要单独验证。

| 负载 | 输入 | 结果与证据 |
|---|---|---|
| 手写 Softmax → PyTorch | 合成 FP32，1024×2048 / 2048×2048 | [4.28× / 9.42×](portfolio/source-softmax.zip) |
| 残差更新 → `torch.addcmul` | 合成可见 / 留出 | [四次运行](portfolio/source-model-proposal/summary.json)均越过噪声门槛，分别为 1.527–1.542× / 1.626–1.642× |
| Normalized Blend 删除冗余 clamp | 合成可见 / 本地选择 | [数值正确](portfolio/source-proposal-revision/normalized_blend/evidence.zip)，两个场景的配对差均低于 A/A 门槛，保留原实现 |
| SmolLM2 第 6 层 RMSNorm 补丁 | 真实模型单 token 缓存 Decode | [阶段延迟](portfolio/model-transfer/README.md) 0/3 次确认收益，保留原实现 |

## 复现与测试

```powershell
uv run --no-sync kernalagent evidence verify portfolio/attention
uv run --no-sync kernalagent compare examples/results/softmax-torch-builtin.json examples/results/softmax-torch-eager.json
uv run --no-sync python -m unittest discover -s tests
```

[作品集与复算命令](portfolio/README.md) 包含源码 ZIP 核验、独立复测、真实输入采集和历史研究入口。使用 `kernalagent --help` 查看 `bench`、`compare`、`pair`、`experiment`、`task` 等命令。`profile` 采集需要 Nsight Systems，`import-profile` 和 `report` 可离线分析已有记录。

### 从固定权重采集并运行

仅重新采集和模型级复跑需要下载 [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) 权重。采集工具校验六个文件的 SHA-256。使用全量环境执行下列命令。

```powershell
$revision = 'c134cb42e51e0d1f29041149173377c623c99b25'
$model = 'results/model-assets/smol'
New-Item -ItemType Directory -Force $model | Out-Null
foreach ($name in @('config.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json','generation_config.json','model.safetensors')) {
    curl.exe -fL --retry 1 -o "$model/$name" "https://www.modelscope.cn/api/v1/models/HuggingFaceTB/SmolLM2-135M-Instruct/repo?Revision=$revision&FilePath=$name"
    if ($LASTEXITCODE -ne 0) { throw "Download failed for $name" }
}
uv run --no-sync kernalagent attention capture $model --output-dir results/at2
uv run --no-sync kernalagent attention plan results/at2 --output results/at2/plan.json
```

### 性能实验与贡献约定

- 开始前固定负载、基线、耗时占比、优化假设和停止条件。标明适用布局与域外行为，覆盖留出输入和错误候选。
- 局部与模型阶段分别复测，保留原始样本、环境、计时边界、阈值、采用或保留的依据及最短复跑步骤。
- 研究输出写入 `results/`。仅将有独立展示或复核价值的成果连同一份可信证据放入 `portfolio/`。逻辑测试优先用最小样例，实验过程与使用文档分开维护。
