# KernelAgent

在 Windows 上分析 PyTorch 推理源码，用真实 GPU 测量决定是否采用补丁。提供一个可信的 Python 文件，输出热点、候选 diff、正确性结果、逐轮延迟和可离线核验的证据包。

- **优化源码** 默认结合图引导本地生成与已有规则。模型提案需要单独授权。可使用确定性合成输入，或回放 SmolLM2 推理时捕获的张量。
- **新建实验** 支持 Softmax 与 Attention 计划。Agent 可在预算内补测，运行记录显示选择依据、工具调用、审查与回退。
- **结果与证据** 可查看每个场景的配对、噪声门槛与建议，下载证据包和已推荐的补丁。

![工作台中的 Prefill 与 Decode 结果](portfolio/workbench.png)

## 快速开始

在 Windows x64 安装 Python 3.12 和 uv，在仓库根目录运行 PowerShell。只看已有案例无需 CUDA、模型权重或 API 密钥。

```powershell
uv run --locked --extra ui kernelagent workbench
```

打开 [本地工作台](http://127.0.0.1:8501)。点击 **打开实测演示** 查看 Attention 任务。也可以在 **优化源码** 选择残差更新或 Normalized Blend，点击 **查看已核验的归档结果**，对比推荐和保留原实现的依据。

## 只提供源码开始优化

实际测量需要 NVIDIA GPU 和兼容 CUDA 12.8 的驱动。以下命令安装 Eager 实验与界面依赖。仅运行可信代码，独立进程拥有当前用户权限。

```powershell
uv sync --locked --python 3.12 --extra cuda --extra graph --extra llm --extra ui
uv run --no-sync kernelagent optimize start examples/source/fused_softmax.py
```

在工作台用 `uv run --no-sync kernelagent workbench` 打开 **运行记录**。默认任务目录为 `results/w`。中断后点击 **续跑此任务** 或执行 `uv run --no-sync kernelagent optimize resume $id`。恢复时核对封存输入和已提交配对。

支持单文件、同步顶层函数与直线张量计算，包括同文件 helper、字面量标量默认值、矩阵收缩、归约、广播、基本布局变换和 mask。静态预览不执行源码。多个独立入口时用 `--entry` 指定函数，或在页面选择。动态分支、复杂装饰器、依赖实例状态的类及不可解析表达式需要先提取独立入口。

在 **优化源码** 上传或粘贴代码，默认自动推断。可按参数名补充 `shape`、`rank`、`dtype`、`scalar`、`layout` 或 `distribution`。界面也保留专家 JSON 和已捕获案例。CLI 示例使用 Windows PowerShell。

```powershell
$src = "examples/source/projection.py"
uv run --no-sync kernelagent optimize preview $src
uv run --no-sync kernelagent optimize start $src --entry transform --mode rules
uv run --no-sync kernelagent optimize start $src --constraints '{\"a\":{\"shape\":[16,48],\"dtype\":\"float16\"},\"b\":{\"shape\":[48,24],\"dtype\":\"float16\"}}'
# 专家模式
uv run --no-sync kernelagent optimize start examples/source/fused_softmax.py --entry probabilities --inputs examples/source/fused_softmax.json --mode rules
```

自动和专家模式默认 `rules`，无需 API。目标和源码只在明确启用相应模型功能时发送给配置的平台。`--assist-inputs` 只允许在有推断假设时请求一次输入建议，后续仍按所选策略搜索。`--mode planner` 允许多候选排序，`planner+reviewer` 或 `adaptive` 还允许按需复审。可以单独用 `--model-proposal` 授权补丁提案。各授权可组合，已记录的请求在续跑时复用。仅在授权发送源码时执行以下示例。

```powershell
uv run --no-sync --env-file .env kernelagent optimize start $src --assist-inputs --goal "FP16，矩阵乘法 M=16 K=48 N=24，向量偏置"
uv run --no-sync --env-file .env kernelagent optimize start $src --model-proposal --max-candidates 1
```

形状是实验假设或用户约束，张量数值由确定性种子合成。真实模型输入需使用捕获回放。worker 先以小输入试运行，默认最多 3 次（`--probes`）。试运行和三组正式输入按各自尺度推断，切片后重排会在 CPU 上有界调整自由维度，缩小规模后重新求解。矩阵乘法与 Linear 的类型约束沿保留类型的变换传播。明确指定的形状与类型不自动修改。输入与可推断中间结果的预算为可用显存的四分之一，上限 256 MiB。未知临时空间与库工作区可能使实际占用超出估算。

`visible` 可用于提案，`selection` 仅在本地验证和筛选。两者参与计时。独立 `final` 在搜索前封存，仅验证已选补丁一次，失败则撤销推荐。没有胜者时跳过盲测。三组输入不代表真实业务分布。运行成功不等于性能提升。

把启动返回的 `job.run_id` 赋给 `$id`。在 **结果与证据** 下载输入规格和 ZIP，或使用任务目录中的文件。仅对中断任务执行 resume。已冻结的输入不会重新生成，约束冲突、试运行预算耗尽或已知的输入错误需修正后新建任务。

```powershell
$id = "<run_id>"
uv run --no-sync kernelagent optimize status $id
uv run --no-sync kernelagent optimize resume $id
Expand-Archive "results/w/$id/evidence.zip" "results/view-$id"
Get-Content -Raw -Encoding UTF8 "results/view-$id/intake.json"
uv run --no-sync kernelagent optimize start $src --entry transform --inputs "results/view-$id/input-spec.json" --mode rules
uv run --no-sync kernelagent optimize verify .\evidence.zip
```

复跑时使用与该任务相同的源码和入口。离线核验检查清单、约束、输入身份、配对和盲测决策的一致性。确认实际张量与计算结果仍需在同一环境重放。冻结接入评测可用 `uv run --no-sync python benchmarks/evaluate_intake.py results/intake-eval` 在新目录执行，分项记录在 `metrics.json`。

规则覆盖末轴手写 Softmax、满足条件的无 mask Attention、Llama RMSNorm 和 Eager GQA。[带 mask 的反例](examples/source/masked_attention.py) 可用于检查适用边界。

### 保存与清理

独立 Worker 在源码任务完成后核验 `results/w/<run_id>/evidence.zip`，先发布归档，再移除归档覆盖且逐字节相同的运行文件。报告、原始配对、失败记录、Final 和部署结论均按原证据契约核验。任务登记、锁和进度留在工作目录。未完成的任务保留检查点。研究脚本可以继续使用展开目录。仅查看结果时用 `optimize status` 或工作台，无需手动解压。

```powershell
uv run --no-sync kernelagent artifacts inspect --root results
uv run --no-sync kernelagent artifacts prune --root results/w --dry-run
```

默认仅预览。确认没有外部脚本直接读取展开文件后，才将 `--dry-run` 改为 `--apply`。清理限于指定工作台中已登记、完成、可加锁并通过核验的源码任务。跳过联接和符号链接。历史研究与模型资产请保留原目录。

接入、图分析、候选生成和反馈评测先保存任务 ID、原始墙钟和峰值显存，再发布具名 ZIP。优先用硬链接，权限或文件系统受限时改用目标目录内的临时副本，核对 SHA-256 后改名。两个路径都应视为只读。发布中断可按相同命令和目录重试，已有成本记录的实验不会重测，异名内容冲突会报错。

归档损坏时状态为 `invalid_evidence`。只有仍保有完整散落证据时，才可用 `uv run --no-sync kernelagent artifacts recover $id --root results/w`。核验完整替代包与运行身份后，原件保存在同目录的 `evidence.damaged`。只有损坏 ZIP 时需要从备份恢复。

## 复核计算图和优化机会

自动模式和专家 JSON 都会采集可见场景的计算图。完成上面的 `projection.py` 任务后，使用它的 `$id`，或从工作台 **结果与证据 → 计算图与优化机会** 查看同一份分析。下载 ZIP 后可在没有 GPU 和模型 API 的环境复核。也可以用下列命令从默认任务目录导出。

```powershell
uv run --no-sync kernelagent optimize graph $id
uv run --no-sync kernelagent optimize status $id --export .\evidence.zip
Expand-Archive .\evidence.zip "results/diff-$id"
Get-Content "results/diff-$id/trials/*/patch.diff"
uv run --no-sync kernelagent optimize graph .\evidence.zip --json
uv run --no-sync kernelagent optimize verify .\evidence.zip
```

- **图的边界**。在已有 Profiler 重复执行中，TorchDispatch 按调用顺序记录实际经过的 ATen 操作、参数、来源行和张量布局。同一行的两次调用仍有各自的节点。仅分析可见输入。普通专家 JSON 可用 `--holdout 场景名` 排除本地筛选输入。遇到可变操作、未知来源或重复间依赖变化，保留原热点并注明降级原因。图或检查点不一致会终止任务，需排查原因后新建。真实中断可原目录续跑。
- **时间的分母**。Kineto 按 CPU 提交关联设备活动。`coverage.all` 统计记录到的 Kernel、memcpy、memset，`coverage.kernel` 仅统计 Kernel。各自给出关联条数、累计时长及占比。缺失时用 `null`。热点和区域的每次活动耗时按追踪次数均摊，CPU 范围含追踪开销，GPU 跨度可含空隙与重叠。活动按 ID 去重，重叠区域不可相加。只有无追踪配对可用于性能判定。
- **排序与决策**。逐元素链、矩阵后处理、归约、布局物化、纯计算复用按证据强度、输出存储约束、受影响活动占比、风险、可能减少的提交与物化、稳定 ID 排序。搜索只从已关联的合法策略中选取。矩阵主计算另列。逻辑字节按元素数与元素大小估算，不代表 DRAM 流量。没有合法实现时保留分析和原实现。只有显式授权才向模型提供可见摘要。
- **图版本**。新任务使用 v2。返回树中 `dict` 保存有序键值对，`list` 和 `tuple` 分别保存子项，只有内部 `ref` 指向张量。普通字符串和用户键按原值保存。`return_count` 表示返回引用次数。`materialization` 区分独立复制、布局、精度转换和类型往返。保留返回值的独立存储、步幅、目标类型及中间舍入。机会的 `logical_bytes` 与假设可减少的 `potential_bytes` 分开，重叠的 `alternatives` 不能累加。v1 沿用原编码及排序规则。未采集图的历史包仍可核验。
- **离线接口**。`--json` 的 `scenarios.<场景>` 提供图、热点、活动和带验证状态的 `opportunities`。在包内，`profile.json` 的 `result[].graph` 保存实际依赖，`activity_ids` 索引同场景的 `activities`。`selection.json` 的 `result.analysis` 保存区域、引用、重叠和排序。核验会重建分析并与摘要比对，无法证明采集机器上的原始事件未经伪造。

专项评测使用新目录。首条命令在 CUDA 上执行，第二条只重放封存证据。参考类别、禁止项和目标 ATen 区域在运行前保存到 `suite.json`，逐例结果见 `comparison.json`，额外追踪开销见 `overhead.json`。

```powershell
uv run --no-sync python benchmarks/evaluate_graph.py results/graph-eval --overhead
uv run --no-sync python benchmarks/evaluate_graph.py results/graph-eval --replay
```

启用通用生成前，RTX 4060 Laptop 在图 v2 的一次 20 例复测中，规则覆盖 1 个，19 个有设备热点，14 个有图机会。14 个有人工参考的正例里，按活动耗时排单节点的 Top-1 / Top-3 命中 8 / 12 个，图区域覆盖目标操作的为 14 / 14 个，机会类别命中 13 / 14 个。单节点与区域粒度不同。6 个反例未报机会。参考项不穷举所有可行优化。唯一进入配对的双 Softmax 因配对测量不稳定而停止，本轮没有推荐补丁。

## 从图机会生成代码

`--generation graph` 为默认策略，同时评估已有规则和图引导改写。`--generation local` 仅使用通用生成，`--generation rules` 仅保留已有规则。模型权限由 `--mode`、`--model-proposal`、`--assist-inputs` 分别控制。默认模型调用数为零。

```powershell
$job = uv run --no-sync kernelagent optimize start examples/source/projection.py --generation local --max-candidates 2 --pair-budget 36 | ConvertFrom-Json
$id = $job.job.run_id
uv run --no-sync kernelagent optimize status $id
# 完成后导出到新文件。只有获推荐的任务才在 ZIP 根目录提供 candidate.py 和 patch.diff
uv run --no-sync kernelagent optimize status $id --export "$id.zip"
uv run --no-sync kernelagent optimize verify "$id.zip"
uv run --no-sync python benchmarks/evaluate_generation.py results/generation
uv run --no-sync python benchmarks/evaluate_generation.py results/generation --replay
```

本地生成将可见场景的 ATen 调用、依赖边与入口 AST 对齐。仅对可绑定的直线表达式尝试纯计算复用、重复精度转换复用和二维矩阵乘加合并。复用保留首次舍入。矩阵乘加要求操作数同设备、同浮点类型、连续且偏置广播不扩大输出，激活留在原处。共享输出、动态分支、不能可靠映射的 helper 内部和没有可归因工作的区域会跳过。普通字节估算、Kernel 数和 Profiler 耗时均不作为加速结论。

每次尝试从原文件开始。按可见图机会排名调度，用 AST 指纹去重。授权混合生成时，Planner 可以调整本地顺序。若候选和配对预算只够再试一个候选，尚未尝试的首个模型提案优先。配对不足或测量不稳定时仍会停止。提案最多两次，包含可见依赖、外部消费者、返回与存储约束及活动摘要。结构化请求载荷上限 32 KiB，超限停止该请求。AST 检查无法提供安全沙箱，仅在信任源码和模型服务时授权。

整数与布尔张量必须精确相等，有限浮点与复数张量按输入规格的容差比较。输出须保持容器类型、字典键及插入顺序、形状、设备、类型、步幅、存储偏移和别名关系。候选不得修改输入或消耗随机状态。

恢复时从冻结源码、输入、Profile 与计划重新推导候选目录，核对后才继续选择和执行。契约 3 开始执行上述精确比较和字典顺序检查。恢复契约 2 的搜索时会复查要复用的成功校验。离线 verify 只核对归档内部的一致性，不会重新执行张量计算，旧归档的通过记录无法证明符合新数值契约。

### 可选的 Inductor 执行方案

默认 `--backend eager` 不探测编译器。Windows x64、Python 3.12 和 PyTorch 2.11.0+cu128 可选装第三方 [triton-windows 3.6.0.post26](https://pypi.org/project/triton-windows/3.6.0.post26/)。下面在新 PowerShell 会话中把编译依赖和缓存放在独立短路径，沿用已安装的 Eager 环境。也可以在新的 uv 环境同步上述依赖时加 `--extra compiler`。本机 MinGW 长路径编译失败时可显式选择包内 TinyCC。

```powershell
$dir = Join-Path $env:TEMP 'ka-compiler'
uv pip install --target "$dir/lib" --index-url https://pypi.org/simple --only-binary :all: triton-windows==3.6.0.post26
$env:PYTHONPATH = "$dir/lib"
$env:CC = "$dir/lib/triton/runtime/tcc/tcc.exe"
$env:TORCHINDUCTOR_CACHE_DIR = "$dir/ic"
$env:TRITON_CACHE_DIR = "$dir/tc"
$env:TORCHINDUCTOR_COMPILE_THREADS = '1'
uv run --no-sync kernelagent optimize probe
$job = uv run --no-sync kernelagent optimize start examples/source/competing_softmax.py --backend auto --expected-calls 100000 --compile-budget 1 --max-candidates 2 | ConvertFrom-Json
$id = $job.job.run_id
uv run --no-sync kernelagent optimize status $id
# 等待 finished。可在工作台按同一 ID 查看，或在中断后运行 optimize resume $id
uv run --no-sync kernelagent optimize status $id --export "$id.zip"
uv run --no-sync kernelagent optimize verify "$id.zip"
# 仅当 ZIP 含 deployment.json 且信任其中的源码时执行
uv run --no-sync kernelagent optimize rebuild "$id.zip"
```

`auto` 根据可见活动选择图生成、完整入口编译与已有源码候选。单次调用或未观察到多 kernel 链时跳过编译候选。`inductor` 只考虑 Inductor，`triton` 只尝试图生成。参照均为原始 Eager，默认进入 feedback，也可选 staged。需要自动输入或独立的 visible、selection、final 合成输入。模型授权不变，编译搜索中的模型提案只在 auto 中作为 Eager 候选参与。编译预算限制逻辑方案数，默认 1，设 0 禁止探测及编译。每个方案仍占候选名额。能力探测至多一次，各形状验证和恢复重建单列成本，无硬超时。

契约 9 在 Visible 分析后才进行必要的编译探测。使用 [torch.compile](https://docs.pytorch.org/docs/2.11/generated/torch.compile.html) 的 Inductor 默认模式、完整图和静态形状。正式计时为无追踪整段入口的 A/A 与交替 A/B，含调用分派与输出整理。分派改变、漂移、数值不符或独立验证失败均不推荐。契约 6–8 归档按原覆盖范围核验，契约 8 仍可续跑。已封存的重建语义错误持续否决该候选，之前提交的配对计入预算，不能用于推荐。

冻结时按整组参数摘要为 Visible、Selection、Final 预留独立样本。每场景逐个改变最多 8 个可变张量，每个位置最多尝试 8 种确定性取值。标量与固定单值索引不占名额。查看 `plan.json` 的 `alternates` 和各阶段检查中的 `witnesses`。覆盖不全、无法产生独立样本或无法区分输出时，记录证据不足并停止推荐。有限测试不能证明任意输入等价。

已初始化进程按每个特化估算 `N × Eager 稳态` 与 `包装 + 同步首次调用 + (N−1) × 编译稳态`。稳态取配对中位数，Eager 假设已热。持平次数取总成本首次不高于 Eager 的整数次数，严格获益要求更低。仅在可靠加速时估算，缺少 N 时只给条件式建议。预热、追踪、探测、搜索及断点重建开销单列。

编译胜者通过 Final 后另启新进程，不预探测。模型导入、CUDA 初始化和输入生成在计时外，编译器首次初始化计入包装或首调。每个 Visible 和 Selection 特化分别同步测一次首调和一批 99 次后续调用，Eager 同口径，编译包装只计一次。`process.json` 记录主机墙钟、显式缓存目录初态及实际 FX 命中。按各场景等次数、后续平均耗时不变估算总成本。缓存未知或新进程收益未确认时，建议仅适用于已初始化且已摊销的环境。新进程不保证空缓存。更换输入、环境或缓存应重新测量。

新部署测量抽查计时序列第 1、2、50、100 次输出，后续批次每侧最多保留 3 个抽样输出。全部场景计时结束后，每个场景再连续验证 100 次，单列最大误差与耗时，不计入摊销。抽样之外只发生一次的瞬态错误可能漏检。

部署子进程直接读取试验候选。输出错误、输入修改、执行路径异常、超时、损坏或缺失的回复均否决推荐，不再改选。只有明确未能使用 CUDA 的环境限制允许保留已初始化条件式建议。失败记录留在 `process.json` 和 `trials/`。核验通过后逐文件发布根目录的 `deployment.json`、`candidate.py` 和 `patch.diff`，源码未变时 diff 为空。以最后写入的 `summary.json` 且 `recommended=true` 为准。中断后续跑会清理未提交的推荐文件。离线 verify 只复算证据一致性。rebuild 会执行可信源码并逐场景核对实际输入内容与布局。probe 和 rebuild 的标准输出为单份 JSON，失败时退出码非零。

固定消融使用上方生成评测的 12 份 graph 归档，预先锁定首份候选，空缺时仅比较原始 Eager 和编译版。真实 RMSNorm 用已有采集输入。每轮独立进程分组，轮换任务和对照顺序。A/B 为原始及改写 Eager，C/D 为相应编译版。原始配对与首次成本在各场景 result.json 中。加 `--replay` 可离线复算。

```powershell
0..2 | ForEach-Object { uv run --no-sync python benchmarks/evaluate_backend.py results/generation results/arms $_ }
uv run --no-sync python benchmarks/evaluate_backend.py results/generation results/arms --replay
```

新实验使用空输出目录。固定消融 v2 预先绑定三轮共 18 个分组的身份和环境，每侧预热 48 次，每块 32 次，21 个样本，3 轮配对。离线复算检查完整覆盖、顺序、分派及原始配对。旧消融缺少事前分组身份和逐侧分派，只能核对已有字段。摘要能发现内部矛盾，无法证明采集来源。

### 可见反馈搜索

默认 `--search static` 沿用逐候选完整测量。自动输入或含 visible、selection、final 的三组独立合成输入可选以下协议。捕获输入及封存补丁回放仍使用 static。

- `--search staged` 按原顺序搜索，只先测 visible。通过者预留 selection 配对，搜索封存后本地筛选，按两场景最差加速比选优。未用预留退回余额，不能重新开启搜索。final 仅验证胜者一次，失败就保留原实现。
- `--search feedback` 在相同分阶段协议上，根据可见错误、回退和噪声改变后续选择。两个直接依赖入口输入且源码范围分离的重复计算区域可以组合。每次都从原文件构造，和原实现配对。测量漂移停止搜索并阻止推荐。可加 `--execution-feedback` 在收益不确定且还能继续时额外追踪一次，和计时分开。仅在另加 `--model-proposal` 时允许模型生成，最多两次。模型只获取可见证据，最近两轮反馈用于修订。

```powershell
New-Item -ItemType Directory -Force results | Out-Null
@'
import torch
def compute(x):
    a = x + x.relu() * x.relu()
    b = x.abs() + x.abs()
    return a - b
'@ | Set-Content -Encoding ascii results/repeats.py
$job = uv run --no-sync kernelagent optimize start results/repeats.py --search feedback --execution-feedback --max-candidates 2 --pair-budget 36 | ConvertFrom-Json
$id = $job.job.run_id
uv run --no-sync kernelagent optimize status $id
# 仅中断后运行
uv run --no-sync kernelagent optimize resume $id
# 完成后查看搜索历程、导出并离线复算
uv run --no-sync kernelagent optimize status $id --export "results/$id.zip"
uv run --no-sync kernelagent optimize verify "results/$id.zip"
```

工作台在「优化源码」选择搜索协议。结果页和 `status` 共用搜索历程。分阶段契约 5 会参考较早的 Visible 记录，优先扩展已测得收益的独立区域，降低同一区域已失败方向的优先级。契约 4 按原策略恢复和复算。`trials/NN/attempt.json` 记录可见试验，`feedback.json` 绑定候选 AST、诊断与计时，下一轮 `choice.json` 引用事实 ID。`freeze.json` 封存入围名单、决策与预留，`screen.json` 保存本地筛选。Selection 和 Final 不回流到搜索。

可选的 `trace.json` 只采集 Visible。新追踪记录三次调用的签名，相同序列只存一份。序列变化时保留分次证据，停用该侧的执行签名比较。在线、续跑、离线复算都先核对源码行、输入摘要、调用次数和设备活动，再使用反馈。旧追踪未保存逐次签名，只能交叉核对已有字段。核验检查证据内部一致性，不能认证采集机器或证明实验真实发生。相同签名也不能证明数值或性能相同。

运行 `uv run --no-sync python benchmarks/evaluate_feedback.py results/feedback` 使用新目录完成 8 例 × 3 种协议 × 3 次轮换顺序的独立进程实验。每次重复单独启动进程，不调用模型。`schedule.json` 预先绑定顺序和唯一运行 ID。加 `--replay` 可离线复核 ZIP，列出缺失项并核对已有汇总。条件加速比只统计获推荐任务，全组几何平均按共同完成任务计算，未推荐计 1×。配对成本来自包内记录。墙钟和峰值显存是按运行 ID 关联的旁路观测，不能从 ZIP 复算。墙钟包含输入、采集、搜索与报告，不含 Python 启动和导出。旧批次无法证明成本与重复顺序的绑定。固定计时和模拟模型只用于机制测试。

独立计时研究使用 `optimize timing-study <spec.json> --output-dir <新目录>`。在原研究配置中指定 `"quality_version": 1`，各原协议沿用其归档块大小，两组均启用正式质量门槛。可用 `additional` 列出额外案例名，并像 `main`、`positive` 一样提供 `bundle` 和 `candidate`。只按主案例可见基线的 A/A 阈值从预设块大小中选择，随后冻结，轮换执行。相同实现负对照沿用主案例输入。研究结果不会改写生产计时配置。

评测保存三种本地策略的独立运行，原实现是每对 A/B 的同步对照。每任务至多两次尝试，测量不稳定时停止。20 个任务包含 18 个自动接入、1 个显式非连续输入和 1 个 [Transformers 4.57.6 官方 LlamaRMSNorm 回放](portfolio/source-rmsnorm/evidence.zip)。后者将 self 展开为权重和 epsilon，原函数与适配版的误差、上游路径及哈希见捕获记录。它使用已有规则和两个真实场景，没有独立 Final。查看 metrics.json、每项 ZIP 与独立的可见追踪。时间、显存旁路统计来自评测进程，ZIP 复算检查试验记录的一致性。不同策略的单次运行可能受噪声影响。

### 从可见计算图生成 Triton

沿用上面的可选编译环境。在仓库根目录执行以下命令。任务在后台运行，用 `status` 或工作台的运行记录查看。

```powershell
@'
import torch
def boost(x):
    return (x.sigmoid() * x + x) * 0.5
'@ | Set-Content -Encoding ascii "$env:TEMP/boost.py"
$job = uv run --no-sync kernelagent optimize start "$env:TEMP/boost.py" --backend triton --max-candidates 1 --expected-calls 100000 | ConvertFrom-Json
$id = $job.job.run_id
uv run --no-sync kernelagent optimize status $id
# finished 后导出
uv run --no-sync kernelagent optimize status $id --export "results/$id.zip"
uv run --no-sync kernelagent optimize verify "results/$id.zip"
```

融合生成器使用完整的 Visible Graph V2 和实测 GPU 活动。对单一入口、同形状连续 CUDA FP16/FP32 张量、单一新张量返回值，按依赖顺序生成加减乘除、取负、绝对值、ReLU、sigmoid、SiLU、exp 和显式精度转换的组合。用 FP32 算术，每个半精度节点结果舍入回 FP16，禁止乘加收缩。初始每块 256 个元素，尾块掩码，按调用时形状分配输出。纯逐元素程序要求等形。动态分支、随机或原地操作、非连续输入和矩阵运算不在生成范围内。

### 从同一张图生成行归约

从契约 16 起支持连续 CUDA FP16/FP32 矩阵上的单个末轴 `sum` 或 `mean`，要求 `keepdim=True`。输入可包含多个 `[B,N]`、行值 `[B,1]`、特征 `[N]` 或 `[1,N]` 和源码中的标量常量。输出为新分配的 `[B,N]` 或 `[B,1]`。根据 ATen 依赖传播广播方向，可组合平方、rsqrt、sqrt、reciprocal 和上述逐元素运算。每行一个 program，固定 4 warps，BLOCK 为覆盖实际列数的最小 2 次幂，宽度 1–4096。归约前重新屏蔽无效列，FP32 累加，mean 除以实际列数。契约 17 的生成器按 `dtype=` 先转换每个有效元素，再以 FP32 累加，按结果类型舍入。逐元素 FP16 节点也分别舍入。归约顺序变化可能在半精度边界放大误差，仍须通过原数值门槛。契约 16 的旧证据按原算法复算，不应据此采用旧版显式半精度归约。

输入角色和 dtype 从 Visible 冻结。运行时按每个场景实际行数与宽度分派并核对二进制。多个矩阵在 Visible 只有一行或一列时，固定该单例轴，不向其他尺寸推断有歧义的角色。暂不支持跨行、相互独立或三次以上的归约、带索引的 max、未展开的模块依赖和动态标量参数。自动推断不支持的表达式可用 `--inputs` 指定三组场景。

`--rows` 使用 [Transformers 4.57.6 的 LlamaRMSNorm.forward](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/llama/modeling_llama.py#L53)（Apache-2.0），将权重提为参数，固定默认 epsilon 为 1e-6。使用合成张量，测量完整算子入口。另有六个不同计算或布局组合和一个跨行负例。三组各 8 项，最多 24 次真实请求，预检计入原组。每项最多两候选、两编译方案、36 个配对，预计每场景调用 10 万次。本组采用 128 次预热、21 个样本、每样本 64 次调用、三轮 A/A 和交替 A/B。预热后同步。同一流的 CUDA Events 夹住完整入口调用块，结束事件同步后将毫秒数除以 64。区间可包含主机提交间隙。单核活动、编译、首次调用和搜索墙钟分开记录。

契约 18 沿 Graph V2 的实际依赖支持最多两次串联末轴归约。第二次必须读取依赖第一次的矩阵值。显式稳定 Softmax 依次执行 `amax → sub → exp → sum → div`，最大值用负无穷屏蔽越界列，求和前再次屏蔽为零。保持源码的转换和舍入顺序，不自动平移未减最大值的表达式。仅验证有限输入和有限输出，NaN、全负无穷行、零分母等不在适用范围。标准库 Softmax 单独对照。

`--dual` 固定 10 项 × Local / Planner / Feedback，沿用每项预算，最多 30 次真实请求。九项为合成数据。Decode 从 [SmolLM2 冻结层输入](portfolio/source-eager-attention/evidence.zip) 恢复 [Transformers 4.57.6 eager_attention_forward 第 189 行](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/llama/modeling_llama.py#L189)（Apache-2.0）前的已掩码 logits。先核对 FP32 Softmax 转回 FP16 与归档权重完全相等，再按头将 9×129 切成三个互不重叠的 3×129 分区。只测归一化片段，三组来自同一条消息。压缩数值只在本地证据里，模型只见公开布局、源码和执行事实。

计时对照用四个冻结负载各跑正反序。仅用正序选择，限制在最低配对墙钟的 1.5 倍内，依次优先可分辨数、稳定数、较低相对噪声和较少时间。可分辨要求稳定且阈值低于两侧延迟。反序只作独立复测。已有本地 `kb1` 和 `kaf` 归档时可运行 `uv run --no-sync python -m benchmarks.row_protocol results/protocol.json --collect results`，去掉 `--collect results` 只复算。历史无轮次标识的协议仅接受已知冻结序列。校验能发现证据矛盾，不能证明采集来源真实。

双归约实验以 128 次预热、21 个样本、每块 16 次调用、三轮配对计时。每块记录同一流的事件间隔、主机提交到结束事件入队、等待结束事件同步并读取时间后的墙钟，均折算每次调用。普通入口含分派和输出分配，事件间隔可能含提交空隙。三个时间范围重叠，不相加。Profiler 单独确认活动。Graph 诊断限可信纯函数、固定形状和地址，输出仅在下次重放前有效。`graph` 不含输入复制，`graph_copy` 包含原位刷新。只在相同模式内比较，捕获成本另列。图结果、冷缓存和缓存复用诊断都不能替代 Final。

```powershell
# 新建实验会按 .env 配置调用模型。预检计入原组
uv run --no-sync --env-file .env python -m benchmarks.evaluate_agent results/dual --dual --first
uv run --no-sync --env-file .env python -m benchmarks.evaluate_agent results/dual --dual --live --cache-check
uv run --no-sync python -m benchmarks.device_control results/dual/softmax-0-local.zip results/control.json --native --collect
# 离线复算
uv run --no-sync python -m benchmarks.evaluate_agent results/dual --dual --replay --cache-check
uv run --no-sync python -m benchmarks.device_control results/dual/softmax-0-local.zip results/control.json --native
```

```powershell
# 在上述编译环境中。前两条允许使用配置的模型，最后一条只读
uv run --no-sync --env-file .env python -m benchmarks.evaluate_agent results/row-study --rows --first
uv run --no-sync --env-file .env python -m benchmarks.evaluate_agent results/row-study --rows --live
uv run --no-sync python -m benchmarks.evaluate_agent results/row-study --rows --replay
```

`control.json` 独立测量 Llama Visible 的三个后端配对。`deployment.json` 仅在生成候选通过检查后对已检查的形状做新进程诊断，不使用 Final，也不改变推荐。本机 RTX 4060 Laptop 的契约 17 实验中，21/24 项生成行归约，17 项通过 Visible 数值与执行检查，3 项加权 FP16 超差，1 项未确认 GPU 活动。16 项在 Visible、1 项在 Selection 因计时不稳定停止。独立对照中 Llama Visible 的 Eager / Triton 配对中位比为 2.492×，不构成部署结论。三组均未推荐，8 次真实模型决策均与默认动作一致。

`auto` 分别记录 Inductor 探测和直接 Triton 可用性。单个实现编译失败时仍可在剩余预算内尝试其他合法方案，测量不稳定则停止。生成器 v2 隔离入口名、参数名与内部名称。恢复与部署按场景核对实际启动的 Triton 二进制摘要。旧归档沿用原生成器与验证范围。

代码由确定性生成器产生，无需模型。准备检查记录 JIT 缓存、编译产物哈希和独立追踪的同名 GPU 活动。正式测量检查分派次数与二进制身份。成本中的包装时间已包含 JIT。只有通过独立验收的实现才在归档根目录提供 `candidate.py` 和 `deployment.json`。用 `optimize rebuild` 在匹配环境中重建可信的推荐包。离线 `verify` 从冻结图复算生成代码和判定，不运行用户源码。

```powershell
# 选用尚不存在的目录
uv run --no-sync python -m benchmarks.evaluate_triton results/triton-study
uv run --no-sync python -m benchmarks.evaluate_triton results/triton-study --replay
# 小型复验，使用 gate、amber 和 FP16 的 zip
uv run --no-sync python -m benchmarks.evaluate_triton results/triton-audit --audit
uv run --no-sync python -m benchmarks.evaluate_triton results/triton-audit --audit --replay
```

固定 4 个开发正例、5 个泛化正例与 4 个反例。每例独立进程，最多一个候选、18 对测量。每份 ZIP 可独立核验。`control.json` 另存公开 gate 的三组同输入直接对照样本，回放重算 A/A 门槛和配对判定。此诊断不参与候选选择。相对 Eager 的推荐只适用于对应负载及调用成本假设。

直接对照 v2 依据冻结计划和后端准备结果核对预期组。每次测量绑定左右实现、调用次数、输入、顺序与原始样本。Inductor 记录生成代码摘要，Triton 记录 JIT 产物摘要。缺组或身份不符时拒绝复算。旧对照只展示历史比值，缺少双侧执行身份。离线检查能发现记录之间的矛盾，无法证明采集机器可信。

### 按 Visible 证据修订一次 Triton 配置

沿用上面的编译环境和 `boost.py`。普通任务默认本地执行。CLI 与工作台新建的 triton 和 auto 任务统一使用契约 17，省略 `--kernel-search` 等同于 `single`。以下 BLOCK 修订仅适用于逐元素程序，行归约始终按宽度调度。仅 triton 支持另选计时预校准。旧任务按原计划恢复和复算。新任务记录当前进程复用的准备、调用和验证阶段，即使总搜索时间未知，仍核对当前进程新增的串行开销。

```powershell
$job = uv run --no-sync kernelagent optimize start "$env:TEMP/boost.py" --backend triton --kernel-search feedback --expected-calls 100000 | ConvertFrom-Json
$id = $job.job.run_id
uv run --no-sync kernelagent optimize status $id
# 使用新目录。再次运行可跳过已核验的整项任务
uv run --no-sync python -m benchmarks.evaluate_schedule results/schedule --adaptive
uv run --no-sync python -m benchmarks.evaluate_schedule results/schedule --adaptive --replay
```

- `feedback` 仅在首轮 Visible 测量可信、预计调用次数已知、较快一侧的延迟上界超过 A/A 门槛且可能覆盖首轮准备和配对成本时考虑修订。只有网格程序数少于设备 SM 数，且改成 128 能增加程序数时才试一次。该条件无法证明实际占用率或提速。`fixed` 仅供实验对照，第二版为 512。历史契约 12 按原策略复算。
- 三轮时每场景 9 对。默认编译上限为单轮 1 个、修订 2 个。两候选修订默认 45 对，包括两版 Visible、预留的 Selection 和一次 Visible 直接对照。显式上限优先，预算不足可提前停止。两版均过筛时，修订版还须在直接比较中获胜才能取代首版。冻结后只做一次 Final，失败不重选。
- 可选 `--calibrate` 仅用 Visible 原始 Eager 做 A/A。先测原计时批量，质量不稳定或噪声门槛不低于中位延迟时再试 64，重复批量只测一次。每档两对，每侧最多 9 个样本，最多额外 4 对，单列配对墙钟。首个合格批量冻结给所有正式测量，都失败则停止。`block_size` 表示每个计时区间内的调用数，独立于 Triton BLOCK。
- 搜索墙钟从搜索入口到赢家冻结，包含校准和准备，JIT 不重复计入。Final 与新进程部署另计。新契约仅在缓存状态明确且预计部署有收益时估算含搜索的回本次数，假设各场景调用等量。中断导致总搜索时间未知时不补估。回放的 `known_search_ms` 仅汇总已知项，任一未知则 `search_ms` 为 null。`process_ms` 只累计各包最后进程的记录。
- `--adaptive` 按冻结顺序串行轮换 5 个合成负载 × 3 次独立进程 × 单轮、预校准单轮、反馈三组。前两组各限 1 个方案和 18 对正式测量，反馈组限 2 个方案和 45 对。A/A 稳定性取正式首轮 Visible 基线，`stable` 要求候选所有已测场景稳定。未推荐计 1×，推荐取两场景较小配对加速比。省略该选项使用含 fixed 的 33 项消融，`--reference` 可另测 gate 后端对照。

离线核验支持已发布的作品集和正式图契约。早期开发批次 `g2b/base1`、`g2b/suite1` 的热点与机会字段早于正式图格式，不能按正式候选目录重建。保留原始记录，不纳入可复算案例。

### 授权模型选择实验

仅对可发送的源码使用 `--agent`。在已有编译环境中，`planner` 允许一次初始选择，`feedback` 再允许一次基于 Visible 实测的选择。没有合法候选时不请求模型。它与本地 `--kernel-search feedback` 调度相互独立，不同时开启输入辅助、源码提案或其他模型模式。

```powershell
uv run --no-sync --env-file .env kernelagent optimize start "$env:TEMP/boost.py" --backend auto --agent feedback --kernel-search feedback --expected-calls 100000 --max-candidates 2 --compile-budget 2 --pair-budget 45
# 新目录先跑一个真实任务。确认结构化响应可用后再继续
uv run --no-sync --env-file .env python -m benchmarks.evaluate_agent results/agent-study --first
uv run --no-sync --env-file .env python -m benchmarks.evaluate_agent results/agent-study --live
uv run --no-sync python -m benchmarks.evaluate_agent results/agent-study --replay
```

模型只能从程序列出的候选或停止中选择，引用可见热点和上次实验事实。停止只结束探索，已有候选仍须本地筛选、Final 与部署验收。模型请求发生在计时区间外，耗时计入搜索。归档中的 `summary.json` 记录 `agent_decisions`、默认动作、采用的动作及回退原因。中断未确认的调用不自动重发。离线验证重建请求摘要与行动约束，无法认证远端服务身份。

从契约 15 起，在存在路线选择、短调用周期、网格不足或可继续验证的 Visible 结果时请求模型。普通单路径交给本地执行，跳过原因见 `agent_skips`。反馈只评价已测的配对延迟。启动次数由追踪记录，显存读写减少仍是假设。编译分派计数符合计划且首次 GPU 追踪为空时仅复查一次，`empty_trace_ms` 记录首次空追踪耗时，两次都计入准备成本。仍未确认则否决。历史契约 14 按原请求与判定复算。

省略 `--rows` 时评测固定 9 个负载，chain、reuse 和 4,099 元素的小网格各重复一次。每组 12 个任务，共 36 次串行运行。每任务最多 2 个候选、2 个编译方案、45 对测量，含可能的修订直接对照。预热 128 次，21 个样本，每样本 16 次完整入口调用，沿用 3 轮 A/A、交替 A/B 和原稳定性门槛。预检计入原组，整批最多 36 次请求。服务不可用时用 `--local` 补齐本地组。保留每项 ZIP、`suite.json` 和全组完成后的 `metrics.json`，`--replay` 重算并核对，不调用模型或执行候选。

- `counts` 分开记录验证、采用、实测和提前停止。采用要求执行记录对应模型选择，停止要求 Visible 搜索封存。两场景均通过才计入完整正确，稳定率按各场景实际计时数报告。
- `cohorts.all` 包含回退与跳过，未推荐计 1×，推荐取两场景最小配对加速比。匹配组核对输入、环境、预算、候选源码与调度配置。按行动划分的子集可跨轮重叠。
- `comparison` 给出相对 Local 的观测差。只有同一前缀的 Local 实际尝试过默认项时才标记 `aligned_change`。路径变化也可能来自测量波动。配对墙钟包含预热与同步，模型等待已计入搜索时间，中断后总时长未知的记录不参与均值。部署按同缓存条件单独估算。

### 手写 Triton 可行性对照

在仓库根目录用 Python 3.12 和已有 NVIDIA 环境运行。可选依赖使用锁定的 triton-windows。

```powershell
uv run --locked --extra cuda --extra compiler python -m benchmarks.triton_reference results/triton.json
uv run --no-sync kernelagent optimize verify portfolio/compiled-chain/evidence.zip
```

人工参考核只处理同设备、同形状、连续的 CUDA FP32 或 FP16 向量。FP32 计算 `sigmoid(x) * x + residual` 后转回原 dtype。三组两两对照各自执行 A/A 和交替 A/B。报告区分缓存状态、JIT 或缓存查询、首次同步调用与预热后 CUDA Events。按每组的质量和判定读取结果，不能跨组拼接基线。该参考核不参与自动推荐。

## 代码组织

`cli` 和 `workbench` 提交任务，`agent` 编排搜索，`analysis` 分析源码和执行图，`optimization` 构造候选。`runtime` 管理执行、编译和验证，`benchmarking` 负责测量与成本。`evidence` 通过共享决策函数离线核验和归档。`capture`、`studies` 分别承载采集与研究命令。研究评测在 `benchmarks/`，自动回归运行 `uv run --no-sync python -m unittest discover -s tests`。

## Agent 如何做决定

1. PyTorch Profiler 将实际 ATen 活动关联到源码。每次从原文件生成一处改写，用 `--max-candidates` 和 `--pair-budget` 限制尝试与测量。
2. 专家模式可显式启用 `--model-proposal --holdout held_out`。模型接收源码、可见输入摘要和热点，无本地候选时，失败后最多修订一次。隐藏场景留在本地参与验收。候选限定为入口内的 PyTorch 改写。
3. 先核对结构、shape、dtype、布局、数值和输入变更。通过后用无追踪 CUDA Events 测量预热后的完整入口。块采样按调用次数均摊，分别做同实现 A/A 和交替顺序 A/B。全部场景通过收益门槛才推荐。
4. 计划任务由 LangGraph 和 SQLite 记录待执行动作与检查点。Planner 和 Reviewer 只能在合法动作内选择。程序核对证据、预算和最终判定。`rules` 模式无需模型。

使用兼容 API 时，在本地 `.env` 配置 `KERNELAGENT_BASE_URL`、`KERNELAGENT_API_KEY`、`KERNELAGENT_PLANNER_MODEL` 和 `KERNELAGENT_REVIEWER_MODEL`，建议使用 HTTPS。运行 `uv run --no-sync --env-file .env kernelagent workbench`。仅向获准接收源码的服务发送提案。

## 判断当前测量能否支持推荐

新任务的 `optimize status`、工作台结果页和 `summary.json` 共用同一结论。展开“测量质量与归因”，可按候选和场景查看 `quality.issues`。历史归档按原协议核验，旧 Profiler 范围不能补算成新口径。

- `profile.json` 与模型 `survey.json` 使用 Kineto CPU 标注范围。按线程包含关系和启动相关 ID 关联设备活动，`activity_ids` 索引同一 trace 的 `activities`。CPU 总时间含子调用，self 扣除子区间。CUDA 标注和 Runtime API 不计为 kernel。设备累计活动含 kernel、复制和置零，按追踪调用总数累计。阶段占比只比较同一 trace 中的子集。嵌套范围不能相加，多流重叠时累计活动可能大于首尾跨度。无法关联时显示空值或限制原因。
- 正式计时使用当前流上无追踪的 CUDA Events，块耗时除以调用次数。预热、输入恢复和 Decode 缓存准备在区间外。主机提交包含入队和事件记录，同步墙钟还含等待。任务墙钟另含初始化、检查、调度等。可用 `uv run --no-sync kernelagent optimize profile-timing <解包目录> --output-dir results/trace` 分别观察。不同采样范围不能直接相减推算调度开销。
- 先保留原 A/A 最大绝对差的两倍作为经验门槛，A/B 中位差须跨过门槛且各轮同向。新增质量检查只比较同一实现。每侧至少 5 个样本，比较首尾各三分之一窗口（至少 3 个）、A/A 两侧，以及同实现至少 4 批时首尾批次中位数窗口（至少 2 批）。高低比超过 1.5 且差值超过两侧较大 MAD 的 3 倍时标为漂移。双门槛用于识别幅度大且高于局部散布的变化。单个超过中位数 3 倍的尖峰单列，所有样本保留。小样本、预热过渡或中段短暂变化可能难以区分。这些阈值没有统计显著性保证。
- 样本不足或漂移阻止推荐，源码搜索停止后续候选，配对 Agent 排除该对照的补测。质量合格但收益不明确时，仍可按原预算补测。规则模式无需联网。

### SmolLM2 单层 Decode 预校准

在下文下载权重后，设置 `$model` 为包含固定模型文件的目录。以下步骤仅替换第 6 层输入 RMSNorm，保持 SDPA。首次运行会创建新目录，恢复时只重复 run 命令。

```powershell
$study = "results/study-$([guid]::NewGuid().ToString('N'))"
uv run --no-sync python -m kernelagent.studies.model_transfer survey $model --output "$study.json"
uv run --no-sync python -m kernelagent.studies.model_transfer plan "$study.json" $study --decode-only --calibrate
uv run --no-sync python -m kernelagent.studies.model_transfer run $model $study
uv run --no-sync python -m kernelagent.studies.model_transfer verify $study
```

省略 `--calibrate` 使用完整配对调度。新诊断从缓存长度区分 Prefill 和 Decode。固定 token 与 greedy 独立重建缓存。新 logits 记录非有限计数与逐元素最大容差余量 `max(abs(actual-expected)-atol-rtol*abs(expected))`，应不大于零。旧包只有保存的通过标志和最大绝对误差，离线不能重做逐元素比较。

新计划请重新执行 `survey`。v3 在原模型上预先确定输入，按角色封存模型与 tokenizer 资产、prompt、生成方式、实际 token、左填充、mask 和固定 Decode 序列的联合指纹。主输入、独立留出与实验后复核的有效 token 序列必须两两不同。单 token 和域外长度用例可以复用主输入来源。额外生成和数值取证均在正式计时外进行。

`verify` 显示验证版本、是否已核对输入承诺及数值证据级别。v1 和 v2 仍可复算，缺少事前输入承诺。v2 可检查 FP16 范围与误差余量的数学关系，v3 还会按 FP32 精度复核两个极值位置的参考值与候选值。离线检查不能重建完整 logits 或证明模型实际执行，需重新运行才能确认。SHA-256 清单可检查文件一致性，无法鉴别整包连同计划和哈希一起重写的情形。

Windows 下若临时目录包含非 ASCII 字符，Kineto 会在当前可写工作目录下使用独立的相对路径导出，读取后自动清理。源码和输出目录可含中文，无需修改系统 TEMP。

预校准在每个进程正式测量前单独预算 2 对基线 A/A，每对另测 9 次同输入局部基线。漂移最多重校一次，共不超过 4 对。硬件快照位于校准前后，仅作辅助。对这处假设无重叠、其余路径不变的单层替换，用局部最大样本 L 作偏保守的条件式可消除时间，历史同补丁加速比 S 给出预计减时 L × (1 − 1/S)。经验门槛超过 4L 才因分辨能力停止，留出倍数余量。这个筛查不适用于跨区域融合、仅有活动占比或未知执行边界。继续探索与停止都不改变原始样本。查看 `summary.json` 的 `pilot`、`stop_reason` 和 `unexecuted_pairs`，或在工作台“结果与证据”输入相对于 results 的实验目录。

离线复核正式历史样例时，不需要模型权重。replay 的反事实决策只读取各进程当时已完成的局部基线与前两对整段基线，潜在节省不能当作实测收益。

```powershell
$old = "results/replay-$([guid]::NewGuid().ToString('N'))"
Expand-Archive portfolio/model-transfer/evidence.zip $old
uv run --no-sync python -m kernelagent.studies.model_transfer replay $old
```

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
uv run --no-sync kernelagent evidence verify portfolio/attention
uv run --no-sync kernelagent compare examples/results/softmax-torch-builtin.json examples/results/softmax-torch-eager.json
uv run --no-sync python -m unittest discover -s tests
```

[作品集与复算命令](portfolio/README.md) 包含源码 ZIP 核验、独立复测、真实输入采集和历史研究入口。使用 `kernelagent --help` 查看 `bench`、`compare`、`pair`、`experiment`、`task` 等命令。`profile` 采集需要 Nsight Systems，`import-profile` 和 `report` 可离线分析已有记录。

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
uv run --no-sync kernelagent attention capture $model --output-dir results/at2
uv run --no-sync kernelagent attention plan results/at2 --output results/at2/plan.json
```

### 性能实验与贡献约定

- 开始前固定负载、基线、耗时占比、优化假设和停止条件。标明适用布局与域外行为，覆盖留出输入和错误候选。
- 局部与模型阶段分别复测，保留原始样本、环境、计时边界、阈值、采用或保留的依据及最短复跑步骤。
- 研究输出写入 `results/`。仅将有独立展示或复核价值的成果连同一份可信证据放入 `portfolio/`。逻辑测试优先用最小样例，实验过程与使用文档分开维护。
