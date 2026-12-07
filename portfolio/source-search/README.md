# 有预算的源码优化实测

RTX 4060 Laptop、Windows 原生、PyTorch 2.11.0+cu128。浏览器实测 `132f15aa52534de085c7e043fbfdd590` 在同一个入口中发现两处独立的手写 Softmax。每次只改一处。两组 FP32 输入将 `[2048, 4096]` 和 `[1536, 4096]` 分别分给不同参数，使热点顺序随输入变化。[源码](../../examples/source/competing_softmax.py) · [输入规格](../../examples/source/competing_softmax.json)

## 复跑与核验

```powershell
uv run --locked --extra cuda --env-file .env kernalagent optimize start examples/source/competing_softmax.py --entry competing_softmax --inputs examples/source/competing_softmax.json --goal 'For the first trial prioritize primary_large. Compare both sites and select by worst-case measured speedup.' --max-candidates 2 --pair-budget 36
```

输出中的 `run_id` 可传给 `optimize status` 和 `optimize resume`。也可以通过 `uv run --locked --extra ui --extra graph --extra cuda --env-file .env kernalagent workbench` 启动工作台，在 **优化源码** 上传同一份源码和输入规格，填入入口、最多尝试候选 `2`、配对预算 `36`。

PowerShell 中解压 [浏览器实测证据包](evidence.zip) 后，可在仓库外通过安装后的 `kernalagent optimize verify <解压目录>` 复算，或在仓库内用以下命令核验和回放。

```powershell
$evidence = Join-Path $env:TEMP ('ka-search-' + [guid]::NewGuid().ToString('N'))
Expand-Archive portfolio/source-search/evidence.zip $evidence
uv run --locked kernalagent optimize verify $evidence
uv run --locked kernalagent optimize evaluate $evidence --output results/source-search-scripted.json
uv run --locked --env-file .env kernalagent optimize evaluate $evidence --live-models --output results/source-search-api.json
git apply --check --directory=examples/source portfolio/source-search/recommended.patch
```

每个候选需预留 18 个配对才能开始。每个场景包括原实现 A/A 三轮、候选 A/A 三轮和交替 A/B 三轮。正确性失败消耗一次候选尝试，保留未使用的配对额度。任何场景发生性能回退或证据不足都会淘汰候选。已通过候选按「每个场景的配对加速比中位数，取其中最小值」排序。

## 浏览器实测

主控 Qwen3.5-122B-A10B 引用 `primary_large/op-1`，先试 `softmax:L5`。该区域在 `primary_large` 的 Profiler 累计 CUDA 时间为 3082 µs，同一场景的 L9 为 2053 µs。`secondary_large` 中 L9 为 3075 µs，L5 为 2065 µs。首轮通过后，L9 成为唯一未尝试候选，直接进入正确性及测量阶段。DeepSeek-V4-Flash-0731-W8A8 因两处改写排名接近而审查，引用 `performance/softmax:L5/primary_large` 后接受程序结论。

| 顺序 | 候选 | 场景 | 原始 / 候选中位延迟 | A/A 阈值 | 配对加速比中位数 |
|---:|---|---|---:|---:|---:|
| 1 | L5 | `primary_large` | 1763.952 / 1002.149 µs | 7.424 µs | 1.75949× |
| 1 | L5 | `secondary_large` | 1772.085 / 1320.043 µs | 9.376 µs | 1.34116× |
| 2 | L9 | `primary_large` | 1764.560 / 1315.904 µs | 7.840 µs | 1.34095× |
| 2 | L9 | `secondary_large` | 1773.147 / 1008.720 µs | 4.299 µs | 1.75782× |

两处正确性均通过，各场景收益超过各自噪声阈值。本次按最差场景指标选 L5。两处指标差为 0.00021×，排名在独立恢复演示中反转。证据支持两处候选各自相对原实现加速。 [推荐补丁](recommended.patch) · [浏览器截图](workbench.png)

| 成本 | 次数 | 耗时 | Token |
|---|---:|---:|---:|
| CUDA 配对，含预热 | 36 | 30.76 s | — |
| 主控模型 | 1 | 1.09 s | 625 |
| 按需审查模型 | 1 | 0.89 s | 521 |
| 端到端 worker | 1 | 35.28 s | 1146 |

## 冻结证据回放与恢复

三种策略使用同一份证据并执行四种任务。任务分别为中性单候选预算、中性完整预算、`primary_large` 优先单候选预算、`secondary_large` 优先单候选预算。只回放已测配对，新增 CUDA 执行次数为零。优先任务的标签来自该场景的最高配对加速比。

| 策略 | 首选 / 最终命中 | 正确性失败 | 模型调用 | 模型耗时 | Token |
|---|---:|---:|---:|---:|---:|
| 规则排序 | 3/4 · 3/4 | 0 | 0 | 0 s | — |
| 主控排序 | 4/4 · 4/4 | 0 | 4 | 20.29 s | 2480 |
| 主控加按需审查 | 3/4 · 3/4 | 0 | 5 | 17.67 s | 2990 |

真实 API 回放中，主控在 `secondary_large` 优先任务由 L5 改选 L9。自适应模式在中性单候选预算也选了 L9，该用例的严格标签为 L5，当时只有一处可测且跳过审查。按需审查在完整预算任务发生一次，接受原排序，没有提高本组命中数。脚本替身直接采用冻结数据标签，用于复验程序流程与预算，两个有主控的策略均为 4/4。 [真实 API 逐项记录](eval-api.json) · [脚本替身逐项记录](eval-scripted.json)

恢复演示在首次配对提交后、进度入账前退出。浏览器以同一 `run_id` 续跑，首份配对及选候选记录的 SHA-256 保持一致。最终 36 个唯一配对，复用 1 个，剩余预算 0，主控只调用一次。专项测试另外强制首选正确性失败、收益不足和回退，检查下一个候选、最终选择与扣账。 [恢复记录](recovery.json) · [恢复证据包](recovery.zip)
