# RMSNorm 回放计时校准

Windows 原生、Python 3.12、PyTorch `2.11.0+cu128`、RTX 4060 Laptop 8 GB、驱动 `617.71`。六个运行各在独立 worker 中执行。原始源码、候选和输入规格与归档文件逐字节一致，范围为 SmolLM2 第 6 层 FP16 Prefill `[1, 264, 576]` 与单 token Decode `[1, 1, 576]`。容差固定为 `rtol=0.001`、`atol=0.0001`，六次的数值校验均通过。[归档输入与源码](../evidence.zip)

## 复跑与复算

在仓库根目录运行 PowerShell。重新计时只需 `cuda` extra。

```powershell
$inputDir = Join-Path $env:TEMP ('ka-rms-' + [guid]::NewGuid().ToString('N'))
Expand-Archive portfolio/source-rmsnorm/evidence.zip $inputDir
uv run --locked --extra cuda kernalagent optimize start "$inputDir/original.py" --entry llama_rms_norm --inputs "$inputDir/input-spec.json" --max-candidates 1 --pair-budget 18 --mode rules --root results/ca
```

用 `optimize status <run_id> --root results/ca` 等待完成，再启动下一次。逐次报告位于 `results/ca/<run_id>/report.md`。工作台用 `uv run --locked --extra ui --extra cuda kernalagent workbench --root results/ca` 启动，可导出每次运行并查看已发布复测。对自己导出的证据包解压后，将目录传给 `optimize summarize`。汇总会核验运行 ID 唯一、源码、候选、输入、环境及计时参数一致，并复算每次的原始配对。

```powershell
$folder = Join-Path $env:TEMP ('ka-rms-evidence-' + [guid]::NewGuid().ToString('N'))
$bundles = @(61..66 | ForEach-Object {
    $dest = Join-Path $folder $_
    Expand-Archive "portfolio/source-rmsnorm/calibration/$_.zip" $dest
    $dest
})
uv run --locked kernalagent optimize summarize @bundles --output results/rmsnorm-calibration.json
uv run --locked --extra cuda kernalagent optimize profile-timing $inputDir --output-dir results/rmsnorm-timing
```

## 正式计时与独立复测

每次计时调用先预热 20 次并同步当前 CUDA stream。之后采集 40 个样本，每个样本先记录起始 event，再提交连续 16 次完整入口调用，记录结束 event，并等待该 event 完成。样本值是两个 event 的毫秒差除以 16，包含这个 stream 在两 event 之间的等待。每个场景的两种实现分别做 3 个 A/A 配对，再做 3 个交替顺序的 A/B 配对。各轮用样本中位数，A/A 阈值是两种实现 A/A 配对差绝对值最大值的两倍。A/B 需要各轮差为正且差的中位数高于阈值，才判候选更快。[CUDA Event 文档](https://docs.pytorch.org/docs/2.11/generated/torch.cuda.Event.html)

| 运行末两位 | 场景 | 基线 → 候选中位延迟 | 配对差中位数 / A/A 阈值 | 加速比 | 单次判定 |
|---|---|---:|---:|---:|---|
| [61](61.zip) | Prefill | 123.806 → 69.749 µs | 56.258 / 19.832 µs | 1.807× | 候选更快 |
| [61](61.zip) | Decode | 115.546 → 67.556 µs | 45.063 / 24.444 µs | 1.672× | 候选更快 |
| [62](62.zip) | Prefill | 126.457 → 70.496 µs | 57.717 / 19.536 µs | 1.818× | 候选更快 |
| [62](62.zip) | Decode | 113.908 → 64.261 µs | 49.821 / 13.916 µs | 1.775× | 候选更快 |
| [63](63.zip) | Prefill | 129.228 → 73.094 µs | 47.682 / 11.434 µs | 1.683× | 候选更快 |
| [63](63.zip) | Decode | 117.376 → 68.979 µs | 46.396 / 12.906 µs | 1.688× | 候选更快 |
| [64](64.zip) | Prefill | 106.674 → 67.439 µs | 40.641 / 34.704 µs | 1.617× | 候选更快 |
| [64](64.zip) | Decode | 113.444 → 62.329 µs | 51.115 / 10.482 µs | 1.820× | 候选更快 |
| [65](65.zip) | Prefill | 106.648 → 66.745 µs | 39.903 / 18.310 µs | 1.598× | 候选更快 |
| [65](65.zip) | Decode | 106.527 → 69.317 µs | 40.648 / 17.490 µs | 1.643× | 候选更快 |
| [66](66.zip) | Prefill | 115.628 → 70.600 µs | 46.430 / 16.652 µs | 1.662× | 候选更快 |
| [66](66.zip) | Decode | 107.134 → 66.847 µs | 40.287 / 18.298 µs | 1.603× | 候选更快 |

前 3 次用于首次验收，后 3 次用于清理后复验。两阶段使用同一采样和判定方法。本轮两场景都是 **6/6 更快**。历史复测曾出现噪声覆盖收益，说明单独的整段入口收益仍需结合部署负载核对。表中基线与候选的中位数、配对差的中位数和各轮比值的中位数分别计算。[机器可读汇总](summary.json) · [工作台结果](workbench.png)

## 同步墙钟与 Profiler 观测

同步墙钟另外采样 40 个块，从主机开始提交 16 次调用，到当前 stream 同步完成为止，再除以 16。Profiler 对每个实现另采一个 16 次调用的块。CPU 范围覆盖提交，末尾同步在 CPU 范围之外。kernel 栏是这个被 tracing 的块内 CUDA kernel 活动之和。不同采样范围的数值各自解释。[PyTorch Profiler 文档](https://docs.pytorch.org/docs/2.11/profiler.html) · [墙钟原始样本与时间线索引](timing/profile.json)

| 场景 | 实现 | 同步墙钟中位数 µs/次 | Profiler CPU 提交 µs/块 | kernel 次数/块 | kernel 活动 µs/块 |
|---|---|---:|---:|---:|---:|
| Prefill | 基线 | 78.206 | 5206.400 | 128 | 342.428 |
| Prefill | 候选 | 62.584 | 3190.900 | 64 | 207.165 |
| Decode | 基线 | 123.228 | 3116.500 | 128 | 217.946 |
| Decode | 候选 | 66.741 | 4089.900 | 64 | 119.870 |

Decode 的基线时间线中，同一 GPU lane 的最大相邻 kernel 间隙为 47.328 µs。CUPTI correlation `82578` 指向的 CPU launch 在上一个 kernel 结束后 35.053 µs 开始。候选时间线中 correlation `115886` 也观察到了延后的 launch。结论限于该次 tracing。正式配对维持无追踪 CUDA Events，继续使用原有门槛。原生 Windows Nsight Systems 的 `find_nsys()`、PATH 和 NVIDIA 安装目录搜索均未找到 `nsys.exe`，本次时间线来自 PyTorch Profiler。[Decode 基线时间线](timing/decode-baseline.json.gz) · [Decode 候选时间线](timing/decode-candidate.json.gz)

## 精简后的复验

`measure` 的三个调用处直接传预热数和样本数，源码计时省去 `SimpleNamespace`。v1 与 v2 的证据核验共用原始样本及中位数校验，源码报告省去中间 Markdown 写入与读回，工作台的 v2 结果使用候选表和候选明细显示单次结果。导出 ZIP 使用同一份已扫描且核验的字节。已有 v1 工作目录中仍有未完成任务，v1 reader 和续跑分支继续使用原契约。

Windows 全量 54 项测试通过。经实际 CUDA 复验的入口包括标量首参回放、普通 Softmax `bench`、真实 SDPA `bench`、合成源码任务和真实 RMSNorm。历史九份证据以及浏览器导出的校准包均重新核验。真实中断恢复复用首个已提交配对，18 个唯一配对耗尽 18 个预算。该恢复属于原运行，独立校准集为六次完整新运行。[恢复记录](recovery.json) · [恢复实测包](recovery.zip)
