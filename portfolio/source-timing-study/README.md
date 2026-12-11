# RTX 4060 CUDA 计时漂移与协议对照

Windows RTX 4060 Laptop、驱动 617.71、PyTorch 2.11.0+cu128、CUDA 12.8。全部使用已封存源码与输入，**模型调用 0 次**。主案例为 Normalized Blend 的 proposal-2，正对照为历史残差更新 proposal-1，负对照用 Normalized Blend 的原实现同时作为基线和候选。比较入口核验原证据包及候选 SHA-256。推荐补丁仍可走既有的 --proposal-from。 [研究计划](study.json) · [机器可读汇总](summary.json) · [完整校验清单](SHA256SUMS)

## 归档 A/A 漂移与现场诊断

| 归档配对 | 先测 / 后测中位数 | 两侧差的绝对值 × 2 |
|---|---:|---:|
| visible-aa-baseline-2 | 447.504 / 226.456 µs | 442.096 µs |
| held_out-aa-candidate-3 | 167.680 / 71.112 µs | 193.136 µs |

每侧的 35 个样本按原序保存在 CSV。可见基线首侧多数样本约 440–460 µs，次侧主要约 216–250 µs，并有零星慢样本。本地候选的次侧在第 4–16 个样本间较慢，从第 17 个样本转入低档。两组异常都涉及连续多个样本。 [按采样顺序排列的四侧延迟](historical-samples.csv) · [归档原始配对](origins/main.zip)

现场诊断按原块大小，对各场景、各实现分别采集无追踪 CUDA Event、CPU 提交和同步墙钟，再单开 PyTorch Profiler 采集 12 个块。下述数值以每次调用表示，块内数据除以 4。正式对照另起进程且无 Profiler。

- **可见基线**的无追踪侧中位数为 195.51–215.27 µs。按 Event 值取最慢的 35 个样本，中位数为 456.15 µs，同组 CPU 提交为 127.18 µs、同步墙钟为 464.12 µs。独立 trace 中，块内始终是 20 个 kernel，kernel 时长合计从 183.85 到 517.95 µs。设备活动本身出现拉长。
- **本地候选**的无追踪侧中位数为 74.35–191.35 µs。最快侧的 Event / CPU 提交 / 同步墙钟中位数为 74.35 / 75.30 / 77.35 µs，最慢侧为 191.35 / 192.95 / 197.43 µs。独立 trace 的块内始终是 24 个 kernel，活动合计为 32.04–43.06 µs，首末 kernel 的时间跨度为 99.36–271.85 µs。提交时间与 Event 共同上升，trace 也显示 kernel 间空档拉长。
- NVIDIA 快照均为 P0。可见基线采样前后 SM 时钟为 1890 / 2595 MHz，温度为 60 / 66 °C。本地候选两次快照的 SM 时钟同为 2595 MHz。快照取自整组采样的前后边界。归档慢块当时没有遥测，现有数据无法判定当时是什么触发了漂移。 [诊断样本和 NVIDIA 快照](diagnostic/profile.json) · [可见基线 trace](diagnostic/visible-baseline.json.gz) · [本地候选 trace](diagnostic/held_out-candidate.json.gz)

## 参数预选

正式 A/B 前，仅在主案例的可见输入上对基线做 A/A。原块大小 4 也重新测量以便对照。预设备选为 8、16、32，按三轮 A/A 中的最大轮内中位数差绝对值乘以 2，选阈值最小的配置，平局选较小块。选中 16 后封存参数。预实验共 12 个 A/A 配对、3.266 秒配对墙钟，含输入准备和记录的总墙钟为 **3.695 秒**。 [封存的选择依据](calibration.json) · [逐块原始样本](pilot)

| 每块调用数 | 可见基线 A/A 阈值 | 配对墙钟 |
|---:|---:|---:|
| 4 | 22.016 µs | 0.294 s |
| 8 | 43.008 µs | 0.461 s |
| **16** | **4.480 µs** | 0.849 s |
| 32 | 5.266 µs | 1.662 s |

## 18 次独立运行

每格为 **A/A 阈值 / A/B 配对差中位数 / 判定**，单位 µs。A/B 差为原实现减候选。未确认也包括配对差方向不一致的结果。两个协议各有 9 个独立进程，合计 324 个配对。各进程均为 20 次预热、35 个样本、原实现和候选各 3 轮 A/A、3 轮交替 A/B。除每块调用数外，输入、容差、轮次和判定公式相同。墙钟为该进程全部配对内两侧基准的实际时间，包含预热。

| 案例 | 每块调用数 · 轮次 | 可见 | 本地选择 | 配对墙钟 s |
|---|---|---|---|---:|
| 主案例 | [4 · 1](runs/main-original-1.zip) | 57.344 / 10.544 / 未确认 | 130.496 / 25.672 / 未确认 | 1.139 |
| 主案例 | [4 · 2](runs/main-original-2.zip) | 25.600 / 7.680 / 未确认 | 51.776 / 23.904 / 未确认 | 1.363 |
| 主案例 | [4 · 3](runs/main-original-3.zip) | 29.184 / 12.288 / 未确认 | 40.080 / 32.736 / 未确认 | 1.285 |
| 主案例 | [16 · 1](runs/main-calibrated-1.zip) | 7.140 / 6.854 / 未确认 | 58.324 / 28.720 / 未确认 | 4.189 |
| 主案例 | [16 · 2](runs/main-calibrated-2.zip) | 11.776 / 5.312 / 未确认 | 116.816 / 17.658 / 未确认 | 4.086 |
| 主案例 | [16 · 3](runs/main-calibrated-3.zip) | 52.864 / 12.750 / 未确认 | 165.000 / 33.920 / 未确认 | 3.924 |
| 残差更新 | [4 · 1](runs/positive-original-1.zip) | 66.736 / 320.296 / 更快 | 99.328 / 370.928 / 更快 | 4.441 |
| 残差更新 | [4 · 2](runs/positive-original-2.zip) | 64.688 / 335.616 / 更快 | 18.944 / 295.632 / 更快 | 4.340 |
| 残差更新 | [4 · 3](runs/positive-original-3.zip) | 36.352 / 315.080 / 更快 | 52.736 / 311.280 / 更快 | 4.378 |
| 残差更新 | [16 · 1](runs/positive-calibrated-1.zip) | 44.528 / 377.920 / 更快 | 11.904 / 237.824 / 更快 | 15.866 |
| 残差更新 | [16 · 2](runs/positive-calibrated-2.zip) | 32.016 / 345.280 / 更快 | 40.076 / 227.712 / 更快 | 14.227 |
| 残差更新 | [16 · 3](runs/positive-calibrated-3.zip) | 278.536 / 376.012 / 更快 | 14.828 / 265.972 / 更快 | 15.711 |
| 相同实现 | [4 · 1](runs/negative-original-1.zip) | 19.904 / 1.296 / 未确认 | 167.424 / −6.408 / 未确认 | 1.185 |
| 相同实现 | [4 · 2](runs/negative-original-2.zip) | 10.752 / 0.768 / 未确认 | 169.472 / −29.728 / 未确认 | 1.252 |
| 相同实现 | [4 · 3](runs/negative-original-3.zip) | 4.624 / −5.376 / 未确认 | 162.912 / −56.888 / 未确认 | 1.148 |
| 相同实现 | [16 · 1](runs/negative-calibrated-1.zip) | 21.620 / −0.826 / 未确认 | 99.636 / 9.342 / 未确认 | 4.524 |
| 相同实现 | [16 · 2](runs/negative-calibrated-2.zip) | 16.008 / 1.812 / 未确认 | 91.032 / −8.766 / 未确认 | 4.030 |
| 相同实现 | [16 · 3](runs/negative-calibrated-3.zip) | 43.008 / 0.960 / 未确认 | 28.952 / 3.048 / 未确认 | 3.314 |

Normalized Blend 的可见阈值中位数从 **29.184 降到 11.776 µs**，本地选择输入从 **51.776 升到 116.816 µs**。两套协议均复现了正对照的加速，各有 6/6 个场景运行判为更快。两套协议的负对照各有 0/6 个场景运行误判加速或回退。块大小 16 的正式配对墙钟从 **20.531 增至 69.872 秒**，约 3.40 倍，另有 3.695 秒的预实验。本批次可见阈值的改善未覆盖本地选择输入，也未改变任何结论。继续使用原协议作为默认，保留 Normalized Blend 原实现。

## Windows 复跑

~~~powershell
uv run --locked --extra cuda kernalagent optimize timing-study examples/source-timing-study.json --output-dir results/timing-study
~~~

同一输出目录可复用已封存的预实验和完成的进程。中断的未完成进程会在后续启动时保留旧记录，并重新开始一个完整进程。将本目录复制到仓库外也可复算汇总。

~~~powershell
uv run --locked kernalagent optimize timing-summary portfolio/source-timing-study
$bundle = Join-Path $env:TEMP ("ka-pair-" + [guid]::NewGuid().ToString("N"))
Expand-Archive portfolio/source-timing-study/runs/main-calibrated-1.zip $bundle
uv run --locked kernalagent optimize verify $bundle
~~~

独立重采诊断。

~~~powershell
$origin = Join-Path $env:TEMP ("ka-origin-" + [guid]::NewGuid().ToString("N"))
Expand-Archive portfolio/source-timing-study/origins/main.zip $origin
uv run --locked --extra cuda kernalagent optimize profile-timing $origin --candidate proposal-2 --diagnostic-sides 12 --profile-blocks 12 --output-dir results/timing-diagnostic
~~~
