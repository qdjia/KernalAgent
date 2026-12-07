# SmolLM2 官方 LlamaRMSNorm 源码优化

本页保留最初的实测和复测。后续校准用同一份捕获再运行六次，Prefill 和 Decode 均为 6/6 越过当次 A/A 阈值。[独立复测、计时边界与原始配对](calibration/README.md)

基线来自 Transformers `v4.57.6` 的 `LlamaRMSNorm.forward`。发布物中的薄适配层把 `self.weight` 与 `self.variance_epsilon` 改成显式参数，其余函数体来自相同版本的官方实现。下载的 tag 源文件和安装版本的文件 SHA-256 均为 `31bf660a663259134324bc65da4e155951dc89c5ca46471d2325a9938e859e26`。[官方源码，第 62 行](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/llama/modeling_llama.py#L62) · [上游许可](LICENSE-TRANSFORMERS)

捕获来自 `HuggingFaceTB/SmolLM2-135M-Instruct` 在 ModelScope 的锁定版本 `c134cb42e51e0d1f29041149173377c623c99b25`，位置是第 6 层 `model.layers.6.input_layernorm`。输入使用项目公开的气象站样例句子；证据保存了原文、重复与 padding 规则、输入 token ID、padding mask 和生成 token ID。两组张量来自同一次使用 KV cache 的 greedy 生成。RMSNorm 的参数是 hidden states、权重和标量 epsilon，模型级 padding mask 记录在来源中。[SmolLM2 模型卡](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) · [项目样例输入](../../src/kernalagent/attention_capture.py)

| 阶段 | Hidden states，FP16 | Stride | 权重与 epsilon |
|---|---|---|---|
| Prefill，264 个位置含 8 个左 padding | `[1, 264, 576]` | `[152064, 576, 1]` | FP16 `[576]`，`1e-5` |
| 缓存 Decode，1 个 token | `[1, 1, 576]` | `[576, 576, 1]` | FP16 `[576]`，`1e-5` |

## 回放与核验

在仓库根目录运行 PowerShell 命令。回放用 `cuda` extra，权重和 Transformers 只在重新捕获时使用。

```powershell
$replay = Join-Path $env:TEMP ('ka-rms-' + [guid]::NewGuid().ToString('N'))
Expand-Archive portfolio/source-rmsnorm/evidence.zip $replay
uv run --locked kernalagent optimize verify $replay
uv run --locked --extra cuda kernalagent optimize start "$replay/original.py" --entry llama_rms_norm --inputs "$replay/input-spec.json" --max-candidates 1 --pair-budget 18
```

`optimize status <run_id>` 查询运行；`optimize resume <run_id>` 复用已提交配对，沿用起跑时的 `--root`。浏览器可直接选择 **优化源码 → SmolLM2 RMSNorm 实测输入**，将配对预算设为 `18`，在结果中查看 **真实输入与官方参考**、**候选证据**及 **热点与源码位置**。展开候选证据可读取逐轮样本及差异。[工作台截图](workbench.png) · [证据 ZIP](evidence.zip)

本机有原项目的锁定权重时，可重新捕获。下载路径和权重核验命令见仓库首页的 SmolLM2 小节。选择一个新输出目录。

```powershell
uv run --locked --extra cuda --extra llm kernalagent optimize capture-rmsnorm results/model-assets/smol --output-dir results/rms-capture
uv run --locked --extra cuda kernalagent optimize start results/rms-capture/llama_rms_norm.py --entry llama_rms_norm --inputs results/rms-capture/inputs.json --max-candidates 1 --pair-budget 18
```

在同一台机器用相同版本与参数重新采集，`inputs.json` 的 SHA-256 与首次捕获一致。

捕获规格使用内嵌的 `operator_replay_v1`，每个参数为一个 `tensor` 描述或 `scalar`。张量复用原 SDPA 捕获的 zlib/base64 格式，重建原 stride，文件包含参考输出。搜索检查点校验封存的输入和源码哈希，配对额外绑定逐参数布局与值指纹。离线 `verify` 重读张量描述、解压校验哈希，并用原始 CUDA 样本复算统计；重新 `start` 会在 GPU 上重跑数值、Profiler 和完整配对。

## RTX 4060 Laptop 实测

Windows，PyTorch `2.11.0+cu128`，驱动 `617.71`。CLI `40600000000000000000000000000051` 对同一份捕获取 20 次预热、40 个样本、每个样本 16 次调用。每场景原实现 A/A、候选 A/A 和交替 A/B 各完成 3 对。计时范围为完整单层 RMSNorm 入口；模型生成用于收集输入。

Profiler 将 Prefill 主要开销之一定位到适配层第 8 行的 dtype 转换，将 Decode 的主要归约定位到第 9 行的 `aten.mean`。`rms_norm:L9` 只把第 9–10 行的方差和归一化替换成 `torch.nn.functional.rms_norm`，保留 FP32 归约、epsilon 及转回 FP16 后的原权重乘法。唯一合法候选直接执行，两个场景均过噪声门槛，本轮审核走快速路径。[候选补丁](recommended.patch)

| 阶段 | 官方输出 / 适配基线最大绝对误差 | 基线 / 候选最大绝对误差 | 原实现 → 候选中位延迟 | 配对差中位数 / A/A 阈值 | 配对加速比 |
|---|---:|---:|---:|---:|---:|
| Prefill | 0 | `6.10352e-5` | 120.765 → 70.320 µs | 50.445 / 15.516 µs | 1.717× |
| Decode | 0 | 0 | 117.834 → 66.900 µs | 46.892 / 19.386 µs | 1.661× |

三次独立复测的数值校验均通过，A/A 波动触发了保留原实现的判定。下表中的时间是各场景的配对差中位数与 A/A 阈值。浏览器 Decode 另有一轮配对差为 `−3.292 µs`。综合这次验收，部署继续使用官方实现。

| 复测 | Prefill 配对差 / 阈值 | Decode 配对差 / 阈值 | 判定 |
|---|---:|---:|---|
| 独立 CUDA 环境，未安装 Transformers | 21.114 / 267.658 µs | 119.855 / 262.054 µs | 保留原实现 |
| 中断后续跑 | 76.664 / 114.834 µs | 62.020 / 215.936 µs | 保留原实现 |
| 工作台从发布包提交 | 107.652 / 228.764 µs | 112.337 / 126.152 µs | 保留原实现 |

独立恢复验收在首次配对写入后退出。更改封存输入中的 Prefill epsilon 后，续跑在计时前拒绝该文件；恢复原文件后使用相同 `run_id` 完成 18 个唯一配对，复用 1 个，剩余预算 0。[恢复记录](recovery.json) · [恢复实测包](recovery.zip)

下一步值得拆分单 token Decode 的 CUDA kernel 活动和主机提交间隙。短小归约的 CUDA Events 整段区间包含调用链上的等待时间，可用持续负载与单算子归因交叉验证收益。
