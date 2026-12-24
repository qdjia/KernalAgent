from kernelagent.analysis.graph_report import candidates, graph_lines, graph_report, timeline
from kernelagent.benchmarking.experiment import load_object, save_text
from kernelagent.runtime.triton import symbol
from kernelagent.runtime.trials import trial_pairs


def report_heading(summary):
    recommendation = "推荐补丁" if summary["recommended"] else "保留原实现"
    if "deployment" in summary:
        recommendation = "推荐按执行说明使用 " + summary["deployment"]["config"]["backend"].capitalize()
    return ["# 源码优化实验", "", f"入口 `{summary['entry']}`。{recommendation}。{summary['reason']}", "",
            "最终计时使用整段入口函数的无追踪 CUDA Events，A/B 每轮执行顺序交替。", ""]


def write_report(directory, summary):
    lines = report_heading(summary) + ["| 输入 | 正确性 | 原实现中位数 µs | 候选中位数 µs | A/A 阈值 µs | 配对加速比 | 整段判定 |",
                                      "|---|---|---:|---:|---:|---:|---|"]
    for case in summary["inputs"]["scenarios"]:
        name = case["name"]
        checks, timing = summary["correctness"].get(name), summary["measurements"].get(name)
        good = "通过" if checks and checks["passed"] else "失败" if checks else "未生成候选"
        metrics = (f"{timing['baseline_ms']*1000:.3f} | {timing['candidate_ms']*1000:.3f} | "
                   f"{timing['threshold_ms']*1000:.3f} | {timing['speedup']:.3f}× | {timing['verdict']}"
                   if timing else "— | — | — | — | —")
        lines.append(f"| {name} | {good} | {metrics} |")
    for name, checks in summary["correctness"].items():
        if not checks["passed"]:
            lines.extend(["", f"`{name}` 校验失败。{checks['reason'].splitlines()[0]}"])
    lines.extend(["", "[热点与源码行](profile.json) · [策略与 Agent 审查](summary.json) · [输入规格](input-spec.json)"])
    if summary["selected"]:
        lines.append("[候选代码](candidate.py) · [Unified diff](patch.diff)")
    save_text(directory / "report.md", "\n".join(lines) + "\n")


def decision_reason(summary):
    if failure := summary.get("deployment_failure"):
        keys = ("failure", "kind", "scenario", "stage", "position", "exit_code")
        if summary["contract"] >= 15:
            keys += ("error_type", "winerror")
        return "Deployment veto: " + " / ".join(str(failure[k]) for k in keys if failure.get(k))
    if "deployment" in summary:
        backend = summary["deployment"]["config"]["backend"].capitalize()
        if fresh := summary["deployment"].get("fresh_process"):
            if fresh["scope"] == "same_cache_estimate":
                return f"{backend} wins for initialized execution; estimated fresh gain only under matching cache and workload"
            return f"Conditional {backend} gain after initialization and amortization only; fresh deployment not established"
        return ("Inductor wins on estimated total cost for the requested calls per specialization"
                if summary["deployment"]["expected_calls"] else "Inductor steady gain conditional on each scenario amortizing preparation")
    if summary["selected"] and "compiler" in summary:
        return f"{summary['selected']} won as an Eager rewrite under the requested cost policy"
    if summary["selected"]:
        return f"{summary['selected']} maximized the minimum measured scenario speedup"
    if summary.get("final_validation", {}).get("status") == "failed":
        return "independent final validation failed"
    if summary["review"]["withheld"]:
        return "review withheld the proposed patch"
    for trial in summary["attempts"]:
        if failure := trial.get("restart_failure"):
            return f"{trial['candidate_id']} rebuild veto: {failure['kind']} ({failure['evidence']})"
    stop = summary["stop"]
    if stop.startswith("measurement_"):
        return stop
    if not summary["selection"]["eligible"]:
        return summary["selection"]["reason"]
    if summary.get("contract", 2) >= 5:
        return f"{stop}: no attempted candidate passed all acceptance gates"
    return "no attempted candidate passed all acceptance gates"


def cost_notes(summary):
    for skip in summary.get("agent_skips", []):
        yield f"Planner {skip['turn']} · 本地决策，跳过模型 · {skip['reason']}"
    for step in summary.get("agent_decisions", []):
        call = step["audit"]
        output = call.get("output")
        detail = (f"假设 {output['hypothesis']} · 引用 {', '.join(output['fact_ids'])} · 前次 {output['assessment']}"
                  if output else f"规则回退 {call['reason']}")
        yield (f"Planner {call['turn']} · {call['source']} · {call['model']} · {detail} · "
               f"默认 {step['default']} → 执行 {step['selected']} · tokens {call['usage'].get('total_tokens', '未知')}")
    if pilot := summary.get("pilot"):
        yield (f"Visible Eager 预校准 · {pilot['pairs']} 对 A/A · {pilot['wall_ms']:.2f} ms（计入搜索）"
               f" · 每样本调用次数 {pilot['selected'] or '无可信配置，停止'}")
    probe = summary["compiler"]["probe"]
    probe = probe.get("inductor", probe)
    catalog = summary["selection"]
    if "search_wall_ms" in summary:
        costs = summary["compiler"]
        wall = summary["search_wall_ms"]
        duration = f"{wall:.1f} ms" if wall is not None else "跨进程总时长未知"
        yield (f"搜索至冻结 {duration} · 含生成 {costs['generation_ms']:.2f} ms 和配对墙钟 "
               f"{summary['costs']['gpu_wall_ms']:.1f} ms · 停止 {summary['stop']} · Final {summary['final_validation']['status']}")
        if revision := summary["freeze"]["revision"]:
            yield (f"假设 · 将可见链的 {catalog['compiler']['visible_kernels']} 次启动融合为一次，减少中间写回。"
                   "数值失败、路径不符、波动覆盖收益均不能确认优化。")
            yield (f"{revision['policy']} · {revision['parent']} · {revision['grid']} 个程序 · "
                   f"BLOCK {revision['block']} → {revision['next_block'] or '停止'} · {revision['reason']} · "
                   f"可用 {revision['available']} 对，修订至多需 {revision['required']} 对")
        for trial in summary["attempts"]:
            if direct := trial.get("direct"):
                if "failure" in direct:
                    yield f"直接比较恢复失败 · {direct['failure']['kind']}"
                else:
                    yield (f"首轮 / 修订直接配对 · {direct['speedup']:.4f}× · {direct['quality']['status']} · "
                           f"{direct['verdict']} · A/A {direct['threshold_ms']*1000:.3f} µs")
        if n := costs["research_break_even"]:
            yield f"同缓存估算，计入搜索与新进程部署后每场景需 {n} 次持平。"
    if not probe["passed"]:
        if not catalog["compiler"].get("backends") or catalog["compiler"]["excluded"]:
            yield f"未启用编译 · {probe['reason']}"
            return
        yield f"Inductor 未启用 · {probe['reason']}"
    if "execution" in probe:
        yield f"能力探测 {probe['execution']['elapsed_ms']:.2f} ms，单列为搜索开销。"
    if reason := catalog["compiler"].get("fusion_excluded"):
        yield f"Triton 未入选 · {reason}"
    for item in catalog["eligible"]:
        if item.get("implementation") == "triton":
            ops = " → ".join(step[0] for step in item["program"]["steps"])
            yield f"Triton 图生成 · {ops} · BLOCK={item['program']['config']['block']} · 生成 {catalog['compiler']['generation_ms']:.2f} ms"
    for trial in summary["attempts"]:
        if symbol(trial["candidate_id"]):
            for label, check in trial["correctness"].items():
                info = check["execution"]
                if check["passed"]:
                    yield (f"{label} · Triton 校验通过 · {info['activity'][0]} · {info['cache']} · "
                           f"JIT {info['jit_ms']:.2f} ms（计入准备），首发 {info['first_ms']:.3f} ms")
                else:
                    yield f"{label} · Triton 未通过 · {check['reason']}"
    if not summary.get("deployment"):
        return
    spec = summary["deployment"]
    backend = spec["config"]["backend"].capitalize()
    fresh = spec["fresh_process"]
    raw = fresh["observed"]
    if "failure" in raw:
        yield f"新进程未确认（{raw['failure']}）。仅适用于已初始化进程。"
        return
    if "sampled" in raw:
        yield f"计时序列抽查第 {raw['sampled']} 次输出，未覆盖其他瞬态错误。以下连续验证在计时后独立执行，不计入摊销。"
        for label, row in raw["rows"].items():
            check = row["validation"]
            yield (f"{label} 连续验证 {check['calls']} 次，最大绝对误差 {check['max_abs_error']:.6g}，"
                   f"验证墙钟 {check['elapsed_ms']:.2f} ms。")
    yield (f"新进程实测，每场景 {raw['calls']} 次合计，Eager {fresh['eager_ms']:.2f} ms，"
           f"{backend} {fresh['compiled_ms']:.2f} ms，含一次包装 {raw['wrapper_ms']:.2f} ms。"
           f"编译缓存 / Triton 缓存 {raw['caches']['TORCHINDUCTOR_CACHE_DIR']} / {raw['caches']['TRITON_CACHE_DIR']}，"
           + (f"FX 命中 {sum(raw['cache_hits'])}/{raw['graphs']}。" if raw['cache_hits'] else f"启动 {raw['symbol']}。"))
    model = fresh["estimate"]
    if summary["contract"] >= 13 and "unknown" in raw["caches"].values():
        yield "新进程缓存状态未确认，不估算回本次数。"
        return
    yield (f"相同缓存及负载下估计，每场景持平所需次数 {model['break_even_calls'] or '无'}，"
           f"严格获益所需次数 {model['profitable_calls'] or '无'}。")
    if n := spec["expected_calls"]:
        yield (f"每场景 {n} 次，新进程估算 Eager {model['baseline_total_ms']:.2f} ms，"
               f"{backend} {model['candidate_total_ms']:.2f} ms。")


def search_report(directory, summary):
    stop = f"停止原因 `{summary['stop']}`。剩余 {summary['remaining_budget']}"
    compiler = summary.get("compiler")
    rule = (" 对。按最差场景排序。指定调用次数时计入准备成本，未指定时仅给条件式建议。" if compiler else
            " 个配对。排序指标为各场景配对加速比中位数中的最小值，取该指标最高的通过候选。")
    lines = report_heading(summary) + ["## 候选搜索", "", stop + rule, "",
             "| 次序 | 候选 | 选择依据 | 场景 | 正确性 | 最大绝对误差 | 原实现 µs | 候选 µs | A/A 阈值 µs | 配对加速比 | 场景判定 | 搜索结果 |",
             "|---:|---|---|---|---|---:|---:|---:|---:|---:|---|---|"]
    captures = [case for case in summary["inputs"]["scenarios"] if "capture" in case]
    output_labels = {case["name"]: case["capture"]["workload"]["outputs"] for case in captures if "tuple" in case["capture"]["output"]}
    for number, (choice, attempt) in enumerate(zip(summary["choices"], summary["attempts"], strict=True), 1):
        if attempt["outcome"] in ("proposal_rejected", "keep_original"):
            lines.append(f"| {number} | {attempt['candidate_id']} | 见 choice.json | — | — | — | — | — | — | — | — | {attempt['outcome']} |")
        for name, check in attempt["correctness"].items():
            measurement = attempt["measurements"].get(name)
            latency = " | ".join(f"{measurement[key]*1000:.3f}" for key in ("baseline_ms", "candidate_ms", "threshold_ms")) if measurement else "— | — | —"
            speedup = f"{measurement['speedup']:.3f}× | {measurement['verdict']}" if measurement else "— | —"
            error = f"{check['max_abs_error']:.6g}" if check["passed"] else "—"
            if check["passed"] and output_labels.get(name):
                error = ", ".join(f"{label} `{value:.6g}`" for label, value in
                                  zip(output_labels[name], check["output_max_abs_errors"], strict=True))
            verdict = "通过" if check["passed"] else "失败 · " + check["reason"].splitlines()[0].replace("|", "\\|")
            lines.append(f"| {number} | [{attempt['candidate_id']}]({attempt['folder']}/attempt.json) | {choice['reason']} | {name} | "
                         f"{verdict} | {error} | {latency} | {speedup} | {attempt['outcome']} |")
    if compiler:
        lines += ["", "### 后端与成本", summary["selection"]["reason"],
                  f"编译方案 {compiler['plans']}/{compiler['policy']['limit']}。准备与检查 {compiler['prepare_ms']:.3f} ms。"
                  "盈亏平衡仅针对同一输入特化，按包装与首次调用墙钟估算。"]
        for trial in summary["attempts"]:
            if failure := trial.get("restart_failure"):
                lines.append(f"- {trial['candidate_id']} 恢复否决 [{failure['kind']}]({trial['folder']}/{failure['evidence']})，"
                             f"{len(trial['discarded_pairs'])} 个部分配对只计成本。")
            for name, check in trial["correctness"].items():
                if exec_info := check.get("execution"):
                    cost = trial["economics"].get(name)
                    lines.append(f"- {trial['candidate_id']} / {name} · {exec_info['actual'] or '未确认'} · "
                                 f"首次调用 ms {exec_info.get('first_ms', '—')} · 平衡次数 {cost['break_even_calls'] if cost else '—'}")
                    if cost and "profitable_calls" in cost:
                        lines[-1] += f" · 已初始化进程严格获益从 {cost['profitable_calls']} 次开始"
        if summary["contract"] >= 7:
            lines.extend(cost_notes(summary))
    if freeze := summary.get("freeze"):
        lines.extend(["", f"### 搜索历程 · {freeze['search']}", ""])
        for row in timeline(summary):
            lines.append("- [第 {turn} 轮](trials/{turn:02d}/feedback.json) · {candidate} · {action} · "
                         "轮前可用 {available_before} 对，预留 {reserved_before} 对 · Visible {visible} · {outcome}".format(**row))
        lines.append(f"[封存后筛选](freeze.json) · 预留 {freeze['reserved']} 对，释放 {summary['released']} 对。")
    if "generation" in summary["selection"]:
        lines.extend(["", "### 候选生成", ""])
        for row in candidates(summary):
            lines.append(f"- {row['id']} · {row['origin']} · {', '.join(row['opportunities'])} · "
                         f"{row.get('hypothesis', '见封存提案')} {row.get('risk', '')}")
    if captures or summary["selection"].get("analysis"):
        profiles = load_object(directory / "profile.json")["result"]
    if summary["selection"].get("analysis"):
        lines.extend(["", "## 计算图与优化机会", "", "设备活动按追踪次数归一化，重叠区域不可相加。优化假设须经独立配对验证。", ""])
        lines.extend(graph_lines(graph_report(summary, profiles)))
    if captures:
        references = {row["name"]: row.get("capture_check") for row in profiles}
        for case in captures:
            workload = case["capture"]["workload"]
            reference = references[case["name"]]
            error = f"{reference['max_abs_error']:.6g}"
            if case["name"] in output_labels:
                error = ", ".join(f"{label} `{value:.6g}`" for label, value in
                                  zip(output_labels[case["name"]], reference["output_max_abs_errors"], strict=True))
            inputs = ", ".join(repr(arg["scalar"]) if "scalar" in arg else f"{arg['shape']} {arg['dtype']} stride {arg['stride']}"
                               for arg in case["args"])
            lines.extend(["", f"`{case['name']}` 来源为 {workload['model']} `{workload['revision']}` 第 {workload['layer']} 层 "
                          f"{workload['stage']}。参数为 {inputs}。基线对捕获输出的最大绝对误差为 {error}。"
                          f"[上游算子]({workload['upstream_url']})"])
    lines.extend(["", "[热点与源码行](profile.json) · [输入规格](input-spec.json) · [完整决策和成本](summary.json) · [审查](final-review.json)"])
    if proposal_plan := summary.get("proposal"):
        lines.append("本地选择场景（参与候选验收与选择，模型未获布局、检查结果或计时）为 " +
                     ", ".join(proposal_plan["holdouts"]) + "。")
        if seed := proposal_plan.get("revision_seed"):
            lines.append(f"共同起点为 [{seed['run_id']} / {seed['candidate_id']}](seed.zip)，本次只计修订成本。")
            if seed["execution_feedback"]:
                lines.append("[可见执行追踪](execution.json) 与正式 CUDA Events 样本分别保存。")
        elif (directory / "execution.json").is_file():
            lines.append("[可见执行追踪](execution.json) 与正式 CUDA Events 样本分别保存。")
        for attempt, choice in zip(summary["attempts"], summary["choices"], strict=True):
            if "proposal" not in choice:
                continue
            link = f"[{attempt['candidate_id']} 封存提案]({attempt['folder']}/choice.json)"
            lines.extend(["", f"{link}。GPU 配对 {len(trial_pairs(attempt))}。"])
            if audit := choice["audit"]:
                tokens = audit["usage"].get("total_tokens", "未提供")
                duration = f"{audit['elapsed_ms']:.1f} ms" if audit["elapsed_ms"] is not None else "未记录"
                lines.append(f"模型调用 {int(audit['attempted'])} 次，{tokens} tokens，耗时 {duration}。")
            if item := choice["proposal"]:
                lines.append(f"[Diff]({attempt['folder']}/patch.diff) · 引用 {', '.join(item['fact_ids'])}")
            else:
                lines.append(choice.get("keep_original") or choice["audit"].get("detail") or choice["audit"]["reason"])
    for trial in summary["attempts"]:
        for label, row in trial["measurements"].items():
            if "quality" in row:
                lines.append(f"- {trial['candidate_id']} / {label} · {row['quality']['status']} · A/A {row['threshold_ms']*1000:.3f} µs")
    if final := summary.get("final_validation"):
        lines.extend(["", "合成张量。visible 可见，selection 仅本地筛选。独立 final 不参与计时、选优或修订。",
                      f"最终验证 {final['status']}。"])
        if intake := summary.get("intake"):
            lines.append(f"输入试运行 {len(intake['attempts'])} 次。[约束、假设与成本](intake.json)")
    if summary.get("deployment"):
        lines.append("[执行说明](deployment.json) · [配套源码](candidate.py)")
    elif summary["recommended"]:
        lines.append("[推荐候选代码](candidate.py) · [Unified diff](patch.diff)")
    return "\n".join(lines) + "\n"
