import altair as alt
import streamlit as st
from pathlib import Path
from statistics import median
from kernelagent import project_env
from kernelagent.benchmarking.experiment import load_object
from kernelagent.evidence.portfolio import expanded_evidence
from kernelagent.workbench.forms import show_inference
from kernelagent.workbench.navigation import SCENES, navigate
from kernelagent.workbench.service import (DEMO, SOURCE_CALIBRATIONS, SOURCE_DEMOS,
                                           read_results, read_round)
from kernelagent.evidence.archive import export_source_zip, export_zip, redact


ROLES = {"planner": "主控", "reviewer": "审查", "rules": "规则"}
ROUTES = {"initial_round": "初始配对按计划执行", "only_legal_action": "只有一个合法动作",
          "single_followup": "只有一个可补测场景", "budget_exhausted": "预算已用完",
          "triggered": "触发复核", "no_review_trigger": "未触发复核", "strategy_disabled": "策略未启用该角色"}
TRIGGERS = {"near_noise": "接近噪声阈值", "scenario_conflict": "场景结论不一致", "replacement": "拟替换默认后端"}
REASONS = {"candidate_slower": "保留默认后端", "supported_speedup": "推荐候选后端",
           "same_dispatch": "保留默认请求，实际分派相同", "insufficient_evidence": "证据不足以替换"}
DISPOSITIONS = {"measured": "本次测得", "reused": "复用已有轮次", "recovered": "复用恢复产物"}


def timeline(actions, audit, source, verified=None):
    if not actions:
        st.caption("任务开始执行后会出现动作记录。")
        return
    by_action = {item["action_id"]: item for item in audit}
    for position, action in reversed(list(enumerate(actions, 1))):
        action_id = action["action_id"]
        entry = by_action.get(action_id, {})
        params = action["parameters"]
        scene = SCENES.get(params.get("scenario"), params.get("scenario"))
        label = f"{scene} · {params.get('phase', '').upper()} 第 {params.get('round_number')} 轮" if scene else "结束实验"
        origin = ROLES.get(entry.get("decision_source"), "规则")
        with st.expander(f"{position:02d} · {label} · {origin}"):
            st.write(action["rationale"])
            st.code(action_id)
            if action["kind"] == "benchmark_pair":
                record = (verified or {}).get(action_id)
                if record:
                    st.write(f"执行 · {DISPOSITIONS.get(record['disposition'], record['disposition'])}")
                elif verified is not None:
                    st.caption("执行 · 待入账")
                reference = f"{action_id.split('/', 1)[-1]}/complete.json"
                if (source / reference).is_file():
                    st.code(reference)
                    if st.button("查看对应配对记录", key=f"pair_{action_id}"):
                        st.session_state["timeline_pair"] = action_id
                    if st.session_state.get("timeline_pair") == action_id:
                        completion, _ = read_round(source, reference)
                        st.json(completion, expanded=False)
            for role, reason in entry.get("routing", {}).items():
                st.write(f"{ROLES.get(role, role)} · {ROUTES.get(reason, reason)}")
            if entry.get("review_triggers"):
                st.caption("审查触发条件 · " + " · ".join(TRIGGERS.get(trigger, trigger) for trigger in entry["review_triggers"]))
            fact_ids = list(action.get("fact_ids", []))
            for call in entry.get("calls", []):
                status = "输出已校验" if call["status"] == "validated" else f"回退 · {call.get('reason', call['status'])}"
                st.write(f"{ROLES.get(call['role'], call['role'])} · {call.get('model') or '规则'} · {status}")
                output = call.get("output", {})
                selected = output.get("selected", output)
                fact_ids.extend(selected.get("fact_ids", []))
                if output.get("verdict"):
                    st.caption(f"审查裁决 · {output['verdict']}")
                if selected.get("rationale") and selected["rationale"] != action["rationale"]:
                    st.caption(selected["rationale"])
            facts = entry.get("facts", {})
            if fact_ids:
                st.markdown("**选择依据与事实 ID**")
                st.json({key: facts.get(key) for key in dict.fromkeys(fact_ids)}, expanded=True)
            if action.get("evidence"):
                st.markdown("**证据路径**")
                st.code("\n".join(action["evidence"]))


def chart(pairs, threshold):
    limit = threshold * 1000
    points = [{"轮次": n, "配对差（µs）": pair["delta_ms"] * 1000,
               "状态": "超出阈值" if abs(pair["delta_ms"]) > threshold else "阈值内"} for n, pair in enumerate(pairs, 1)]
    axis = alt.X("轮次:O", title="A/B 轮次")
    band = alt.Chart(alt.Data(values=[{"下界": -limit, "上界": limit}])).mark_rect(color="#99c6d4", opacity=.28).encode(
        y=alt.Y("下界:Q", title="基线 − 候选（µs）"), y2="上界:Q")
    zero = alt.Chart(alt.Data(values=[{"零": 0}])).mark_rule(color="#7c8c99", strokeDash=[4, 4]).encode(y="零:Q")
    dots = alt.Chart(alt.Data(values=points)).mark_circle(size=95, opacity=1).encode(
        x=axis, y=alt.Y("配对差（µs）:Q", title="基线 − 候选（µs）"), color=alt.Color("状态:N", scale=alt.Scale(
            domain=["阈值内", "超出阈值"], range=["#16647d", "#a34a20"]), legend=None),
        tooltip=["轮次:O", alt.Tooltip("配对差（µs）:Q", format="+.3f"), "状态:N"])
    st.altair_chart((band + zero + dots).properties(height=208), width="stretch")


def show_scene(scene, plan, summary, source):
    name, baseline = scene["name"], plan["baseline"]
    candidate = scene.get("candidate", plan["candidate"])
    pairs = scene["ab"][baseline]
    runs = [run for pair in pairs for run in pair["runs"]]
    result = scene["comparisons"][baseline]
    with st.expander("测量质量"):
        st.write(result.get("quality", "历史归档未采集"))
    verdict = summary["task"].get("recommendations", {}).get(name, {}).get(baseline, {})
    st.subheader(SCENES.get(name, name))
    keys = scene.get("conditions", {}).get("tensor_layout", {}).get("k", {}).get("shape")
    layout = f"Q {scene['shape']} · KV {keys}" if keys else f"输入 {scene['shape']}"
    st.caption(f"{layout} · {scene['dtype']} · {len(pairs)} 轮 A/B")
    st.markdown(f"**{REASONS.get(verdict.get('deployment_reason'), result['verdict'])}**")
    cols = st.columns(2)
    for column, label, implementation in zip(cols, ("基线", "候选"), (baseline, candidate)):
        measurements = [run for run in runs if run["implementation"] == implementation]
        route = ", ".join(sorted({run.get("initialization", {}).get("actual_backend", implementation) for run in measurements}))
        latency = median(run["median_ms"] for run in measurements) * 1000
        column.metric(label, f"{latency:.2f} µs")
        column.caption(f"请求 `{implementation}` · 实际 `{route}`")
    correct = all(run["correctness"]["passed"] for run in runs)
    st.write(f"点估计 **{result['median_speedup']:.4f}×** · A/A 阈值 **±{result['threshold_ms'] * 1000:.3f} µs** · 正确性 **{'通过' if correct else '失败'}**")
    chart(pairs, result["threshold_ms"])
    st.caption("阴影为 A/A 阈值区间。圆点为各轮基线减候选的配对差。")
    rounds = {f"{phase.upper()} · {group} · 第 {i} 轮": pair["completion"]
              for phase in ("aa", "ab") for group, values in scene[phase].items() for i, pair in enumerate(values, 1)}
    with st.expander(f"{SCENES.get(name, name)} 原始配对"):
        round_key = st.selectbox("原始轮次", rounds, index=len(rounds) - 1, key=f"round_{name}")
        reference = rounds[round_key]
        st.code(reference)
        if st.button("读取原始样本", key=f"raw_{name}"):
            st.session_state[f"show_raw_{name}"] = (str(source), reference)
        if st.session_state.get(f"show_raw_{name}") == (str(source), reference):
            record, raw = read_round(source, reference)
            st.json({"completion": record, "runs": raw}, expanded=False)


def show_results(workbench):
    st.title("结果与证据")
    demo = st.query_params.get("source") == "demo"
    run_id = st.query_params.get("run")
    case = st.query_params.get("source_case")
    archived = next((bundle for entry, bundle in SOURCE_DEMOS.values() if entry == case), None)
    if not archived and run_id and not demo:
        packed = workbench.run_dir(run_id) / "evidence.zip"
        if packed.is_file():
            archived = packed
    if archived:
        from zipfile import BadZipFile
        from kernelagent.evidence.verify import open_source_evidence

        try:
            with open_source_evidence(archived) as (source, check):
                if not case and check["run_id"] != run_id:
                    raise ValueError("archive belongs to another run")
                st.success(f"归档核验通过 · {check['pairs']} 个配对")
                show_source_results(source, check["run_id"], archived)
        except (OSError, ValueError, KeyError, BadZipFile) as error:
            st.error(f"源码证据读取失败。{redact(str(error))}")
        return
    if not demo and not run_id:
        if st.button("打开实测演示", type="primary"):
            navigate("results", demo=True)
        st.caption("也可从已完成的任务打开结果。")
        with st.expander("SmolLM2 模型迁移实验"):
            relative = st.text_input("实验目录（相对于 results）", placeholder="study")
            if st.button("核验模型实验", disabled=not relative):
                from kernelagent.studies.model_transfer import verify_transfer

                root = Path("results").resolve()
                folder = (root / relative).resolve()
                try:
                    if not folder.is_relative_to(root):
                        raise ValueError("请使用 results 下的实验目录")
                    result = verify_transfer(folder)
                except (OSError, ValueError, KeyError) as error:
                    st.error(f"证据核验失败。{redact(str(error))}")
                    return
                st.write("采用域内补丁" if result["recommendation"] == "apply_in_domain" else "保留原实现")
                st.caption(f"预校准 {result.get('pilot_pairs', '历史归档未采集')} 对 · 正式 {result['pairs']} 对")
                if result.get("stop_reason"):
                    step = result["pilot"][-1]
                    st.warning(f"停止测量 · {step['reason']} · 经验噪声 {step['empirical_noise_ms']:.3f} ms")
                st.json(result, expanded=False)
        return
    try:
        source = Path(project_env("WORKBENCH_DEMO", str(DEMO))) if demo else workbench.run_dir(run_id)
        if not demo and workbench.read_job(run_id).get("kind") == "source":
            show_source_results(source, run_id)
            return
        with expanded_evidence(source) as folder:
            show_pair_results(folder, demo, str(source))
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        st.error(f"证据校验或读取失败。{redact(str(error))}")


def show_pair_results(source, demo, key):
    summary, decisions, check = read_results(source, verified_bundle=demo)
    plan = load_object(source / "plan.json")
    if check:
        st.success(f"已有实测证据 · SHA-256 核验通过 · {check['verified_files']} 个文件 · {check['pairs']} 个配对")
    else:
        st.info(f"本次运行 · {summary['run_id']}")
    conditions = summary["scenarios"][0]["conditions"]
    st.caption(f"{conditions['device']['name']} · PyTorch {conditions['runtime']['pytorch']} · CUDA {conditions['runtime']['cuda']}")
    columns = st.columns(len(summary["scenarios"]))
    for column, scene in zip(columns, summary["scenarios"]):
        with column.container(border=True):
            show_scene(scene, plan, summary, source)
    with st.expander("Agent 动作与审查"):
        timeline(decisions["decisions"], decisions["audit"], source)
    with st.expander("事实表与决策审计"):
        st.json({"事实表": decisions.get("facts", {}), "决策审计": decisions["audit"]}, expanded=False)
    if st.button("准备证据包", type="primary"):
        st.session_state["export"] = (key, export_zip(source, verified_bundle=demo))
    prepared = st.session_state.get("export")
    if prepared and prepared[0] == key:
        st.download_button("下载证据包 ZIP", prepared[1], file_name=f"KernelAgent-{summary['run_id']}.zip",
                           mime="application/zip", on_click="ignore")


def show_source_results(source, run_id, archived=None):
    summary = redact(load_object(source / "summary.json"))
    st.subheader(f"入口 · {summary['entry']}")
    with st.expander("测量质量与归因"):
        diagnostics = {f"{trial['candidate_id']} / {name}": row["quality"] for trial in summary.get("attempts", [])
                       for name, row in trial["measurements"].items() if "quality" in row}
        if diagnostics:
            st.json(diagnostics)
        else:
            st.caption("历史归档未采集或尚未执行正式测量")
        st.caption("Profiler 按追踪调用累计设备活动，正式延迟为无追踪 CUDA Events 单次调用。")
    banner = st.success if summary["recommended"] else st.warning
    banner(f"推荐 {summary['deployment']['config']['backend'].capitalize()} 执行" if summary.get("deployment")
           else "推荐补丁" if summary["recommended"] else "保留原实现")
    st.caption(summary["reason"])
    if data := summary.get("compiler"):
        st.subheader("执行后端与准备成本")
        st.write(f"请求 {data['policy']['request']} · 编译方案 {data['plans']}/{data['policy']['limit']} · "
                 f"确认执行 {data['confirmed']}/{data['prepares']} 次准备 · 准备与检查 {data['prepare_ms']:.1f} ms")
        st.caption(summary["selection"]["reason"])
        if summary["contract"] >= 7:
            from kernelagent.evidence.report import cost_notes

            for note in cost_notes(summary):
                st.write(note)
        else:
            st.caption("历史成本口径，仅记录已初始化后的准备成本。")
        if summary.get("deployment"):
            st.download_button("下载执行说明", (source / "deployment.json").read_bytes(), "deployment.json", "application/json")
    if "final_validation" in summary:
        st.subheader("输入与独立验证")
        if record := summary.get("intake"):
            show_inference(record["analysis"], record["request"]["constraints"])
            st.caption(f"入口依据 {record['request']['entry_reason']} · GPU 试运行 {len(record['attempts'])} 次 · 合成数值")
            st.json({"试运行与修复": record["attempts"], "模型":record["audit"]}, expanded=False)
        spec = summary["inputs"]
        st.dataframe([{"场景":c["name"],"用途":label,"输入":" · ".join(str(a.get("shape",a.get("scalar")))+a.get("dtype","") for a in c["args"]),
                       "估算字节":record["estimate"][c["name"]] if record else None}
                      for c,label in zip([*spec["scenarios"],spec["final"]],["可见测量","本地选择","独立盲测"])],hide_index=True)
        final = summary["final_validation"]
        label = {"passed":"独立验证通过", "failed":"独立验证失败，保留原实现",
                 "skipped_no_winner":"没有通过筛选的候选，未使用独立盲测输入"}
        st.write(label[final["status"]])
        st.json(final, expanded=False)
        st.download_button("下载输入规格", (source/"input-spec.json").read_bytes(), "inputs.json", "application/json")
    profiles = redact(load_object(source / "profile.json")["result"])
    captures = [case for case in summary["inputs"]["scenarios"] if "capture" in case]
    if captures:
        show_source_captures(captures, profiles)
    search = summary.get("search_version") == 2
    if search:
        show_candidate_comparison(source, summary)
        calibration_path = SOURCE_CALIBRATIONS.get(summary["entry"])
        if calibration_path:
            calibration = load_object(calibration_path)
            conditions = calibration["conditions"]
            hashes = ("source_sha256", "inputs_sha256")
            if all(conditions[key] == summary[key] for key in hashes) and any(
                    trial["candidate_sha256"] == conditions["candidate_sha256"] for trial in summary["attempts"]):
                with st.expander("已发布的独立计时复测", expanded=True):
                    st.caption(f"{conditions['runtime']['device']} · {len(calibration['run_ids'])} 次独立运行")
                    for label, result in calibration["scenarios"].items():
                        st.write(f"{label} · {result['verdict']}")
                        st.dataframe([{"run_id": row["run_id"], "原实现 µs": row["baseline_ms"] * 1000,
                                       "候选 µs": row["candidate_ms"] * 1000, "配对差 µs": row["median_delta_ms"] * 1000,
                                       "A/A 阈值 µs": row["threshold_ms"] * 1000, "加速比": row["speedup"], "判定": row["verdict"]}
                                      for row in result["runs"]], hide_index=True)
    else:
        st.subheader("整段函数的正确性与延迟")
        rows = []
        for case in summary["inputs"]["scenarios"]:
            name = case["name"]
            check = summary["correctness"].get(name)
            timing = summary["measurements"].get(name)
            rows.append({"场景": name, "输入": ", ".join(f"{arg['shape']} {arg['dtype']}" for arg in case["args"]),
                         "正确性": ("通过" if check["passed"] else "失败") if check else "未生成候选",
                         **{label: round(timing[key] * 1000, 3) if timing else None for label, key in
                            (("原实现 µs", "baseline_ms"), ("候选 µs", "candidate_ms"), ("A/A 阈值 µs", "threshold_ms"))},
                         "加速比": round(timing["speedup"], 3) if timing else None})
        st.dataframe(rows, hide_index=True)
    if summary["selection"].get("analysis"):
        from kernelagent.analysis.graph_report import graph_report

        st.subheader("计算图与优化机会")
        st.caption("节点与区域按每次调用均摊，CPU 范围含追踪开销。区域可能重叠，逻辑字节不代表显存流量。策略验证覆盖完整入口。")
        for scene in graph_report(summary, profiles).values():
            st.markdown(f"**{scene['title']}**")
            for note in scene["limitations"] + scene["materials"][:5]:
                st.caption(note)
            st.dataframe([{"节点":r["node"],"行":r["line"],"ATen":r["operator"],"GPU µs":r["activity_us"],
                           "Kernel µs":r["kernel_us"], "Kernel 数":r["kernels"], "CPU µs":r["cpu_scope_us"],
                           "输入形状":str(r["shapes"]), "证据":r["evidence"]} for r in scene["hotspots"][:15]],hide_index=True)
            if scene["opportunities"]:
                st.caption("排序依据 · " + scene["ranking_basis"])
                st.dataframe([{"排名":r["rank"],"方向":r["kind"],"源码行":str(r["lines"]), "依据":r["confidence"],
                               "区域 µs": r["activity_us_per_call"], "另计矩阵 µs": r.get("matrix_us_per_call"),
                               "逻辑 B": r["logical_bytes"], "可减少 B（假设）": r.get("potential_bytes"), "假设": r["benefit"],
                               "约束":r["constraints"], "策略与实测":str(r["trial_outcomes"]) if r["strategies"] else "无候选",
                               "已推荐":r["recommended"]} for r in scene["opportunities"]], hide_index=True)
            else:
                st.caption("当前证据未定位到可支持的优化区域。")
            with st.expander("张量布局、依赖、覆盖率与机会引用"):
                st.json(scene, expanded=False)
    remaining = [p for p in profiles if p["name"] not in summary["selection"].get("analysis", {})]
    if remaining:
        st.subheader("热点与源码位置")
    for profile in remaining:
        st.markdown(f"**{profile['name']}**")
        if profile["timing"] != "kineto_linked_activity_us":
            st.caption("历史归档未区分同名 CPU 和 GPU 标记，仅展示原口径。")
        if profile["limitation"]:
            st.caption(profile["limitation"])
        st.dataframe([{"行": row["line"], "表达式": row["expression"], "算子": row["operator"],
                       "CPU 范围 µs": row.get("cpu_us"), "设备活动 µs": row["cuda_us"], "Kernel 数": row.get("kernel_count"),
                       "次数": row["calls"], "事实 ID": row["id"]}
                      for row in profile["rows"][:15]], hide_index=True)
    if not search:
        with st.expander("主控决策与审查", expanded=True):
            st.json({"选择": summary["selection"], "审查": summary["review"]}, expanded=False)
        with st.expander("逐轮样本与正确性明细"):
            st.json({"正确性": summary["correctness"], "整段计时": summary["measurements"]}, expanded=False)
    patch = source / "patch.diff"
    if patch.is_file():
        if not search:
            st.subheader("源码改动")
            st.code(redact(patch.read_text(encoding="utf-8")), language="diff")
        if summary["recommended"]:
            st.download_button("下载推荐实现", (source / "candidate.py").read_bytes(), file_name="candidate.py", on_click="ignore")
            if patch.stat().st_size:
                st.download_button("下载推荐补丁", patch.read_bytes(), file_name="patch.diff", on_click="ignore")
    st.download_button("下载实验报告", redact((source / "report.md").read_text(encoding="utf-8")),
                       file_name="report.md", on_click="ignore")
    if st.button("准备源码证据包", type="primary"):
        st.session_state["source_export"] = (run_id, archived.read_bytes() if archived else export_source_zip(source))
    prepared = st.session_state.get("source_export")
    if prepared and prepared[0] == run_id:
        st.download_button("下载源码证据 ZIP", prepared[1], file_name=f"KernelAgent-source-{run_id}.zip", on_click="ignore")


def show_source_captures(captures, profiles):
    with st.expander("真实输入与官方参考", expanded=True):
        for case in captures:
            record = case["capture"]
            meta = record["workload"]
            reference = next(profile["capture_check"] for profile in profiles if profile["name"] == case["name"])
            st.markdown(f"**{case['name']}** · {meta['model']} · 第 {meta['layer']} 层")
            st.caption(f"模型版本 {meta['revision']} · 参考输出最大绝对误差 {reference['max_abs_error']:.6g}")
            if "output_max_abs_errors" in reference:
                st.caption("官方参考逐项误差 · " + " · ".join(f"{label} {error:.6g}" for label, error in
                           zip(meta["outputs"], reference["output_max_abs_errors"], strict=True)))
            st.link_button(meta["upstream_symbol"], meta["upstream_url"])
            st.json({"来源": meta, "参数": case["args"], "参考输出": record["output"]}, expanded=False)


def show_candidate_comparison(source, summary):
    from kernelagent.analysis.graph_report import candidates, timeline

    outcomes = {"measurement_unstable": "运行状态漂移", "measurement_insufficient_data": "测量样本不足", "passed": "通过验收", "within_noise": "收益未超过波动", "regression": "场景性能回退",
                "correctness_failed": "正确性失败", "untried": "未尝试", "proposal_rejected": "提案被拒绝",
                "keep_original": "建议保留原实现"}
    stops = {"measurement_unstable": "运行状态漂移，停止测量", "measurement_insufficient_data": "测量样本不足", "candidate_limit": "达到候选上限", "pair_budget": "剩余预算不足以完成另一候选", "all_candidates_attempted": "候选已全部尝试",
             "keep_original": "模型建议保留原实现", "all_proposals_rejected": "提案预算已用完，未通过静态检查",
             "no_eligible_candidate": "没有合法候选", "agent_stop": "模型停止探索，保留已完成的实验",
             "single_shot": "单轮调度完成", "revision_complete": "已完成配置直接对照",
             "direct_restart_failed": "直接对照重建失败", "calibration_failed": "预校准未通过"}
    outcomes.update(execution_unconfirmed="GPU 执行未确认", binary_mismatch="二进制身份不一致",
                    dispatch_mismatch="实际分派不符", recompiled="发生重编译", environment_unavailable="运行环境不可用",
                    compile_failed="编译失败", execution_failed="执行失败", not_amortized="调用次数不足以摊销准备成本", measurement_path_changed="执行路径发生变化",
                    insufficient="验证或成本证据不足", restart_failed="恢复后执行验证失败")
    stops["measurement_path_changed"] = "稳态期间发生重编译或分派变化"
    st.subheader("候选对照")
    reason = summary["stop"]
    stop = stops.get(reason, outcomes.get(reason, reason))
    st.caption(f"{stop} · 剩余 {summary['remaining_budget']} 对 · 取最差场景排名，指定调用次数时计入编译准备")
    attempts = {row["candidate_id"]: row for row in summary["attempts"]}
    cases = {case["name"]: ", ".join(f"标量 {arg['scalar']}" if "scalar" in arg else f"{arg['shape']} {arg['dtype']}"
                                        for arg in case["args"]) for case in summary["inputs"]["scenarios"]}
    rows = []
    if freeze := summary.get("freeze"):
        st.subheader("搜索历程")
        st.dataframe(list(timeline(summary)), hide_index=True)
        st.caption(f"{freeze['search']} · Visible 搜索封存后筛选 {len(freeze['shortlist'])} 项 · "
                   f"预留 {freeze['reserved']} 对，释放 {summary['released']} 对。未筛选的场景显示为 —。")
        st.json(summary["feedback"], expanded=False)
    items = [dict(item) for item in candidates(summary)]
    details = {item["id"]: item for item in items}
    if plan := summary.get("proposal"):
        st.caption("隐藏验证场景 · " + ", ".join(plan["holdouts"]))
        for choice in summary["choices"]:
            if patch := choice.get("proposal"):
                details[choice["candidate_id"]].update(lines=[patch["start_line"], patch["end_line"]], cuda_us_by_case={})
    for item in items:
        trial = attempts.get(item["id"])
        if "lines" not in item:
            continue
        verdict = outcomes[trial["outcome"] if trial else "untried"]
        if freeze and trial and trial["outcome"] == "passed" and "selection" not in trial["correctness"]:
            verdict = "仅 Visible 通过，未筛选"
        if item["id"] == summary["selected"]:
            verdict = "推荐编译执行" if summary.get("deployment") else "推荐补丁"
        elif item["id"] == summary.get("final_validation",{}).get("candidate_id"):
            verdict = "部署检查未通过" if summary.get("deployment_failure") else "独立验证失败"
        elif item["id"] == summary["review"]["withheld"]:
            verdict = "审查暂缓推荐"
        elif trial and trial["outcome"] == "passed" and summary["selected"]:
            verdict = "通过验收，排序靠后"
        for label in cases:
            hotspot = item["cuda_us_by_case"].get(label)
            result = trial["measurements"].get(label, {}) if trial else {}
            record = trial["correctness"].get(label, {}) if trial else {}
            check = record.get("passed")
            execution = record.get("execution", {})
            costs = trial.get("economics", {}).get(label, {}) if trial else {}
            rows.append({"候选": item["id"], "来源": item.get("origin", item["strategy"]), "策略": item["strategy"],
                         "执行": execution.get("actual") or ("未确认" if execution else "Eager" if record else "—"),
                         "首次调用 ms": execution.get("first_ms"),
                         "已初始化持平次数": costs.get("break_even_calls"), "严格获益次数": costs.get("profitable_calls"),
                         "原因": record.get("reason"),
                         "测量质量": result.get("quality", {}).get("status", "—"), "源码行": f"{item['lines'][0]}–{item['lines'][1]}", "场景": label, "输入": cases[label],
                         "热点 µs": round(hotspot, 3) if hotspot is not None else None,
                         "正确性": "通过" if check else "失败" if check is False else "—",
                         "最大绝对误差": record.get("max_abs_error"),
                         "原实现 µs": round(result["baseline_ms"] * 1000, 3) if result else None,
                         "候选 µs": round(result["candidate_ms"] * 1000, 3) if result else None,
                         "A/A 阈值 µs": round(result["threshold_ms"] * 1000, 3) if result else None,
                         "加速比": round(result["speedup"], 3) if result else None,
                         "场景判定": result.get("verdict", "—"), "结论": verdict})
    st.dataframe(rows, hide_index=True)
    for choice, trial in zip(summary["choices"], summary["attempts"], strict=True):
        with st.expander(f"候选证据 · {trial['candidate_id']}"):
            st.caption(f"{trial['folder']} · GPU 配对 {sum(len(row['pairs']) for row in trial['measurements'].values())}")
            item = details[trial["candidate_id"]]
            st.write(item.get("hypothesis", item["strategy"]))
            st.caption(" · ".join(item.get("opportunities", [])) + " " + item.get("risk", ""))
            if "proposal" in choice:
                audit = choice["audit"]
                st.caption(f"来源 · {audit['source']} · {audit['model']}" if audit else choice["reason"])
                if refs := (audit or {}).get("output", {}).get("execution_fact_ids"):
                    st.caption("引用执行事实 · " + ", ".join(refs))
                if patch := choice["proposal"]:
                    st.write(patch["hypothesis"])
                    st.caption("引用热点 · " + ", ".join(patch["fact_ids"]))
                else:
                    if reason := choice.get("keep_original"):
                        st.info(reason)
                    else:
                        st.error(audit.get("detail") or audit["reason"])
                    st.write("此提案消耗 0 个 GPU 配对。")
                    continue
            for case in summary["inputs"]["scenarios"]:
                capture = case.get("capture")
                check = trial["correctness"].get(case["name"])
                if capture and "tuple" in capture["output"] and check["passed"]:
                    errors = zip(capture["workload"]["outputs"], check["output_max_abs_errors"], strict=True)
                    st.caption(f"{case['name']} 候选逐项误差 · " + " · ".join(f"{label} {error:.6g}" for label, error in errors))
            st.json({"排序决策": choice, "正确性": trial["correctness"], "测量": trial["measurements"]}, expanded=False)
            st.caption("正式推荐" if trial["candidate_id"] == summary["selected"] else "实验候选 · 未获推荐")
            for path in (source / "original.py", source / trial["folder"] / "candidate.py"):
                st.code(redact(path.read_text(encoding="utf-8")), language="python")
            diff = (source / trial["folder"] / "patch.diff").read_text(encoding="utf-8")
            if diff:
                st.code(redact(diff), language="diff")
            else:
                st.caption("源码保持不变，仅比较执行后端。")
    with st.expander("候选筛选、成本与审查"):
        st.json({"筛选": summary["selection"], "成本": summary["costs"], "审查": summary["review"]}, expanded=False)
