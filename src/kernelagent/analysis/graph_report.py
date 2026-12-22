"""Presentation shared by the source CLI, Markdown and Streamlit."""

from collections import Counter

from kernelagent.analysis.graph import VERSION


HOTSPOT_FIELDS = ("node", "line", "operator", "expression", "activity_ids", "shapes", "calls", "gpu_span_us")
MATERIALS = {"copy": "独立复制", "layout": "布局物化", "cast": "精度转换", "roundtrip": "类型往返，需保留中间舍入"}


def candidates(summary):
    rows = list(summary["selection"]["eligible"])
    known = {r["id"] for r in rows}
    for fact in summary.get("feedback", ()):
        if fact["candidate_id"] not in known:
            rows.append(dict(fact, id=fact["candidate_id"], cuda_us_by_case={}))
    return rows


def timeline(summary):
    for index, (choice, fact, trial) in enumerate(zip(summary["choices"], summary["feedback"], summary["attempts"], strict=True), 1):
        d = choice["decision"]
        yield {"turn": index, "candidate": fact["candidate_id"], "origin": fact["origin"], "strategy": fact["strategy"],
               "parent": d["parent"], "action": d["action"], "visible": fact["outcome"], "outcome": trial["outcome"],
               "available_before": d["available"], "reserved_before": d["reserved"], "best_before": d["best"]}


def graph_report(summary, profiles):
    """One presentation contract for the CLI, Markdown and the workbench."""
    analysis = summary["selection"].get("analysis", {})
    trials = {t["candidate_id"]: t for t in summary["attempts"]}
    implementations = candidates(summary)
    report = {}
    for profile in profiles:
        name = profile["name"]
        if name not in analysis:
            continue
        scene = analysis[name]
        graph = profile["graph"]
        repeats = scene["repeats"]
        totals = scene["coverage"]["all"]
        ratio = totals["time_fraction"]
        fraction = "未知" if ratio is None else f"{ratio:.1%}"
        status = "完整" if scene["complete"] else "降级（仅算子热点）"
        operators = (
            Counter(scene["operators"]) if scene["complete"] else Counter(row["operator"] for row in profile["rows"])
        )
        top = ", ".join(op for op, _ in operators.most_common(3))
        title = (
            f"{name} · {status} · {len(graph.get('nodes', []))} 个操作 · GPU 活动关联 "
            f"{totals['linked']}/{totals['count']} · 时间覆盖 {fraction} · {repeats} 次追踪 · {top}"
        )
        materials = []
        for ref, fact in scene.get("values", {}).items():
            if "materialization" not in fact:
                continue
            m = fact["materialization"]
            detail = MATERIALS[m["kind"]]
            output = "，保留输出存储" if m["output_storage"] else ""
            materials.append(f"{ref} · {detail} · {m['from_dtype']} → {m['to_dtype']} · {fact['bytes']} B{output}")
        hot = []
        for row in profile["rows"]:
            hot.append(
                {
                    **{key: row[key] for key in HOTSPOT_FIELDS},
                    "activity_us": row["cuda_us"] / repeats if row["cuda_us"] is not None else None,
                    "kernel_us": row["kernel_us"] / repeats if row["kernel_us"] is not None else None,
                    "kernels": row["kernel_count"] / repeats if row["kernel_count"] is not None else None,
                    "cpu_scope_us": row["cpu_us"] / repeats,
                    "evidence": row["id"],
                }
            )
        # One strategy may cover several overlapping regions. Its benchmark
        # measured the full entry and is referenced once, never split across regions.
        checks = {}
        for key, trial in trials.items():
            if name in trial["correctness"]:
                checks[key] = {
                    "correct": trial["correctness"][name]["passed"],
                    "verdict": trial["measurements"].get(name, {}).get("verdict"),
                    "outcome": trial["outcome"],
                    "evidence": trial["folder"] + "/attempt.json",
                }
        items = []
        for rank, item in enumerate(scene["opportunities"], 1):
            strategies = [c["id"] for c in implementations if item["id"] in c.get("opportunities", ())]
            outcomes = {key: trials[key]["outcome"] if key in trials else "untried" for key in strategies}
            items.append(
                {
                    **item,
                    "strategies": strategies,
                    "rank": rank,
                    "trial_outcomes": outcomes,
                    "recommended": summary["selected"] in outcomes,
                    "implementation": "linked" if outcomes else "no_eligible_rewrite",
                }
            )
        report[name] = {
            **scene,
            "title": title,
            "ranking_basis": (
                "证据完整性、输出存储约束、受影响活动占比、数值风险、理论可减少提交与物化、稳定 ID"
                if profile.get("graph_version") == VERSION
                else "证据完整性、已有策略、受影响活动占比、数值风险、理论可减少提交、逻辑字节、稳定 ID"
            ),
            "entry_checks": checks,
            "materials": materials,
            "hotspots": hot,
            "opportunities": items,
            "graph": graph,
            "activities": profile["activities"],
            "graph_version": profile.get("graph_version", 1),
            "capture_ms": profile["capture_ms"],
        }
    return report


def graph_lines(report):
    for scene in report.values():
        yield scene["title"]
        yield scene["ranking_basis"]
        yield from scene["limitations"]
        yield from scene["materials"][:5]
        for row in scene["hotspots"][:3]:
            if row["activity_us"] is not None and row["activity_us"] > 0:
                yield f"- {row['node']} L{row['line']} {row['operator']} · {row['activity_us']:.3f} μs/次 · {row['evidence']}"
        if not scene["opportunities"]:
            yield "当前证据未定位到可支持的优化区域。"
        for item in scene["opportunities"][:5]:
            cost = item["activity_us_per_call"]
            label = "未知" if cost is None else f"{cost:.3f} μs/次"
            if item.get("matrix_us_per_call") is not None:
                label += f"（另计矩阵 {item['matrix_us_per_call']:.3f} μs/次）"
            strategies = ", ".join(f"{k} ({v})" for k, v in item["trial_outcomes"].items()) or "无适用规则"
            yield (
                f"- {item['rank']}. {item['id']} · L{item['lines']} · {item['confidence']} · {label} · "
                f"{item['benefit']} · {item['constraints']} · {strategies}"
            )
