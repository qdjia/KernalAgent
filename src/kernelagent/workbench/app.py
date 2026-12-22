import streamlit as st
from uuid import uuid4
from kernelagent import project_env
from kernelagent.benchmarking.experiment import load_object
from kernelagent.workbench.forms import show_new, show_source_form
from kernelagent.workbench.navigation import PAGES, job_label, navigate
from kernelagent.workbench.results import DISPOSITIONS, show_results, timeline
from kernelagent.evidence.archive import redact
from kernelagent.workbench.service import Workbench


STATUSES = {"running": ("运行中", "info"), "recoverable": ("可恢复", "warning"),
            "finished": ("已完成", "success"), "failed": ("失败", "error")}
NODES = {"plan": "核对计划", "decide": "选择下一步", "execute_pair": "执行 CUDA 配对",
         "evaluate": "计算统计事实", "report": "生成报告"}


@st.fragment(run_every=1.5)
def poll_run(workbench, run_id):
    try:
        value = workbench.status(run_id)
    except (OSError, RuntimeError, ValueError, ImportError) as error:
        st.error(redact(str(error)))
        return
    if value["status"] != "running":
        st.rerun()
    show_run_state(workbench, run_id, value)


def show_run_state(workbench, run_id, value):
    job, task = value["job"], value["task"] or {}
    status, banner = STATUSES[value["status"]]
    getattr(st, banner)(status)
    if job.get("error"):
        explanation = "GPU 正由另一个任务测量，可稍后续跑。" if "gpu-benchmark.lock" in job["error"] else job["error"]
        st.caption(explanation)
    st.code(run_id)
    st.caption(f"{job_label(job)} · {job['mode']} · {job['goal']}")
    completed = task.get("completed_pairs", 0)
    metrics = st.columns(3)
    metrics[0].metric("已完成配对", completed)
    metrics[1].metric("剩余配对预算", task.get("remaining_budget", job["budget"] - completed))
    metrics[2].metric("已提交到磁盘", value["committed"])
    if value["committed"] > completed:
        st.warning("已有配对结果提交，检查点尚未入账。续跑会核验并复用该配对。")
    if task.get("next_nodes"):
        st.write("下一步 · " + " → ".join(NODES.get(node, node) for node in task["next_nodes"]))
        if pending := task.get("pending_action"):
            st.code(pending["action_id"])
    elif value["status"] == "running":
        stage = {"inferring_inputs": "推断输入约束", "probing_inputs": "GPU 试运行",
                 "repairing_inputs": "调整输入并复测", "inputs_frozen": "实验输入已冻结",
                 "final_validation": "独立验证已选补丁", "profiling": "执行入口并定位热点", "selecting": "选择优化位置", "checking": "验证候选正确性",
                 "benchmarking": "测量整段入口函数", "reviewing": "审查测量与结论"}.get(task.get("stage"), "Worker 正在初始化。")
        st.caption(stage)
        if job.get("generation"):
            st.caption(f"生成策略 · {job['generation']} · {'允许模型提案' if job.get('proposal') else '本地生成'}")
    if task.get("attempts"):
        st.json(task["attempts"], expanded=False)
    if value["status"] == "recoverable" and st.button("续跑此任务", type="primary"):
        try:
            workbench.resume(run_id)
            st.rerun()
        except (OSError, RuntimeError, ValueError) as error:
            st.error(redact(str(error)))
    if value["status"] == "finished" and st.button("查看分场景结果", type="primary"):
        navigate("results", run_id)
    if job.get("kind") == "source":
        if task:
            st.write(f"已复用配对 · {task.get('reused_pairs', 0)}")
            if job.get("search_version") == 2:
                validated = "、".join(task.get("validated_candidates", [])) or "暂无"
                st.write(f"当前候选 · {task.get('current_candidate') or '—'} · 已尝试 {task.get('attempted_candidates', 0)}/{job['max_candidates']} · 通过验收 {validated}")
        for file, title in (("profile.json", "热点证据"), ("selection.json", "策略与主控审计")):
            path = workbench.run_dir(run_id) / file
            if path.is_file():
                with st.expander(title):
                    st.json(redact(load_object(path)["result"]), expanded=False)
        return
    st.subheader("动作时间线")
    timeline(task.get("decisions", []), task.get("audit", []), workbench.run_dir(run_id), task.get("verified", {}))
    if task.get("verified"):
        with st.expander("已完成配对明细"):
            st.dataframe([{"配对": pair.removeprefix(run_id + "/"), "状态": DISPOSITIONS.get(ref["disposition"], ref["disposition"]),
                           "证据": ref["completion"]} for pair, ref in task["verified"].items()], hide_index=True)


def show_runs(workbench):
    st.title("运行记录")
    history = workbench.history()
    if not history:
        st.info("还没有浏览器提交的任务。")
        return
    ids = [job["run_id"] for job in history]
    selected = st.query_params.get("run", ids[0])
    if selected not in ids:
        st.error("当前工作台没有这个 run_id。")
        selected = ids[0]
    if len(ids) > 1:
        labels = {job["run_id"]: f"{job_label(job)} · {job['run_id']}" for job in history}
        chosen = st.selectbox("选择运行", ids, index=ids.index(selected), format_func=labels.get)
        if chosen != selected:
            navigate("runs", chosen)
    try:
        value = workbench.status(selected)
        if value["status"] == "running":
            poll_run(workbench, selected)
        else:
            show_run_state(workbench, selected, value)
    except (OSError, RuntimeError, ValueError, ImportError) as error:
        st.error(redact(str(error)))


def main():
    st.set_page_config(page_title="KernelAgent 实验工作台", layout="wide")
    st.html("""<style>
        .block-container {max-width: 1260px; padding-top: 3.2rem; padding-bottom: 4rem;}
        h1, h2, h3 {letter-spacing: -.025em;}
        [data-testid="stMetricValue"] {font-variant-numeric: tabular-nums;}
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2 {padding-top: .15rem;}
        [data-testid="stVerticalBlockBorderWrapper"] {border-radius: 12px;}
        [data-testid="stAppDeployButton"] {display: none;}
    </style>""")
    workbench = Workbench(project_env("WORKBENCH_ROOT", "results/w"))
    page = st.query_params.get("page", "source")
    with st.sidebar:
        st.header("KernelAgent")
        st.caption("CUDA 实验工作台")
        for key, label in PAGES.items():
            if st.button(label, type="primary" if page == key else "secondary", width="stretch"):
                navigate(key, st.query_params.get("run") if key in ("runs", "results") else None)
        st.divider()
        if st.button("打开实测演示", width="stretch", key="demo_nav"):
            navigate("results", demo=True)
    if page == "runs":
        show_runs(workbench)
    elif page == "results":
        show_results(workbench)
    else:
        if "draft" not in st.query_params:
            st.query_params["draft"] = uuid4().hex
        if page == "source":
            show_source_form(workbench)
        else:
            show_new(workbench)
main()
