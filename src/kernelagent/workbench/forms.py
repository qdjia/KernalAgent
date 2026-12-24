import streamlit as st
from kernelagent.agent.model_api import MODES
from kernelagent.workbench.navigation import PLAN_LABELS, SCENES, navigate
from kernelagent.evidence.archive import redact
from kernelagent.workbench.service import SOURCE_DEMOS, preview_plan, read_source_example


GOALS = {"attention": {"优先 Decode": "优先评估单 token Decode，证据不足时允许追加一个配对。",
                       "优先 Prefill": "优先评估 Prefill。根据配对差和噪声阈值判断是否更换后端。"},
         "softmax": {"优先 ResNet-18": "优先评估 ResNet-18 logits 上的 Softmax 候选。",
                     "优先合成输入": "优先评估合成输入上的 Softmax 候选。"}}


def show_inference(info, constraints):
    st.dataframe([{"参数": name, "类型": "标量" if "scalar" in arg else "Tensor",
                   "Shape / 值": str(arg.get("shape", arg.get("scalar"))), "Dtype": arg.get("dtype", "Python"),
                   "来源": "用户约束" if name in constraints else "源码 / 推断",
                   "依据": str(constraints.get(name, arg.get("distribution", "运算约束与合成假设")))}
                  for name, arg in zip(info["parameters"], info["args"])], hide_index=True)
    with st.expander("推断依据与未决条件"):
        st.json({k:info[k] for k in ("hard","assumptions","unresolved","estimated_bytes")})


def show_source_form(workbench):
    import json

    from kernelagent.optimization.rules import find_rewrites
    from kernelagent.capture.replay import MAX_INPUT_SPEC
    from kernelagent.runtime.inputs import validate_inputs
    from kernelagent.agent.search import search_budget

    st.title("优化源码")
    st.caption("上传可信的单文件 PyTorch CUDA 推理代码。工作台会在独立进程执行该文件。")
    from kernelagent.analysis.inference import AUTO_SCHEDULE, entries, preview_inputs

    selection = st.radio("输入来源", ("上传源码与输入", "粘贴源码", *SOURCE_DEMOS), horizontal=True)
    syntax = inputs_text = entry = None
    constraints = None
    assist = False
    example = selection in SOURCE_DEMOS
    if example:
        entry, bundle = SOURCE_DEMOS[selection]
        if st.button("查看已核验的归档结果", key="source_archive"):
            navigate("results", source_case=entry)
        syntax, inputs_text = read_source_example(bundle)
        filename = f"{entry}.py"
    else:
        filename = "operator.py"
        if selection == "粘贴源码":
            syntax = st.text_area("Python 源码", height=210)
        elif upload := st.file_uploader("PyTorch 源码", type="py"):
            if upload.size > 128 * 1024:
                st.error("源码超过 128 KiB")
                return
            try:
                syntax = upload.getvalue().decode("utf-8-sig")
            except UnicodeError:
                st.error("请使用 UTF-8 源码")
                return
            filename = upload.name
        method = st.selectbox("输入模式", ["自动推断", "补充约束", "专家 JSON / 真实捕获"])
        try:
            options = entries(syntax) if syntax else {}
            if syntax:
                if len(options)>1:
                    entry = st.selectbox("选择入口", list(options), index=None, format_func=options.get)
                    if not entry:
                        return
                elif options:
                    st.caption("发现入口 · " + next(iter(options.values())))
            if method == "补充约束":
                constraints = json.loads(st.text_input("参数约束 JSON", "{}", help='例如 {"x":{"shape":[5,32],"dtype":"float16"}}'))
            elif method.startswith("专家"):
                inputs = st.file_uploader("样例输入规格", type="json")
                if not inputs:
                    return
                if inputs.size > MAX_INPUT_SPEC:
                    raise ValueError("输入规格超出大小限制")
                inputs_text = inputs.getvalue().decode("utf-8-sig")
                entry = st.text_input("入口函数名", entry or next(iter(options), ""))
        except (ValueError, SyntaxError) as error:
            st.error(redact(str(error)))
            return
    goal = st.text_input("优化目标", "保持输出一致，降低整段入口函数的 CUDA 延迟")
    mode = st.selectbox("候选排序与审查", MODES, index=MODES.index("rules"),
                        help="仅控制排序和审查。输入建议和补丁生成需分别授权。")
    if inputs_text is None:
        assist = st.checkbox("授权向模型发送源码及目标，辅助推断一次")
    budget_cols = st.columns(2)
    attempts = budget_cols[0].number_input("最多尝试候选", min_value=1, max_value=16, value=2)
    budget_text = budget_cols[1].text_input("配对预算", placeholder="留空则按候选上限分配")
    generation = st.radio("本地生成策略", ["graph", "rules", "local"], horizontal=True,
                          format_func={"graph":"规则与图引导生成", "rules":"仅已有规则", "local":"仅图引导生成"}.get)
    backend = st.radio("候选执行后端", ["eager", "auto", "inductor", "triton"], horizontal=True,
                       help="auto 考虑图生成、源码改写与编译。triton 只测试从计算图生成的逐元素融合实现。参照始终为 Eager。")
    compile_budget = calls = None
    kernel_search = None
    if backend in ("auto", "triton"):
        kernel_search = st.radio("Triton 调度", ["single", "feedback"], horizontal=True,
                                 help="默认只测 256。可选反馈仅在可见证据支持时修订一次。")
    calibrate = backend == "triton" and st.checkbox("预校准计时批量（仅 Visible Eager，额外最多 4 对 A/A）")
    agent = None
    if backend in ("auto", "triton") and mode == "rules" and not assist:
        agent = st.selectbox("授权发送源码和可见 GPU 事实", [None, "planner", "feedback"],
                             format_func={None: "仅本地", "planner": "一次模型规划", "feedback": "规划加一次可选反馈"}.get)
    if backend != "eager":
        left, right = st.columns(2)
        compile_budget = left.number_input("最多编译方案", 0, 16, value=None, placeholder="单轮 1，反馈 2")
        calls = right.number_input("每种输入预计调用次数", min_value=1, value=None, placeholder="留空仅给条件式建议")
    search = st.radio("搜索协议", ["static", "staged", "feedback"] if backend == "eager" else ["feedback", "staged"], horizontal=True,
                      format_func={"static":"原协议", "staged":"先封存再筛选", "feedback":"可见反馈迭代"}.get)
    trace = search == "feedback" and st.checkbox("收益不明确且可继续搜索时，额外追踪一次可见执行")
    model_proposal = not agent and st.checkbox("授权模型根据可见图证据生成补丁", help="向配置的模型发送源码和可见场景的布局及热点")
    holdouts = st.text_input("隐藏验证场景", placeholder="例如 held_out，多个名称用逗号分隔") if inputs_text else ""
    trusted = st.checkbox("我信任并允许运行这份源码")
    ready = False
    if syntax:
        try:
            if inputs_text is None:
                info = preview_inputs(syntax, entry, constraints or {})
                display_entry = info["entry"]
                spec = AUTO_SCHEDULE
                show_inference(info, constraints or {})
                st.caption("静态预览 · 尚未运行 GPU。visible 和 selection 参与测量，final 仅用于确认已选补丁。")
            else:
                spec = validate_inputs(json.loads(inputs_text), syntax, entry)
                if search != "static" and "final" not in spec:
                    raise ValueError("分阶段搜索需要自动输入或 visible、selection 和 final 三组独立输入。")
                display_entry = entry
            limits, compile_budget, warning = search_budget(
                spec, attempts, int(budget_text) if budget_text.strip() else None, compile_budget, kernel_search)
            regions = find_rewrites(syntax, display_entry)
            positions = "、".join(f"{row.rule} 第 {row.first}–{row.last} 行" for row in regions)
            st.caption(f"静态匹配 {len(regions)} 处 {positions}。每个完整候选需 {limits['pairs_per_candidate']} 对，总预算 {limits['pair_budget']} 对。"
                       "启动后结合实际热点确认候选。")
            if warning:
                st.info(warning)
            for case in spec["scenarios"]:
                if record := case.get("capture"):
                    st.caption(f"{case['name']} · {record['workload']['model']} · {case['args'][0].get('shape', '标量')}")
            ready = True
        except (SyntaxError, ValueError, MemoryError) as error:
            st.error(redact(str(error)))
    if st.button("开始源码优化", type="primary", disabled=not (ready and trusted)):
        try:
            job = workbench.submit_source(st.query_params["draft"], filename, syntax, inputs_text, entry, goal, mode,
                                          backend=backend, compile_budget=compile_budget, expected_calls=calls,
                                          kernel_search=kernel_search, calibrate=calibrate, agent=agent,
                                          max_candidates=attempts, pair_budget=limits["pair_budget"], model_proposal=model_proposal,
                                          constraints=constraints, assist=assist, generation=generation, search=search, execution_feedback=trace,
                                          holdouts=[item.strip() for item in holdouts.split(",") if item.strip()])
            navigate("runs", job["run_id"])
        except (OSError, RuntimeError, SyntaxError, ValueError) as error:
            st.error(redact(str(error)))


def show_new(workbench):
    st.title("新建实验")
    plan_key = st.radio("实验计划", PLAN_LABELS, format_func=PLAN_LABELS.get, horizontal=True)
    goal_choice = st.selectbox("实验目标", [*GOALS[plan_key], "自定义"], key=f"goal_{plan_key}")
    goal = st.text_area("自定义目标", max_chars=600) if goal_choice == "自定义" else GOALS[plan_key][goal_choice]
    mode_col, budget_col = st.columns(2)
    mode = mode_col.selectbox("决策策略", MODES, index=MODES.index("adaptive"))
    budget = budget_col.number_input("总配对预算", min_value=0, step=1, value=13)
    try:
        preview = preview_plan(plan_key)
    except (OSError, ValueError) as error:
        st.error(f"计划校验失败。{redact(str(error))}")
        return
    first, second = st.columns(2)
    first.metric("初始配对", preview["initial"])
    second.metric("剩余补测预算", max(0, budget - preview["initial"]))
    cols = st.columns(len(preview["scenarios"]))
    for col, scene in zip(cols, preview["scenarios"]):
        with col.container(border=True):
            st.subheader(SCENES.get(scene["name"], scene["name"]))
            key_shape = f" · KV {scene['key_shape']}" if scene["key_shape"] else ""
            st.caption(f"{scene['shape']}{key_shape} · {scene['dtype']}")
            st.markdown(f"**{scene['baseline']}** → **{scene['candidate']}**")
            st.write(f"输入来源 · {scene['input']}")
            if scene["backends"]:
                with st.expander("后端探测"):
                    for name, probe in scene["backends"].items():
                        detail = probe.get("actual_backend") if probe["supported"] else probe.get("reason", "未通过验证")
                        st.write(f"{'可用' if probe['supported'] else '不可用'} · `{name}` · {detail}")
            if scene["input_sha256"]:
                with st.expander("输入指纹"):
                    st.code(scene["input_sha256"])
    if budget < preview["initial"]:
        st.error(f"总预算至少需要 {preview['initial']} 对，当前为 {budget} 对。")
    if st.button("启动实验", type="primary", disabled=budget < preview["initial"] or not goal.strip()):
        try:
            job = workbench.submit(st.query_params["draft"], plan_key, goal, mode, budget)
            navigate("runs", job["run_id"])
        except (OSError, RuntimeError, ValueError) as error:
            st.error(redact(str(error)))
