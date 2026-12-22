import streamlit as st
from uuid import uuid4


PAGES = {"source": "优化源码", "new": "新建实验", "runs": "运行记录", "results": "结果与证据"}
PLAN_LABELS = {"attention": "Attention · SmolLM2", "softmax": "Softmax · 合成与 ResNet-18"}
SCENES = {"prefill": "Prefill", "decode": "Decode", "synthetic": "Synthetic", "resnet18": "ResNet-18"}


def navigate(page, run=None, demo=False, source_case=None):
    params = {"page": page}
    if run:
        params["run"] = run
    if demo:
        params["source"] = "demo"
    if source_case:
        params["source_case"] = source_case
    if page in ("new", "source"):
        params["draft"] = uuid4().hex
    st.query_params.from_dict(params)
    st.rerun()


def job_label(job):
    return f"源码 · {job['filename']}" if job.get("kind") == "source" else PLAN_LABELS[job["plan_key"]]
