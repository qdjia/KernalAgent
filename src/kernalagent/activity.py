"""Kineto Chrome events. Link device work by launch identity, never by GPU timestamps."""
import json
import sys
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory, gettempdir


@contextmanager
def capture_trace():
    import torch

    activity = torch.profiler.ProfilerActivity
    with ExitStack() as stack:
        trace, failure = None, None
        if torch.cuda.is_available():
            try:
                trace = stack.enter_context(torch.profiler.profile(activities=[activity.CPU, activity.CUDA]))
            except (RuntimeError, OSError) as error:
                failure = f"CUDA profiler unavailable: {error}"
        if trace is None:
            trace = stack.enter_context(torch.profiler.profile(activities=[activity.CPU]))
        yield trace, failure


def export_trace(trace):
    # Kineto opens narrow paths on Windows. A relative ASCII name works even in a Unicode cwd.
    relative = sys.platform == "win32" and not gettempdir().isascii()
    try:
        directory = TemporaryDirectory(dir="." if relative else None, prefix="ka-trace-")
    except OSError as error:
        raise RuntimeError(f"Cannot create a writable Kineto export directory: {error}") from error
    with directory as temp:
        path = Path(temp) / "trace.json"
        trace.export_chrome_trace(str(path.relative_to(Path.cwd()) if relative else path))
        if not path.is_file() or not path.stat().st_size:
            raise RuntimeError(f"Kineto did not produce a Chrome trace at {path}")
        return path.read_bytes()


def read_trace(trace, names):
    return attribute(json.loads(export_trace(trace))["traceEvents"], names)


def attribute(events, names):
    """Inclusive per named scope. Each raw activity belongs at most once to any scope."""
    groups = defaultdict(list)
    device = []
    for event in events:
        if event.get("ph") != "X":
            continue
        category = event.get("cat")
        if category in ("user_annotation", "cpu_op", "cuda_runtime", "cuda_driver"):
            groups[event["pid"], event["tid"]].append(event)
        elif category in ("kernel", "gpu_memcpy", "gpu_memset"):
            device.append(event)

    scopes = {}
    external, launches = {}, {}
    for group in groups.values():
        stack = []
        for event in sorted(group, key=lambda e: (e["ts"], -e["dur"])):
            start, duration = event["ts"], event["dur"]
            end = start + duration
            while stack and (stack[-1][0] <= start or stack[-1][0] < end):
                stack.pop()
            if stack and stack[-1][1]:
                scopes[stack[-1][1]]["cpu_self_us"] -= duration
            label = event["name"] if event["cat"] == "user_annotation" and event["name"] in names else None
            if label:
                row = scopes.setdefault(label, {"calls": 0, "cpu_us": 0, "cpu_self_us": 0, "activity_ids": []})
                row["calls"] += 1
                if not any(parent == label for _, parent in stack):
                    row["cpu_us"] += duration
                row["cpu_self_us"] += duration
            stack.append((end, label))
            tags = {key for _, key in stack if key}
            args = event.get("args", {})
            if "correlation" in args:
                launches[args["correlation"]] = tags
            if "External id" in args and event["cat"] in ("cpu_op", "user_annotation"):
                external[args["External id"]] = tags

    records = []
    unlinked = 0
    for i, event in enumerate(device):
        args = event.get("args", {})
        tags = launches.get(args.get("correlation"), external.get(args.get("External id")))
        if tags is None:
            unlinked += 1
        else:
            for label in tags:
                scopes[label]["activity_ids"].append(i)
        records.append({"kind": event["cat"], "name": event["name"], "stream": event["tid"],
                        "correlation": args.get("correlation"), "start_us": event["ts"], "duration_us": event["dur"]})
    limitation = ("No CUDA activity recorded" if not records else
                  f"{unlinked} device events lack CPU correlation" if unlinked else None)
    for row in scopes.values():
        observed = [records[i] for i in row["activity_ids"]]
        for kind, field in (("kernel", "kernel"), ("gpu_memcpy", "copy"), ("gpu_memset", "set")):
            durations = [e["duration_us"] for e in observed if e["kind"] == kind]
            row[field + "_count"] = None if limitation else len(durations)
            row[field + "_us"] = None if limitation else sum(durations)
        row["cuda_us"] = None if limitation else sum(e["duration_us"] for e in observed)
        row["gpu_span_us"] = (max(e["start_us"] + e["duration_us"] for e in observed)
                              - min(e["start_us"] for e in observed)) if observed and not limitation else None
    return {"scopes": scopes, "activities": records, "limitation": limitation}
