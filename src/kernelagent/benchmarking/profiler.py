import hashlib
import locale
import os
import shutil
import sqlite3
import subprocess
import sys
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from uuid import uuid4

from kernelagent import project_env
from kernelagent.benchmarking.compare import read_run
from kernelagent.benchmarking.experiment import load_case, load_object, save_result, validate_block_size, validate_implementation


def find_nsys() -> str:
    executable = project_env("NSYS") or shutil.which("nsys")
    if executable:
        return executable
    root = Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "NVIDIA Corporation"
    for path in sorted(root.glob("Nsight Systems*/target-windows-x64/nsys.exe"), reverse=True):
        return str(path)
    raise RuntimeError("Nsight Systems CLI was not found. Set KERNELAGENT_NSYS to the path of nsys.exe.")


def collect(config: Path, implementation: str, output: Path, *, block_size: int = 1) -> Path:
    benchmark, _ = load_case(config)
    validate_implementation(benchmark.operator, implementation)
    validate_block_size(block_size)
    output.mkdir(parents=True, exist_ok=False)
    prefix = (output / "capture").resolve()
    result = (output / "run.json").resolve()
    trace_range = f"kernelagent.measure.{uuid4().hex}"
    report = prefix.with_suffix(".nsys-rep")
    timeline = output / "timeline.json"
    console = output / "nsys-console.log"
    agent_log = output / "nsys-agent.log"
    command = [
        "nsys", "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none", "--discard-environment=true",
        f"--log=agent:{agent_log.resolve()}", "--output", str(prefix), sys.executable, "-m", "kernelagent", "bench",
        str(config.resolve()), "--implementation", implementation, "--output", str(result),
        "--block-size", str(block_size),
    ]
    metadata = {
        "command": command,
        "implementation": implementation,
        "config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
        "trace_range": trace_range,
        "platform": sys.platform,
    }
    try:
        command[0] = find_nsys()
        version = subprocess.run([command[0], "--version"], check=True, capture_output=True, text=True, timeout=15)
        metadata["nsight_version"] = version.stdout.strip()
        with console.open("wb") as log:
            subprocess.run(
                command, check=True, stdout=log, stderr=subprocess.STDOUT, timeout=150,
                env={**os.environ, "KERNELAGENT_NVTX_RANGE": trace_range},
            )
        if not report.is_file():
            raise RuntimeError(f"Nsight Systems did not produce {report}")
        import_profile(result, report, timeline)
    except (OSError, RuntimeError, ValueError, sqlite3.Error, subprocess.SubprocessError) as error:
        diagnostics = []
        for path in (console, agent_log):
            if path.is_file():
                data = path.read_bytes()
                try:
                    lines = data.decode("utf-8").splitlines()
                except UnicodeDecodeError:
                    lines = data.decode(locale.getencoding(), errors="replace").splitlines()
                diagnostics += [
                    line.strip() for line in lines
                    if any(term in line.lower() for term in (
                        "timeout", "failed to open", "access is denied", "拒绝访问", "error:",
                    ))
                ][:8]
        summary = "; ".join(diagnostics[:4]) or str(error)
        save_result(output / "capture.json", {
            **metadata, "status": "pending_acceptance", "error": str(error), "diagnostics": diagnostics,
        })
        raise RuntimeError(f"Nsight capture for {implementation} failed: {summary}") from error

    save_result(output / "capture.json", {
        **metadata, "status": "captured", "trace": report.name,
        "sqlite": timeline.with_suffix(".sqlite").name, "timeline": timeline.name,
        "implementation_details": load_object(result).get("implementation_details", {}),
    })
    return timeline


def import_profile(result_path: Path, trace: Path, output: Path) -> Path:
    read_run(result_path)
    result = load_object(result_path)
    trace_range = result.get("trace_range")
    if not isinstance(trace_range, str) or not trace_range.startswith(("kernelagent.measure.", "kernalagent.measure.")):
        raise ValueError(f"{result_path}: missing the NVTX range of a profiled run")
    database = trace
    if trace.suffix.lower() == ".nsys-rep":
        database = output.with_suffix(".sqlite")
        output.parent.mkdir(parents=True, exist_ok=True)
        if database.exists():
            raise ValueError(f"SQLite export already exists: {database}")
        subprocess.run([find_nsys(), "export", "--type", "sqlite", "--output", str(database), str(trace)], check=True)
    elif trace.suffix.lower() != ".sqlite":
        raise ValueError("trace must be a Nsight Systems .nsys-rep or .sqlite file")
    if output.resolve() in (trace.resolve(), result_path.resolve(), database.resolve()):
        raise ValueError("timeline output must be a different file from the trace and run result")

    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
        connection.row_factory = sqlite3.Row
        ranges = connection.execute(
            """
            SELECT e.start, e.end, e.globalTid FROM NVTX_EVENTS e
            LEFT JOIN StringIds s ON s.id = e.textId
            WHERE COALESCE(e.text, s.value) = ? AND e.end > e.start
            """,
            (trace_range,),
        ).fetchall()
        if len(ranges) != 1:
            raise ValueError(f"{database}: expected one NVTX range matching {trace_range}, found {len(ranges)}")
        start, end, tid = ranges[0]
        tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        cpu = []
        for table, api in (("CUPTI_ACTIVITY_KIND_RUNTIME", "runtime"), ("CUPTI_ACTIVITY_KIND_DRIVER", "driver")):
            if table not in tables:
                continue
            cpu.extend(dict(row) for row in connection.execute(
                f"""
                SELECT r.start, r.end, r.correlationId, s.value AS name, ? AS api
                FROM {table} r JOIN StringIds s ON s.id = r.nameId
                WHERE r.globalTid = ? AND r.start >= ? AND r.end <= ?
                """,
                (api, tid, start, end),
            ))
        cpu.sort(key=lambda event: event["start"])
        correlations = {event["correlationId"] for event in cpu if event["correlationId"] is not None}
        gpu = [dict(row) for row in connection.execute(
            """
            SELECT k.start, k.end, k.correlationId, s.value AS name, k.streamId AS stream
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id = k.shortName
            WHERE k.start >= ? AND k.end <= ? AND (k.globalPid >> 24) = (? >> 24)
            ORDER BY k.start
            """,
            (start, end, tid),
        ) if row["correlationId"] in correlations]
    if not gpu:
        raise ValueError(f"{database}: no CUDA kernels matched the profiled run")

    counts = Counter(event["name"] for event in gpu)
    duration_by_name = defaultdict(int)
    for event in gpu:
        duration_by_name[event["name"]] += event["end"] - event["start"]
    references = {}
    for label, path in (("trace", trace), ("sqlite", database), ("run", result_path)):
        try:
            references[label] = Path(os.path.relpath(path.resolve(), output.parent.resolve())).as_posix()
        except ValueError:
            references[label] = str(path.resolve())
    save_result(output, {
        **references,
        "trace_range": trace_range,
        "time_unit": "ns",
        "range": {"start": start, "end": end, "global_tid": tid},
        "cpu_cuda_api": cpu,
        "gpu_kernels": gpu,
        "kernel_summary": [
            {"name": name, "calls": counts[name], "total_ns": total}
            for name, total in sorted(duration_by_name.items(), key=lambda item: item[1], reverse=True)
        ],
    })
    return output
