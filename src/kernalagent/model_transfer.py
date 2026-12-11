"""Measure one archived operator in a pinned, full SmolLM2 forward path."""

import argparse
import hashlib
import inspect
import json
import shutil
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch
from uuid import uuid4

from .attention_capture import MODEL, REVISION, generation_inputs, load_smol
from .experiment import load_object, save_result, save_text
from .pair import execution_lock, fingerprint
from .portfolio import sha256
from .source_calibration import stable_verdict
from .source_runtime import load_entry, measure_entry, profile_entry
from .source_task import (cached, check_candidate, measure_pairs, open_source_evidence, pair_schedule,
                          paired_statistics, read_checkpoint, sysinfo, verify_bound_pair)

REPO = Path(__file__).resolve().parents[2]
PORTFOLIO = REPO / "portfolio"
PHASES = ("prefill", "decode")
LAYER = 6
STAGE_SETTINGS = {"warmup": 3, "samples": 9, "block_size": 1, "rounds": 3}
HELD_OUT_PROMPT = "A river gauge reports water level every hour. Explain how to flag missing readings and compare two days."
POST_STUDY_PROMPT = "A library records daily loans and returns. Explain how to check the totals, identify gaps, and summarize one week."


@contextmanager
def archived_operator(path):
    with open_source_evidence(path) as (folder, proof):
        summary = load_object(folder / "summary.json")
        trial = next(row for row in summary["attempts"] if row["candidate_id"] == proof["selected"])
        workload = summary["inputs"]["scenarios"][0]["capture"]["workload"]
        yield folder, summary, trial, workload


def load_model(model_dir, attention):
    started = perf_counter()
    model, tokenizer, hashes, version = load_smol(model_dir, REVISION, LAYER, "float16", attention=attention)
    import torch

    torch.cuda.synchronize()
    return model, tokenizer, hashes, version, (perf_counter() - started) * 1000


class ForwardSteps:
    """Fixed tokens and explicit padding-aware positions, with one fresh cache per decode sample."""

    def __init__(self, model, ids, mask, token):
        import torch

        self.model = model
        self.ids = torch.tensor([ids], device="cuda")
        self.mask = torch.tensor([mask], device="cuda")
        self.positions = (self.mask.cumsum(-1) - 1).masked_fill(self.mask == 0, 1)
        self.decode_mask = torch.tensor([mask + [1]], device="cuda")
        self.decode_position = torch.tensor([[sum(mask)]], device="cuda")
        self.token = torch.tensor([[token]], device="cuda") if token is not None else None

    def prefill(self, ids):
        return self.model(input_ids=ids, attention_mask=self.mask, position_ids=self.positions,
                          use_cache=True, logits_to_keep=1)

    def prepare_decode(self):
        result = self.prefill(self.ids)
        return self.token, result.past_key_values

    def decode(self, token, cache):
        return self.model(input_ids=token, attention_mask=self.decode_mask, position_ids=self.decode_position,
                          past_key_values=cache, use_cache=True, logits_to_keep=1)

    def greedy(self):
        return self.model.generate(input_ids=self.ids, attention_mask=self.mask, do_sample=False,
                                   max_new_tokens=2, min_new_tokens=2, use_cache=True)[0, -2:].tolist()


def profile_stages(steps, target, owner, name, *, layer=None):
    import torch

    phase = None

    def timed(*args, **kwargs):
        if layer is not None and args[0].layer_idx != layer:
            return target(*args, **kwargs)
        with torch.profiler.record_function(f"target_{phase}"):
            return target(*args, **kwargs)

    # Warm all paths before the separate trace.
    steps.decode(*steps.prepare_decode())
    torch.cuda.synchronize()
    start = perf_counter()
    activities = torch.profiler.ProfilerActivity
    with patch.object(owner, name, timed), torch.profiler.profile(activities=[activities.CPU, activities.CUDA]) as trace:
        phase = "prefill"
        with torch.profiler.record_function("stage_prefill"):
            prepared = steps.prefill(steps.ids)
        phase = "decode"
        with torch.profiler.record_function("stage_decode"):
            steps.decode(steps.token, prepared.past_key_values)
        torch.cuda.synchronize()
    events = {event.key: event for event in trace.key_averages()}
    return {"trace_wall_ms": (perf_counter() - start) * 1000, "stages": {phase: {
        "target_calls": events[f"target_{phase}"].count, "stage_cuda_activity_us": events[f"stage_{phase}"].device_time_total,
        "target_cuda_activity_us": events[f"target_{phase}"].device_time_total,
        "target_cpu_us": events[f"target_{phase}"].cpu_time_total,
    } for phase in PHASES}}


def survey(model_dir, output):
    import torch
    from transformers.models.llama import modeling_llama
    from .benchmark import measure

    rows = {}
    with execution_lock(Path.home() / ".kernalagent/gpu-benchmark.lock"), torch.inference_mode():
        for name, archive, backend in (("rmsnorm", "source-rmsnorm", "sdpa"), ("eager_attention", "source-eager-attention", "eager")):
            path = PORTFOLIO / archive / "evidence.zip"
            with archived_operator(path) as (folder, summary, trial, workload):
                model, _, assets, version, init_ms = load_model(model_dir, backend)
                token = workload["generated_token_ids"][0]
                steps = ForwardSteps(model, workload["input_ids"], workload["attention_mask"], token)
                norm = model.model.layers[LAYER].input_layernorm
                profile = (profile_stages(steps, norm.forward, norm, "forward") if name == "rmsnorm" else
                           profile_stages(steps, modeling_llama.eager_attention_forward, modeling_llama,
                                          "eager_attention_forward", layer=LAYER))
                prefill = measure(steps.prefill, (steps.ids,), warmup=3, samples=9, block_size=1)
                decode = measure(steps.decode, (steps.token,), warmup=3, samples=9, block_size=1, prepare=steps.prepare_decode)
                rows[name] = {"origin_sha256": sha256(path), "runtime": sysinfo(), "transformers": version, "assets_sha256": assets,
                              "attention_backend": backend, "prompt": workload["prompt"], "ids": workload["input_ids"],
                              "mask": workload["attention_mask"], "fixed_token": token, "layer": LAYER, "initialization_ms": init_ms,
                              "scope": "one target call; traced shares are summed CUDA activity, stage samples are independent CUDA Events",
                              "trace_wall_ms": profile["trace_wall_ms"], "stages": {}}
                for phase, samples in zip(PHASES, (prefill, decode), strict=True):
                    activity = profile["stages"][phase]
                    local = trial["measurements"][phase]
                    whole = median(samples)
                    fraction = local["baseline_ms"] / whole
                    stage = {**activity, "trace_target_share": (activity["target_cuda_activity_us"] / activity["stage_cuda_activity_us"]
                                                               if activity["stage_cuda_activity_us"] else None),
                             "stage_samples_ms": samples, "stage_median_ms": whole, "archived_local_baseline_ms": local["baseline_ms"],
                             "archived_local_speedup": local["speedup"], "event_target_share_estimate": fraction,
                             "amdahl_latency_reduction_estimate": fraction * (1 - 1 / local["speedup"])}
                    rows[name]["stages"][phase] = stage
                del steps, norm, model
    save_result(output, rows)
    return rows


def describe(tensor):
    return {"shape": list(tensor.shape), "stride": list(tensor.stride()), "dtype": str(tensor.dtype).removeprefix("torch.")}


def make_guarded(norm, candidate, domains, counters=None):
    original = norm.forward

    def forward(hidden):
        if describe(hidden) in domains:
            if counters is not None:
                counters["candidate"] += 1
            return candidate(hidden, norm.weight, norm.variance_epsilon)
        if counters is not None:
            counters["fallback"] += 1
        return original(hidden)

    return forward


def planned_dispatch(plan):
    target = plan.get("target_phases", PHASES)
    return {phase: {"candidate": int(phase in target), "fallback": int(phase not in target)} for phase in PHASES}


def freeze_transfer(survey_path, output, *, decode_only=False):
    origin_path = PORTFOLIO / "source-rmsnorm/evidence.zip"
    scan = load_object(survey_path)
    with archived_operator(origin_path) as (_, summary, trial, workload):
        selected = scan["rmsnorm"]
        if selected["origin_sha256"] != sha256(origin_path):
            raise ValueError("RMSNorm survey and frozen operator differ")
        plan = {"model": MODEL, "revision": REVISION, "layer": LAYER, "backend": "sdpa", "dtype": "float16",
                "assets_sha256": selected["assets_sha256"], "runtime": selected["runtime"], "transformers": selected["transformers"],
                "target": "model.layers.6.input_layernorm", "origin_sha256": selected["origin_sha256"],
                "candidate_sha256": trial["candidate_sha256"], "source_sha256": summary["source_sha256"],
                "official_forward_sha256": workload["upstream_forward_sha256"], "entry": summary["entry"],
                "primary": {key: selected[key] for key in ("ids", "mask", "fixed_token", "prompt")},
                "held_out_prompt": HELD_OUT_PROMPT, "out_of_domain_length": 128, "greedy_new_tokens": 2,
                "domains": [{key: case["args"][0][key] for key in ("shape", "stride", "dtype")} for case in summary["inputs"]["scenarios"]],
                "local_settings": {key: summary["inputs"][key] for key in ("warmup", "samples", "block_size", "rounds", "rtol", "atol")},
                "stage_settings": STAGE_SETTINGS, "logit_tolerance": {"rtol": 0.001, "atol": 0.02},
                "selection": "SDPA remains enabled in both arms; RMSNorm has a single module boundary, verified local repeats, and comparable projected benefit to eager attention.",
                "resource_hypothesis": "The PyTorch RMSNorm primitive replaces the variance/normalization chain while keeping cast and weight multiply. Count ATen dispatches, observable distinct output storage and CUDA kernels on the actual local inputs.",
                "baselines": {"baseline": "Official pinned LlamaRMSNorm.forward in the same model",
                              "candidate": "Archived patch calls the mature torch.nn.functional.rms_norm primitive in FP32; no separate primitive arm"},
                "bound": {phase: {"same_workload_fraction": stage["event_target_share_estimate"],
                                  "archived_local_speedup": stage["archived_local_speedup"],
                                  "conditional_stage_reduction": stage["amdahl_latency_reduction_estimate"]}
                          for phase, stage in selected["stages"].items()},
                "bound_assumption": "Archive single-call CUDA Events baseline divided by the original whole forward Events median on matching workload. Assuming unchanged rest, no guard cost or overlap, p*(1-1/S) estimates stage latency reduction. Traced shares are separate.",
                "stop": "Require fixed-logit/greedy/domain validation, then exactly three independent processes without extending the budget. Recommend only a stage faster in all three without a confirmed regression in the other stage.",
                "run_ids": [uuid4().hex for _ in range(3)]}
        plan["target_phases"] = ["decode"] if decode_only else list(PHASES)
        if decode_only:
            plan["domains"] = [plan["domains"][1]]
            plan["bound"]["prefill"]["conditional_stage_reduction"] = 0.0
            plan["selection"] += " Restrict dispatch to the archived single-token layout; Prefill continues through the original."
    output.mkdir(parents=True, exist_ok=True)
    destination = output / "plan.json"
    if destination.exists():
        raise ValueError("choose a new output directory before freezing a model study")
    shutil.copyfile(origin_path, output / "origin.zip")
    shutil.copyfile(survey_path, output / "survey.json")
    save_result(destination, plan)
    return plan


def bind_model(model_dir, plan, folder, trial):
    model, tokenizer, assets, version, init_ms = load_model(model_dir, plan["backend"])
    norm = model.model.layers[plan["layer"]].input_layernorm
    official_hash = hashlib.sha256(inspect.getsource(inspect.unwrap(norm.forward)).encode("utf-8")).hexdigest()
    candidate_path = folder / trial["folder"] / "candidate.py"
    if (assets != plan["assets_sha256"] or version != plan["transformers"] or official_hash != plan["official_forward_sha256"]
            or sha256(candidate_path) != plan["candidate_sha256"] or sysinfo() != plan["runtime"]):
        raise ValueError("loaded model, runtime or candidate differs from the frozen plan")
    candidate = load_entry(candidate_path.read_bytes().decode(), candidate_path, plan["entry"])
    return norm, candidate, model, tokenizer, init_ms


def compare_workload(steps, norm, candidate, plan, *, greedy=False):
    import torch
    from .benchmark import verify

    observed = []
    original = norm.forward
    with norm.register_forward_pre_hook(lambda _m, args: observed.append(args[0])):
        prefill = steps.prefill(steps.ids)
        predicted = prefill.logits.argmax(-1)
        if steps.token is None:
            steps.token = predicted
        baseline = (prefill.logits, steps.decode(steps.token, prefill.past_key_values).logits)
    counters = {"candidate": 0, "fallback": 0}
    guarded = make_guarded(norm, candidate, plan["domains"], counters)
    with patch.object(norm, "forward", guarded):
        prepared = steps.prefill(steps.ids)
        prefill_calls = dict(counters)
        proposed = (prepared.logits, steps.decode(steps.token, prepared.past_key_values).logits)
    fixed_calls = dict(counters)
    checks = {}
    for phase, left, right in zip(PHASES, baseline, proposed, strict=True):
        measure = verify(right, left, **plan["logit_tolerance"])
        checks[phase] = {**measure, "baseline_dtype": str(left.dtype), "candidate_dtype": str(right.dtype),
                         "baseline_shape": list(left.shape), "candidate_shape": list(right.shape),
                         "baseline_token": int(left.argmax(-1).item()), "candidate_token": int(right.argmax(-1).item())}
    passed = all(row["passed"] and row["baseline_token"] == row["candidate_token"] and
                 row["baseline_dtype"] == row["candidate_dtype"] for row in checks.values())
    report = {"fixed_logits": checks, "fixed_calls": fixed_calls, "consumed_decode_token": int(steps.token.item()),
              "dispatch_by_phase": {"prefill": prefill_calls, "decode": {key: counters[key] - prefill_calls[key] for key in counters}},
              "guards": {phase: describe(arg) for phase, arg in zip(PHASES, observed, strict=True)}}
    if greedy:
        torch.cuda.synchronize()
        baseline_tokens = steps.greedy()
        counters.update(candidate=0, fallback=0)
        with patch.object(norm, "forward", guarded):
            proposed_tokens = steps.greedy()
        report["greedy"] = {"baseline_tokens": baseline_tokens, "candidate_tokens": proposed_tokens, "calls": counters}
        passed &= baseline_tokens == proposed_tokens == [row["baseline_token"] for row in checks.values()]
    report["passed"] = passed
    return report, tuple((x, norm.weight, norm.variance_epsilon) for x in observed)


def diagnose(model_dir, root):
    import torch

    plan = load_object(root / "plan.json")
    with archived_operator(root / "origin.zip") as (folder, _, trial, _), (
            execution_lock(Path.home() / ".kernalagent/gpu-benchmark.lock")), torch.no_grad():
        norm, candidate, model, tokenizer, init_ms = bind_model(model_dir, plan, folder, trial)
        started = perf_counter()
        primary = plan["primary"]
        steps = ForwardSteps(model, primary["ids"], primary["mask"], primary["fixed_token"])
        primary_report, local = compare_workload(steps, norm, candidate, plan, greedy=True)
        tests = {"primary": primary_report}
        for label, length, prompt in (("held_out", len(primary["ids"]), plan["held_out_prompt"]),
                                       ("out_of_domain", plan["out_of_domain_length"], primary["prompt"])):
            ids, mask = generation_inputs(tokenizer, length, 8, prompt)
            tests[label], _ = compare_workload(ForwardSteps(model, ids, mask, None), norm, candidate, plan, greedy=True)
            tests[label].update(ids=ids, mask=mask, prompt=prompt)
        expected = planned_dispatch(plan)
        if any(tests[label]["dispatch_by_phase"] != expected for label in ("primary", "held_out")) or (
                tests["out_of_domain"]["dispatch_by_phase"]["prefill"] != {"candidate": 0, "fallback": 1}):
            raise ValueError("observed model dispatch differs from the patch domain")
        paths = {"baseline": folder / "original.py", "candidate": folder / trial["folder"] / "candidate.py"}
        profiles = {phase: {} for phase in PHASES}
        trace_started = perf_counter()
        for role, path in paths.items():
            fn = load_entry(path.read_bytes().decode(), path, plan["entry"])
            for phase, inputs in zip(PHASES, local, strict=True):
                profiles[phase][role] = profile_entry(fn, path, inputs, execution=True)
        result = {"plan_sha256": fingerprint(plan), "initialization_ms": init_ms,
                  "trace_wall_ms": (perf_counter() - trace_started) * 1000,
                  "diagnostic_wall_ms": (perf_counter() - started) * 1000, "validation": tests, "profiles": profiles}
    save_result(root / "diagnosis.json", result)
    return result


def post_study_check(model_dir, root, plan):
    import torch

    with execution_lock(Path.home() / ".kernalagent/gpu-benchmark.lock"), (
            archived_operator(root / "origin.zip")) as (folder, _, trial, _), torch.no_grad():
        norm, candidate, model, tokenizer, init_ms = bind_model(model_dir, plan, folder, trial)
        ids, mask = generation_inputs(tokenizer, len(plan["primary"]["ids"]), 8, POST_STUDY_PROMPT)
        report, _ = compare_workload(ForwardSteps(model, ids, mask, None), norm, candidate, plan, greedy=True)
    save_result(root / "postcheck.json", {"plan_sha256": fingerprint(plan), "prompt": POST_STUDY_PROMPT, "ids": ids,
                "mask": mask, "initialization_ms": init_ms, **report})


def run_once(model_dir, root, number):
    import torch
    from .attention_input import pack_tensor, tensor_payload
    from .benchmark import measure

    plan = load_object(root / "plan.json")
    if sha256(root / "origin.zip") != plan["origin_sha256"]:
        raise ValueError("model study origin archive differs")
    directory = root / "runs" / f"{number:02d}"
    with execution_lock(directory.with_suffix(".lock")), execution_lock(Path.home() / ".kernalagent/gpu-benchmark.lock"), (
            archived_operator(root / "origin.zip")) as (folder, _, trial, _), torch.no_grad():
        directory.mkdir(exist_ok=True)
        norm, candidate, model, _, init_ms = bind_model(model_dir, plan, folder, trial)
        started = perf_counter()
        conditions = {"run_id": plan["run_ids"][number - 1], "plan_sha256": fingerprint(plan), "runtime": sysinfo()}
        context = fingerprint(conditions)
        cached(directory / "plan.json", context, lambda: conditions)
        primary = plan["primary"]
        steps = ForwardSteps(model, primary["ids"], primary["mask"], primary["fixed_token"])
        report, local = compare_workload(steps, norm, candidate, plan)
        if not report["passed"] or report["dispatch_by_phase"] != planned_dispatch(plan):
            raise ValueError("fixed-token model logits or dispatch failed before timing")
        functions = {"baseline": load_entry((folder / "original.py").read_bytes().decode(), folder / "original.py", plan["entry"]),
                     "candidate": candidate}
        original = norm.forward

        def official(hidden, weight, epsilon):
            return original(hidden)

        checks, results, digests = {}, {}, {}
        for phase, inputs in zip(PHASES, local, strict=True):
            checks[phase] = {"official_adapter": check_candidate(official, functions["baseline"], inputs, {"rtol": 0, "atol": 0}),
                             "local_candidate": check_candidate(official, candidate, inputs, plan["local_settings"])}
            if not all(check["passed"] for check in checks[phase].values()):
                raise ValueError(f"local {phase} failed correctness: {checks[phase]}")
            digests[phase] = [hashlib.sha256(tensor_payload(pack_tensor(arg), ranks=range(1, 6))).hexdigest()
                              if isinstance(arg, torch.Tensor) else fingerprint(arg) for arg in inputs]
        for phase, inputs in zip(PHASES, local, strict=True):
            for scope in ("local", "model"):
                label = f"{scope}_{phase}"
                identity = {"candidate_id": "rmsnorm", "candidate_sha256": plan["candidate_sha256"], "condition_sha256": context,
                            "input_sha256": digests[phase], "scenario": label}
                if scope == "model":
                    operation, arguments, prepare = ((steps.prefill, (steps.ids,), None) if phase == "prefill" else
                                                     (steps.decode, (steps.token,), steps.prepare_decode))

                    def measure_stage(forward, _, settings):
                        with patch.object(norm, "forward", forward):
                            return measure(operation, arguments, warmup=settings["warmup"], samples=settings["samples"],
                                           block_size=settings["block_size"], prepare=prepare)

                    arms = {"baseline": original, "candidate": make_guarded(norm, candidate, plan["domains"])}
                    settings, timer = plan["stage_settings"], measure_stage
                else:
                    arms, settings, timer = functions, plan["local_settings"], measure_entry
                results[label] = measure_pairs(directory, label, arms, inputs, settings, fingerprint(identity), lambda *_: None,
                                               measure=timer, binding=identity)
        result = {"conditions": conditions, "initialization_ms": init_ms, "worker_wall_ms": (perf_counter() - started) * 1000,
                  "model_correctness": report, "local_correctness": checks, "local_input_sha256": digests, "measurements": results}
        save_result(directory / "summary.json", result)
    return result


def summarize_transfer(root):
    plan = load_object(root / "plan.json")
    if sha256(root / "origin.zip") != plan["origin_sha256"]:
        raise ValueError("model study origin archive differs")
    with archived_operator(root / "origin.zip") as (_, _, trial, _):
        if trial["candidate_sha256"] != plan["candidate_sha256"]:
            raise ValueError("model study candidate fingerprint differs")
    diagnosis = load_object(root / "diagnosis.json")
    verify_diagnosis(plan, diagnosis)
    if len(plan["run_ids"]) < 3 or len(set(plan["run_ids"])) != len(plan["run_ids"]):
        raise ValueError("model validation requires at least three independent run IDs")
    labels = [f"{scope}_{phase}" for phase in PHASES for scope in ("local", "model")]
    rows = {label: [] for label in labels}
    completed, inputs = 0, None
    for number, run_id in enumerate(plan["run_ids"], 1):
        directory = root / "runs" / f"{number:02d}"
        run = load_object(directory / "summary.json")
        conditions = {"run_id": run_id, "plan_sha256": fingerprint(plan), "runtime": plan["runtime"]}
        context = fingerprint(conditions)
        if run["conditions"] != conditions or read_checkpoint(directory / "plan.json", context) != conditions:
            raise ValueError("model worker conditions differ")
        if (not run["model_correctness"]["passed"] or run["model_correctness"]["dispatch_by_phase"] != planned_dispatch(plan)
                or any(not check["passed"] for phase in run["local_correctness"].values() for check in phase.values())):
            raise ValueError("worker timed a rejected model or local candidate")
        if inputs is None:
            inputs = run["local_input_sha256"]
        elif inputs != run["local_input_sha256"]:
            raise ValueError("captured local inputs differ across model workers")
        files = set()
        for label in labels:
            scope, phase = label.split("_")
            settings = plan["local_settings" if scope == "local" else "stage_settings"]
            result = run["measurements"][label]
            binding = {"candidate_id": "rmsnorm", "candidate_sha256": plan["candidate_sha256"], "condition_sha256": context,
                       "input_sha256": run["local_input_sha256"][phase], "scenario": label}
            for pair, scheduled in zip(result["pairs"], pair_schedule(label, settings["rounds"]), strict=True):
                path = f"pairs/{scheduled[0]}.json"
                verify_bound_pair(directory, path, pair, scheduled, binding, settings["samples"])
                files.add(path)
            stats = paired_statistics(result["pairs"])
            if any(result[key] != value for key, value in stats.items()) or result["reused_pairs"]:
                raise ValueError("model timing statistics differ or worker is not independent")
            rows[label].append({"run_id": run_id, **stats, "median_delta_ms": median(stats["deltas_ms"]),
                                "pair_wall_ms": sum(pair["gpu_wall_ms"] for pair in result["pairs"]),
                                "wall_ms": run["worker_wall_ms"], "initialization_ms": run["initialization_ms"]})
        if files != {path.relative_to(directory).as_posix() for path in (directory / "pairs").glob("*.json")}:
            raise ValueError("model worker evidence includes unexpected pairs")
        completed += len(files)
    measurements = {label: {"verdict": stable_verdict([row["verdict"] for row in records]), "runs": records}
                    for label, records in rows.items()}
    final_check = load_object(root / "postcheck.json")
    if final_check["plan_sha256"] != fingerprint(plan) or final_check["dispatch_by_phase"] != planned_dispatch(plan):
        raise ValueError("post-study held-out result differs from the sealed plan or domain")
    accepted = (final_check["passed"] and
                all(measurements[f"model_{phase}"]["verdict"] == "候选稳定更快" for phase in plan["target_phases"]) and
                not any(row["verdict"] == "候选更慢" for phase in PHASES for row in rows[f"model_{phase}"]))
    return {"plan_sha256": fingerprint(plan), "runs": len(plan["run_ids"]), "pairs": completed, "model_calls": 0,
            "measurements": measurements, "post_study_held_out_passed": final_check["passed"],
            "recommendation": "apply_in_domain" if accepted else "retain_original"}


def verify_diagnosis(plan, diagnosis):
    if diagnosis["plan_sha256"] != fingerprint(plan) or not all(row["passed"] for row in diagnosis["validation"].values()):
        raise ValueError("model diagnostics failed frozen acceptance; see diagnosis.json")
    scenes = diagnosis["validation"]
    expected = planned_dispatch(plan)
    if any(scenes[label]["dispatch_by_phase"] != expected for label in ("primary", "held_out")) or (
            scenes["out_of_domain"]["dispatch_by_phase"]["prefill"] != {"candidate": 0, "fallback": 1}):
        raise ValueError("model diagnostics dispatch differs from the frozen domain")


def transfer_files(root, plan):
    files = [root / name for name in ("origin.zip", "plan.json", "survey.json", "diagnosis.json", "postcheck.json", "summary.json")]
    for number in range(1, len(plan["run_ids"]) + 1):
        files.extend(sorted((root / "runs" / f"{number:02d}").rglob("*.json")))
    return files


def run_transfer(model_dir, root):
    plan = load_object(root / "plan.json")
    if not (root / "diagnosis.json").is_file():
        diagnose(model_dir, root)
    verify_diagnosis(plan, load_object(root / "diagnosis.json"))
    for number, run_id in enumerate(plan["run_ids"], 1):
        directory = root / "runs" / f"{number:02d}"
        if (directory / "summary.json").is_file():
            continue
        if directory.exists():
            with execution_lock(directory.with_suffix(".lock")):
                directory.rename(directory.with_name(f"{number:02d}-interrupted-{uuid4().hex[:8]}"))
        print(f"model worker {number}: {run_id}", file=sys.stderr, flush=True)
        subprocess.run([sys.executable, "-m", "kernalagent.model_transfer", "worker", str(model_dir), str(root), str(number)], check=True)
    if not (root / "postcheck.json").is_file():
        post_study_check(model_dir, root, plan)
    summary = summarize_transfer(root)
    save_result(root / "summary.json", summary)
    save_text(root / "SHA256SUMS", "".join(f"{sha256(path)}  {path.relative_to(root).as_posix()}\n"
                                          for path in transfer_files(root, plan)))
    return summary


def verify_transfer(root):
    manifest = [f"{sha256(path)}  {path.relative_to(root).as_posix()}" for path in transfer_files(root, load_object(root / "plan.json"))]
    if manifest != (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        raise ValueError("model evidence SHA-256 manifest differs")
    summary = summarize_transfer(root)
    if summary != load_object(root / "summary.json"):
        raise ValueError("model evidence summary differs")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    scan = commands.add_parser("survey")
    scan.add_argument("model_dir", type=Path)
    scan.add_argument("--output", type=Path, required=True)
    freeze = commands.add_parser("plan")
    freeze.add_argument("survey", type=Path)
    freeze.add_argument("output", type=Path)
    freeze.add_argument("--decode-only", action="store_true")
    diagnostic = commands.add_parser("diagnose")
    diagnostic.add_argument("model_dir", type=Path)
    diagnostic.add_argument("root", type=Path)
    for command in ("run", "worker"):
        action = commands.add_parser(command)
        action.add_argument("model_dir", type=Path)
        action.add_argument("root", type=Path)
        if command == "worker":
            action.add_argument("number", type=int)
    verify = commands.add_parser("verify")
    verify.add_argument("root", type=Path)
    args = parser.parse_args()
    if args.command == "survey":
        result = survey(args.model_dir, args.output)
    elif args.command == "plan":
        result = freeze_transfer(args.survey, args.output, decode_only=args.decode_only)
    elif args.command == "diagnose":
        result = diagnose(args.model_dir, args.root)
    elif args.command == "run":
        with execution_lock(args.root / "study.lock"):
            result = run_transfer(args.model_dir, args.root)
    elif args.command == "worker":
        run_once(args.model_dir, args.root, args.number)
        return
    else:
        result = verify_transfer(args.root)
    print(json.dumps(result, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
