"""Measure one archived operator in a pinned, full SmolLM2 forward path."""

import argparse
import hashlib
import inspect
import json
import math
import shutil
import subprocess
import sys
from contextlib import contextmanager, nullcontext
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch
from uuid import uuid4

from .attention_capture import MODEL, PINNED_SHA256, REVISION, generation_inputs, load_smol
from .attention_input import describe, tensor_bytes
from .experiment import load_object, save_result, save_text
from .pair import execution_lock, fingerprint
from .portfolio import sha256
from .source_calibration import gpu_snapshot, stable_verdict
from .quality import measurement_quality, resolution
from .source_runtime import load_entry, measure_entry, profile_entry
from .source_task import (aa_threshold, verify_pair_samples, cached, check_candidate, measure_pairs, open_source_evidence,
                          read_checkpoint, sysinfo, verify_measurements)

REPO = Path(__file__).resolve().parents[2]
PORTFOLIO = REPO / "portfolio"
PHASES = ("prefill", "decode")
LAYER = 6
STAGE_SETTINGS = {"warmup": 3, "samples": 9, "block_size": 1, "rounds": 3}
PILOT_SETTINGS = {"pairs": 2, "attempts": 2, "local_samples": 9}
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

    def greedy(self, count):
        return self.model.generate(input_ids=self.ids, attention_mask=self.mask, do_sample=False,
                                   max_new_tokens=count, min_new_tokens=count, use_cache=True)[0, -count:].tolist()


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
    from .activity import capture_trace, read_trace
    with patch.object(owner, name, timed), capture_trace() as (trace, failure):
        phase = "prefill"
        with torch.profiler.record_function("stage_prefill"):
            prepared = steps.prefill(steps.ids)
        phase = "decode"
        with torch.profiler.record_function("stage_decode"):
            steps.decode(steps.token, prepared.past_key_values)
        torch.cuda.synchronize()
    data = read_trace(trace, {f"{scope}_{phase}" for scope in ("stage", "target") for phase in PHASES})
    stages = {}
    for phase in PHASES:
        target_row, stage = (data["scopes"][f"{scope}_{phase}"] for scope in ("target", "stage"))
        linked = set(target_row["activity_ids"]) <= set(stage["activity_ids"])
        stages[phase] = {"target_calls": target_row["calls"], "stage_cuda_activity_us": stage["cuda_us"],
                         "target_cuda_activity_us": target_row["cuda_us"] if linked else None,
                         "target_cpu_us": target_row["cpu_us"], "target": target_row, "stage": stage}
    return {"trace_wall_ms": (perf_counter() - start) * 1000, "stages": stages,
            "activities": data["activities"], "limitation": failure or data["limitation"]}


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
                              **profile, "stages": {}}
                for phase, samples in zip(PHASES, (prefill, decode), strict=True):
                    activity = profile["stages"][phase]
                    local = trial["measurements"][phase]
                    whole = median(samples)
                    fraction = local["baseline_ms"] / whole
                    stage = {**activity, "trace_target_share": (activity["target_cuda_activity_us"] / activity["stage_cuda_activity_us"]
                                                               if activity["stage_cuda_activity_us"] and activity["target_cuda_activity_us"] is not None else None),
                             "stage_samples_ms": samples, "stage_median_ms": whole, "archived_local_baseline_ms": local["baseline_ms"],
                             "archived_local_speedup": local["speedup"], "event_target_share_estimate": fraction,
                             "amdahl_latency_reduction_estimate": fraction * (1 - 1 / local["speedup"])}
                    rows[name]["stages"][phase] = stage
                del steps, norm, model
    save_result(output, rows)
    return rows


def make_guarded(norm, candidate, domains, counters=None, *, context=None):
    original = norm.forward

    def forward(hidden):
        if (context is None or context["phase"] in context["targets"]) and describe(hidden) in domains:
            if counters is not None:
                counters["candidate"] += 1
            return candidate(hidden, norm.weight, norm.variance_epsilon)
        if counters is not None:
            counters["fallback"] += 1
        return original(hidden)

    return forward


@contextmanager
def guarded_model(model, norm, candidate, plan, counters=None, lengths=None):
    context = {"phase": None, "targets": plan["target_phases"]}

    def stage(module, args, kwargs):
        cache = kwargs.get("past_key_values")
        past = cache.get_seq_length() if cache is not None else 0
        context["phase"] = "decode" if past > 0 else "prefill"
        if lengths is not None:
            lengths.append(past)

    guarded = make_guarded(norm, candidate, plan["domains"], counters, context=context)
    with model.register_forward_pre_hook(stage, with_kwargs=True), patch.object(norm, "forward", guarded):
        yield


def freeze_transfer(survey_path, output, *, decode_only=False, calibrate=False):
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
        if calibrate:
            if not decode_only:
                raise ValueError("preflight currently requires --decode-only")
            plan["pilot"] = PILOT_SETTINGS
            plan["stop"] = "Check Decode baseline before formal pairs. Recalibrate once on drift. Stop on repeated drift or insufficient resolution."
        plan.update(validation_version=2, validation_steps=4, calibrate=calibrate)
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


def logit_check(left, right, tolerance):
    import torch

    expected, actual = left.float(), right.float()
    error = (actual - expected).abs()
    excess = error - (tolerance["atol"] + tolerance["rtol"] * expected.abs())
    finite = torch.isfinite(excess)
    count = int((~finite).sum().item())
    worst = None if count else excess.max().item()
    return {"passed": not count and worst <= 0 and left.shape == right.shape and left.dtype == right.dtype,
            "max_abs_error": None if count else error.max().item(), "max_excess": worst,
            "nonfinite_count": count, "tolerance": tolerance,
            "baseline_dtype": str(left.dtype), "candidate_dtype": str(right.dtype),
            "baseline_shape": list(left.shape), "candidate_shape": list(right.shape),
            "baseline_token": int(left.argmax(-1).item()), "candidate_token": int(right.argmax(-1).item())}


def phase_labels(count):
    return [*PHASES, *(f"decode_{i}" for i in range(2, count + 1))]


def compare_workload(steps, norm, candidate, plan, *, greedy=False, count=1):
    import torch

    observed, lengths, tokens = [], [], []
    counters = {"candidate": 0, "fallback": 0}
    dispatch = {}
    labels = phase_labels(count)

    def sequence(reference):
        outputs = {}
        for index, label in enumerate(labels):
            before = counters.copy()
            if not index:
                result = steps.prefill(steps.ids)
            else:
                if reference:
                    tokens.append(steps.token if index == 1 and steps.token is not None else result.logits.argmax(-1))
                token = tokens[index - 1]
                if index == 1:
                    result = steps.decode(token, result.past_key_values)
                else:
                    mask = torch.cat((steps.mask, steps.mask.new_ones((1, index))), dim=1)
                    result = steps.model(input_ids=token, attention_mask=mask, position_ids=steps.decode_position + index - 1,
                                         past_key_values=result.past_key_values, use_cache=True, logits_to_keep=1)
            outputs[label] = result.logits
            if not reference:
                dispatch[label] = {key: value - before[key] for key, value in counters.items()}
        return outputs

    with norm.register_forward_pre_hook(lambda _m, args: observed.append(args[0])):
        baseline = sequence(True)
    with guarded_model(steps.model, norm, candidate, plan, counters, lengths):
        proposed = sequence(False)
    checks = {label: logit_check(baseline[label], proposed[label], plan["logit_tolerance"]) for label in labels}
    consumed = [int(token.item()) for token in tokens]
    report = {"fixed_logits": checks, "fixed_calls": counters.copy(), "consumed_decode_token": consumed[0],
              "consumed_tokens": consumed, "cache_lengths": lengths, "dispatch_by_phase": dispatch,
              "guards": {phase: describe(arg) for phase, arg in zip(labels, observed, strict=True)}}
    if greedy:
        counters.update(candidate=0, fallback=0)
        baseline_tokens = steps.greedy(count + 1)
        with guarded_model(steps.model, norm, candidate, plan, counters):
            proposed_tokens = steps.greedy(count + 1)
        report["greedy"] = {"baseline_tokens": baseline_tokens, "candidate_tokens": proposed_tokens, "calls": counters}
    report["passed"] = all(row["passed"] and row["baseline_token"] == row["candidate_token"] for row in checks.values())
    verify_workload(plan, report, steps.ids.shape[1], greedy=greedy, count=count, primary=steps.token is not None)
    return report, tuple((x, norm.weight, norm.variance_epsilon) for x in observed)


def verify_workload(plan, report, length, *, greedy, count=1, primary=False):
    labels = phase_labels(count)
    predictions = []
    hits = 0
    modern = plan.get("validation_version") == 2
    try:
        if any(set(report[key]) != set(labels) for key in ("fixed_logits", "dispatch_by_phase", "guards")):
            raise ValueError("incomplete phase evidence")
        for index, phase in enumerate(labels):
            row = report["fixed_logits"][phase]
            layout = report["guards"][phase]
            width = 1 if index else length
            if layout != {"shape": [1, width, 576], "stride": [width * 576, 576, 1], "dtype": plan["dtype"]}:
                raise ValueError(f"{phase}: input layout differs from the workload")
            hit = layout in plan["domains"] and ("decode" if index else "prefill") in plan["target_phases"]
            hits += hit
            if report["dispatch_by_phase"][phase] != {"candidate": int(hit), "fallback": int(not hit)}:
                raise ValueError(f"{phase}: dispatch differs from domain")
            if (row["baseline_shape"] != row["candidate_shape"] or row["baseline_shape"] != [1, 1, 49152]
                    or row["baseline_dtype"] != row["candidate_dtype"] or row["baseline_dtype"] != "torch." + plan["dtype"]):
                raise ValueError(f"{phase}: output shape or dtype mismatch")
            if (row["passed"] is not True or type(row["max_abs_error"]) not in (int, float)
                    or not math.isfinite(row["max_abs_error"]) or row["max_abs_error"] < 0):
                raise ValueError(f"{phase}: numerical verification failed")
            if modern and (row["tolerance"] != plan["logit_tolerance"] or row["nonfinite_count"] != 0 or
                           type(row["max_excess"]) not in (int, float) or not math.isfinite(row["max_excess"]) or
                           row["max_excess"] > 0):
                raise ValueError(f"{phase}: numerical tolerance exceeded")
            if row["candidate_token"] != row["baseline_token"] or not 0 <= row["baseline_token"] < 49152:
                raise ValueError(f"{phase}: argmax token mismatch")
            predictions.append(row["baseline_token"])
        totals = {"candidate": hits, "fallback": len(labels) - hits}
        if report["fixed_calls"] != totals:
            raise ValueError("fixed dispatch count mismatch")
        if (report["consumed_decode_token"] != predictions[0] or (primary and predictions[0] != plan["primary"]["fixed_token"])
                or modern and (report["consumed_tokens"] != predictions[:-1] or
                               report["cache_lengths"] != [0, *range(length, length + count)])):
            raise ValueError("decode input token or cache mismatch")
        if greedy:
            generated = report["greedy"]
            if (generated["calls"] != totals or generated["baseline_tokens"] != predictions
                    or generated["candidate_tokens"] != predictions):
                raise ValueError("greedy output or dispatch mismatch")
        if report["passed"] is not True:
            raise ValueError("inconsistent model verdict")
    except KeyError as error:
        raise ValueError(f"incomplete model evidence: {error}") from error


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
        if plan.get("validation_version") == 2:
            single = ForwardSteps(model, primary["ids"][-1:], [1], None)
            tests["single_token"], _ = compare_workload(single, norm, candidate, plan, greedy=True, count=plan["validation_steps"])
            tests["single_token"].update(ids=primary["ids"][-1:], mask=[1])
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
    verify_diagnosis(plan, result)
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


def preflight(directory, plan, context, sample=None):
    """Replay or commit only the prefix required by the frozen stopping policy."""
    config = plan["pilot"]
    attempts = []
    for index in range(config["attempts"]):
        pairs = []
        for number in range(config["pairs"]):
            key = f"pilot-{index}-{number}"
            path = directory / f"{key}.json"
            identity = fingerprint([context, key])
            pair = (read_checkpoint(path, identity) if sample is None else
                    cached(path, identity, lambda: sample(key))[0])
            verify_pair_samples(pair, plan["stage_settings"]["samples"], key)
            if pair["id"] != key or pair["phase"] != "aa" or pair["order"] != ["baseline"] * 2:
                raise ValueError("pilot schedule mismatch")
            pairs.append(pair)
        local = [x for pair in pairs for x in pair["local_ms"]]
        if len(local) != config["local_samples"] * len(pairs) or not all(math.isfinite(x) and x > 0 for x in local):
            raise ValueError("invalid local pilot measurements")
        quality = measurement_quality(pairs)
        choice = resolution(quality, aa_threshold(pairs), stage_ms=median(x for p in pairs for x in p["medians_ms"]),
                            local_ms=max(local), speedup=plan["bound"]["decode"]["archived_local_speedup"],
                            isolated=True, retry=index + 1 < config["attempts"])
        attempts.append({**choice, "quality": quality, "pairs": [p["id"] for p in pairs],
                         "wall_ms": sum(p["wall_ms"] for p in pairs), "warmup_ms": sum(p["warmup_ms"] for p in pairs)})
        if choice["action"] != "recalibrate":
            break
    return attempts


def run_once(model_dir, root, number):
    import torch
    from .benchmark import measure

    plan = load_object(root / "plan.json")
    if sha256(root / "origin.zip") != plan["origin_sha256"]:
        raise ValueError("model study origin archive differs")
    verify_diagnosis(plan, load_object(root / "diagnosis.json"))
    if not 1 <= number <= len(plan["run_ids"]):
        raise ValueError("worker outside frozen budget")
    if plan.get("calibrate") and (plan["target_phases"] != ["decode"] or plan["pilot"] != PILOT_SETTINGS):
        raise ValueError("unsupported preflight scope or budget")
    if number > 1 and plan.get("calibrate"):
        prior = load_object(root / "runs" / f"{number-1:02d}" / "summary.json")
        if prior["pilot"][-1]["action"] == "stop":
            raise ValueError("worker blocked by preflight decision")
    directory = root / "runs" / f"{number:02d}"
    with execution_lock(directory.with_suffix(".lock")), execution_lock(Path.home() / ".kernalagent/gpu-benchmark.lock"), (
            archived_operator(root / "origin.zip")) as (folder, _, trial, _), torch.no_grad():
        directory.mkdir(parents=True, exist_ok=True)
        if (directory / "summary.json").exists():
            return load_object(directory / "summary.json")
        norm, candidate, model, _, init_ms = bind_model(model_dir, plan, folder, trial)
        started = perf_counter()
        conditions = {"run_id": plan["run_ids"][number - 1], "plan_sha256": fingerprint(plan), "runtime": sysinfo()}
        context = fingerprint(conditions)
        cached(directory / "plan.json", context, lambda: conditions)
        primary = plan["primary"]
        steps = ForwardSteps(model, primary["ids"], primary["mask"], primary["fixed_token"])
        report, local = compare_workload(steps, norm, candidate, plan)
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
            digests[phase] = [hashlib.sha256(tensor_bytes(arg)).hexdigest()
                              if isinstance(arg, torch.Tensor) else fingerprint(arg) for arg in inputs]
        costs = {"warmup_ms": 0}
        pilot = []
        telemetry = []
        if plan.get("calibrate"):
            def sample(key):
                setup = perf_counter()
                cost = {"warmup_ms": 0}
                timing = plan["stage_settings"]
                local_ms = measure(functions["baseline"], local[1], warmup=timing["warmup"],
                                   samples=plan["pilot"]["local_samples"], block_size=1, costs=cost)
                sides = [measure(steps.decode, (steps.token,), prepare=steps.prepare_decode, warmup=timing["warmup"],
                                 samples=timing["samples"], block_size=1, costs=cost) for _ in range(2)]
                return {"phase": "aa", "id": key, "order": ["baseline"] * 2, "local_ms": local_ms,
                        "samples_ms": sides, "medians_ms": list(map(median, sides)), **cost,
                        "wall_ms": (perf_counter() - setup) * 1000}

            telemetry.append(cached(directory / "before.json", context, gpu_snapshot)[0])
            pilot = preflight(directory, plan, context, sample)
            telemetry.append(cached(directory / "after.json", context, gpu_snapshot)[0])
        for phase, inputs in zip(PHASES, local, strict=True):
            if pilot and pilot[-1]["action"] == "stop":
                break
            for scope in ("local", "model"):
                label = f"{scope}_{phase}"
                identity = {"candidate_id": "rmsnorm", "candidate_sha256": plan["candidate_sha256"], "condition_sha256": context,
                            "input_sha256": digests[phase], "scenario": label}
                if scope == "model":
                    operation, arguments, prepare = ((steps.prefill, (steps.ids,), None) if phase == "prefill" else
                                                     (steps.decode, (steps.token,), steps.prepare_decode))

                    def measure_stage(forward, _, settings):
                        with guarded_model(model, norm, candidate, plan) if forward is candidate else nullcontext():
                            return measure(operation, arguments, warmup=settings["warmup"], samples=settings["samples"],
                                           block_size=settings["block_size"], prepare=prepare, costs=costs)

                    arms = {"baseline": original, "candidate": candidate}
                    settings, timer = plan["stage_settings"], measure_stage
                else:
                    arms, settings = functions, plan["local_settings"]

                    def timer(fn, args, settings):
                        return measure_entry(fn, args, settings, costs=costs)
                results[label] = measure_pairs(directory, label, arms, inputs, settings, fingerprint(identity), lambda *_: None,
                                               measure=timer, binding=identity, quality="validation_version" in plan)
        result = {"pilot": pilot, "telemetry": telemetry, "formal_warmup_ms": costs["warmup_ms"],
                  "conditions": conditions, "initialization_ms": init_ms, "worker_wall_ms": (perf_counter() - started) * 1000,
                  "model_correctness": report, "local_correctness": checks, "local_input_sha256": digests, "measurements": results}
        save_result(directory / "summary.json", result)
    return result


def summarize_transfer(root):
    plan = load_object(root / "plan.json")
    if sha256(root / "origin.zip") != plan["origin_sha256"]:
        raise ValueError("model study origin archive differs")
    survey_row = load_object(root / "survey.json")["rmsnorm"]
    with archived_operator(root / "origin.zip") as (_, origin, trial, workload):
        domains = [{key: case["args"][0][key] for key in ("shape", "stride", "dtype")}
                   for case in origin["inputs"]["scenarios"] if case["name"] in plan["target_phases"]]
        inputs = {case["name"]: [arg["sha256"] if "sha256" in arg else fingerprint(arg["scalar"]) for arg in case["args"]]
                  for case in origin["inputs"]["scenarios"]}
        if (trial["candidate_sha256"] != plan["candidate_sha256"] or plan["domains"] != domains
                or plan["assets_sha256"] != PINNED_SHA256 or plan["model"] != MODEL or plan["layer"] != LAYER
                or plan["target"] != workload["module"] or plan["entry"] != origin["entry"]
                or plan["backend"] != survey_row["attention_backend"] or plan["target_phases"] not in (["decode"], list(PHASES))
                or plan["primary"]["ids"] != workload["input_ids"] or plan["primary"]["mask"] != workload["attention_mask"]
                or plan["primary"]["fixed_token"] != workload["generated_token_ids"][0]
                or plan["bound"]["decode"]["archived_local_speedup"] != trial["measurements"]["decode"]["speedup"]
                or plan["source_sha256"] != origin["source_sha256"] or plan["revision"] != REVISION
                or plan["official_forward_sha256"] != workload["upstream_forward_sha256"]
                or any(plan[key] != survey_row[key] for key in ("assets_sha256", "transformers", "runtime", "origin_sha256"))
                or any(survey_row[key] != value for key, value in plan["primary"].items())):
            raise ValueError("model study candidate fingerprint differs")
    diagnosis = load_object(root / "diagnosis.json")
    verify_diagnosis(plan, diagnosis)
    if len(plan["run_ids"]) < 3 or len(set(plan["run_ids"])) != len(plan["run_ids"]):
        raise ValueError("model validation requires at least three independent run IDs")
    labels = [f"{scope}_{phase}" for phase in PHASES for scope in ("local", "model")]
    rows = {label: [] for label in labels}
    completed = 0
    pilots, stopped = [], None
    modern = "validation_version" in plan
    for number, run_id in enumerate(plan["run_ids"], 1):
        directory = root / "runs" / f"{number:02d}"
        run = load_object(directory / "summary.json")
        conditions = {"run_id": run_id, "plan_sha256": fingerprint(plan), "runtime": plan["runtime"]}
        context = fingerprint(conditions)
        if run["conditions"] != conditions or read_checkpoint(directory / "plan.json", context) != conditions:
            raise ValueError("model worker conditions differ")
        verify_workload(plan, run["model_correctness"], len(plan["primary"]["ids"]), greedy=False, primary=True)
        for phase in PHASES:
            for role in ("official_adapter", "local_candidate"):
                check = run["local_correctness"][phase][role]
                if not check["passed"] or not math.isfinite(check["max_abs_error"]) or (
                        role == "official_adapter" and check["max_abs_error"] != 0):
                    raise ValueError("worker timed a rejected local candidate")
        if inputs != run["local_input_sha256"]:
            raise ValueError("captured local inputs differ from the frozen operator")
        if plan.get("calibrate"):
            if plan["target_phases"] != ["decode"] or plan["pilot"] != PILOT_SETTINGS:
                raise ValueError("unsupported preflight scope or budget")
            attempts = preflight(directory, plan, context)
            if (run["pilot"] != attempts or {p.stem for p in directory.glob("pilot-*.json")} !=
                    {key for trial in attempts for key in trial["pairs"]} or
                    run["telemetry"] != [read_checkpoint(directory / key, context) for key in ("before.json", "after.json")]):
                raise ValueError("preflight evidence differs")
            pilots.extend(attempts)
            if attempts[-1]["action"] == "stop":
                if run["measurements"] or any((directory / "pairs").glob("*.json")) or (root / "runs" / f"{number + 1:02d}").exists():
                    raise ValueError("formal measurements after stop")
                stopped = attempts[-1]["reason"]
                break
        files = set()
        for label in labels:
            scope, phase = label.split("_")
            settings = plan["local_settings" if scope == "local" else "stage_settings"]
            result = run["measurements"][label]
            binding = {"candidate_id": "rmsnorm", "candidate_sha256": plan["candidate_sha256"], "condition_sha256": context,
                       "input_sha256": run["local_input_sha256"][phase], "scenario": label}
            stats = verify_measurements(directory, result, binding, settings, files, quality=modern)
            if result["reused_pairs"] and not modern:
                raise ValueError("model timing worker is not independent")
            rows[label].append({"run_id": run_id, **stats, "median_delta_ms": median(stats["deltas_ms"]),
                                "pair_wall_ms": sum(pair["gpu_wall_ms"] for pair in result["pairs"]),
                                "wall_ms": run["worker_wall_ms"], "initialization_ms": run["initialization_ms"]})
        if files != {path.relative_to(directory).as_posix() for path in (directory / "pairs").glob("*.json")}:
            raise ValueError("model worker evidence includes unexpected pairs")
        completed += len(files)
    measurements = {label: {"verdict": ("未执行正式测量" if not records else "独立复测不足" if stopped else
                                        stable_verdict([row["verdict"] for row in records])), "runs": records}
                    for label, records in rows.items()}
    final_check = load_object(root / "postcheck.json")
    verify_workload(plan, final_check, len(plan["primary"]["ids"]), greedy=True)
    if (final_check["plan_sha256"] != fingerprint(plan) or final_check["prompt"] != POST_STUDY_PROMPT
            or len(final_check["ids"]) != len(plan["primary"]["ids"]) or final_check["mask"] != plan["primary"]["mask"]):
        raise ValueError("post-study held-out result differs from the sealed plan or domain")
    accepted = (not stopped and
                (not modern or all(row["quality"]["status"] == "stable" for phase in PHASES
                                   for row in rows[f"model_{phase}"])) and
                all(measurements[f"model_{phase}"]["verdict"] == "候选稳定更快" for phase in plan["target_phases"]) and
                not any(row["verdict"] == "候选更慢" for phase in PHASES for row in rows[f"model_{phase}"]))
    return {**({"pilot": pilots, "pilot_pairs": sum(len(r["pairs"]) for r in pilots), "stop_reason": stopped,
                "unexecuted_pairs": len(plan["run_ids"]) * sum(6 * plan[key]["rounds"] for key in
                    ("local_settings", "stage_settings")) - completed} if modern else {}),
            "plan_sha256": fingerprint(plan), "runs": number, "pairs": completed, "model_calls": 0,
            "measurements": measurements, "post_study_held_out_passed": final_check["passed"],
            "recommendation": "apply_in_domain" if accepted else "retain_original"}


def verify_diagnosis(plan, diagnosis):
    if diagnosis["plan_sha256"] != fingerprint(plan) or not all(row.get("passed") is True for row in diagnosis["validation"].values()):
        raise ValueError("model diagnostics failed frozen acceptance; see diagnosis.json")
    length = len(plan["primary"]["ids"])
    cases = {"primary": length, "held_out": length, "out_of_domain": plan["out_of_domain_length"]}
    if plan.get("validation_version") == 2:
        cases["single_token"] = 1
    if set(diagnosis["validation"]) != set(cases):
        raise ValueError("incomplete model diagnostics")
    for name, size in cases.items():
        row = diagnosis["validation"][name]
        workload = plan["primary"] if name == "primary" else row
        if name == "held_out" and row["prompt"] != plan["held_out_prompt"]:
            raise ValueError("held-out prompt differs")
        if name == "single_token" and (row["ids"] != plan["primary"]["ids"][-1:] or row["mask"] != [1]):
            raise ValueError("single-token input differs")
        if len(workload["ids"]) != size or len(workload["mask"]) != size:
            raise ValueError("diagnostic workload size differs")
        verify_workload(plan, row, size, greedy=True, primary=name == "primary",
                        count=plan["validation_steps"] if name == "single_token" else 1)


def transfer_manifest(root, plan):
    files = [root / name for name in ("origin.zip", "plan.json", "survey.json", "diagnosis.json", "postcheck.json", "summary.json")]
    for number in range(1, len(plan["run_ids"]) + 1):
        files.extend(sorted((root / "runs" / f"{number:02d}").rglob("*.json")))
    return [f"{sha256(path)}  {path.relative_to(root).as_posix()}" for path in files]


def run_transfer(model_dir, root):
    plan = load_object(root / "plan.json")
    if (root / "SHA256SUMS").is_file():
        return verify_transfer(root)
    if not (root / "diagnosis.json").is_file():
        diagnose(model_dir, root)
    else:
        verify_diagnosis(plan, load_object(root / "diagnosis.json"))
    for number, run_id in enumerate(plan["run_ids"], 1):
        directory = root / "runs" / f"{number:02d}"
        if not (directory / "summary.json").is_file():
            if directory.exists() and "validation_version" not in plan:
                with execution_lock(directory.with_suffix(".lock")):
                    directory.rename(directory.with_name(f"{number:02d}-interrupted-{uuid4().hex[:8]}"))
            print(f"model worker {number}: {run_id}", file=sys.stderr, flush=True)
            subprocess.run([sys.executable, "-m", "kernalagent.model_transfer", "worker", str(model_dir), str(root), str(number)], check=True)
        prior = load_object(directory / "summary.json").get("pilot")
        if prior and prior[-1]["action"] == "stop":
            break
    if not (root / "postcheck.json").is_file():
        post_study_check(model_dir, root, plan)
    summary = summarize_transfer(root)
    save_result(root / "summary.json", summary)
    save_text(root / "SHA256SUMS", "\n".join(transfer_manifest(root, plan)) + "\n")
    return summary


def verify_transfer(root):
    manifest = transfer_manifest(root, load_object(root / "plan.json"))
    if manifest != (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        raise ValueError("model evidence SHA-256 manifest differs")
    summary = summarize_transfer(root)
    if summary != load_object(root / "summary.json"):
        raise ValueError("model evidence summary differs")
    return summary


def replay_quality(root):
    """Counterfactual decisions use only completed local A/A and the first two stage A/A pairs."""
    study = verify_transfer(root)
    plan = load_object(root / "plan.json")
    runs = []
    for number in range(1, study["runs"] + 1):
        run = load_object(root / "runs" / f"{number:02d}" / "summary.json")
        scenes = run["measurements"]
        if not scenes:
            continue
        decode = scenes["model_decode"]
        pairs = decode["pairs"]
        prefix = pairs[:2]
        local = scenes["local_decode"]["pairs"][:2]
        choice = resolution(measurement_quality(prefix), aa_threshold(prefix),
                            stage_ms=median(x for p in prefix for x in p["medians_ms"]),
                            local_ms=max(x for p in local for side in p["samples_ms"] for x in side),
                            speedup=plan["bound"]["decode"]["archived_local_speedup"],
                            isolated=plan["target_phases"] == ["decode"], retry=True)
        history = {}
        for name, row in scenes.items():
            samples = [x for p in row["pairs"] for side in p["samples_ms"] for x in side]
            history[name] = {"min_ms": min(samples), "median_ms": median(samples), "max_ms": max(samples),
                             "count": len(samples), "threshold_ms": row["threshold_ms"], "verdict": row["verdict"],
                             "quality": measurement_quality(row["pairs"])}
        runs.append({"run": number, "observed": history, "pilot_prefix": [p["id"] for p in prefix],
                     "counterfactual": choice, "avoidable_decode_pairs": len(pairs) - len(prefix) if choice["action"] == "stop" else 0})
    return {"source": "post_hoc_only", "original_pairs": study["pairs"], "runs": runs}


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
    freeze.add_argument("--calibrate", action="store_true")
    diagnostic = commands.add_parser("diagnose")
    diagnostic.add_argument("model_dir", type=Path)
    diagnostic.add_argument("root", type=Path)
    for command in ("run", "worker"):
        action = commands.add_parser(command)
        action.add_argument("model_dir", type=Path)
        action.add_argument("root", type=Path)
        if command == "worker":
            action.add_argument("number", type=int)
    commands.add_parser("replay").add_argument("root", type=Path)
    verify = commands.add_parser("verify")
    verify.add_argument("root", type=Path)
    args = parser.parse_args()
    if args.command == "survey":
        result = survey(args.model_dir, args.output)
    elif args.command == "plan":
        result = freeze_transfer(args.survey, args.output, decode_only=args.decode_only, calibrate=args.calibrate)
    elif args.command == "diagnose":
        result = diagnose(args.model_dir, args.root)
    elif args.command == "run":
        with execution_lock(args.root / "study.lock"):
            result = run_transfer(args.model_dir, args.root)
    elif args.command == "worker":
        run_once(args.model_dir, args.root, args.number)
        return
    elif args.command == "replay":
        result = replay_quality(args.root)
    else:
        result = verify_transfer(args.root)
    if args.command == "verify":
        result = {**result, "numeric_evidence": ("compact_tolerance_margin" if "pilot" in result else
                                                  "legacy_saved_pass_and_max_abs_error_only")}
    print(json.dumps(result, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
