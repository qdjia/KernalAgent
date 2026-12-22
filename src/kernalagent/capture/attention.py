"""Create a sealed-plan source from supported SDPA requests for each recorded stage."""

from kernalagent.capture.attention_input import BACKENDS, DEFAULT
from kernalagent.benchmarking.experiment import load_case, save_result
from kernalagent.benchmarking.workflow import link


def select_backend(probe, requested="auto"):
    supported = probe["backends"]
    if not supported[DEFAULT]["supported"]:
        raise ValueError(f"default SDPA failed: {supported[DEFAULT].get('reason', 'validation failed')}")
    if requested != "auto":
        row = supported.get(requested, {})
        if not row.get("supported"):
            raise ValueError(f"{requested} is unavailable: {row.get('reason', 'backend was not verified')}")
        return requested
    default = supported[DEFAULT]["actual_backend"]
    alternatives = [name for name in BACKENDS if supported[name]["supported"]]
    if not alternatives:
        raise ValueError("no forced SDPA backend passed the probe")
    return next((name for name in alternatives if name != default), alternatives[0])


def make_plan(capture_dir, output, prefill="auto", decode="auto"):
    from kernalagent.runtime.sdpa import probe_attention

    if output.exists():
        raise ValueError(f"choose a new Attention plan path: {output}")
    found = {}
    for stage in ("prefill", "decode"):
        path = capture_dir / f"{stage}.json"
        config, recorded = load_case(path)
        if config.operator != "attention" or recorded is None or recorded["workload"]["stage"] != stage:
            raise ValueError(f"{path}: incorrect Attention stage")
        found[stage] = (path, probe_attention(recorded))
    diagnostics = output.with_name(f"{output.stem}-backends.json")
    save_result(diagnostics, {stage: probe for stage, (_, probe) in found.items()})
    scenarios = []
    for stage, requested in (("prefill", prefill), ("decode", decode)):
        path, probe = found[stage]
        try:
            candidate = select_backend(probe, requested)
        except ValueError as error:
            raise ValueError(f"{stage}: {error}. See {diagnostics}") from error
        scenarios.append({"name": stage, "config": link(path, output), "candidate": candidate,
                          "block_size": 8 if stage == "prefill" else 32, "backend_probe": probe})
    save_result(output, {"baseline": DEFAULT, "candidate": scenarios[0]["candidate"], "rounds": 2,
                         "profile": False, "scenarios": scenarios})
    return output
