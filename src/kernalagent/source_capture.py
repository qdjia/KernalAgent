"""Capture the official LlamaRMSNorm forward called by a pinned SmolLM2 generation."""

import hashlib
import inspect
from pathlib import Path
from textwrap import dedent

from .attention_capture import MODEL, PROMPT, REVISION, generation_inputs, load_smol, validate_prompt_length
from .attention_input import pack_tensor
from .experiment import save_result, save_text
from .pair import execution_lock
from .portfolio import sha256
from .source_replay import FORMAT, restore_capture
from .source_rules import find_rewrites
from .source_runtime import check_reference, checked_call, load_entry, validate_inputs

TRANSFORMERS_VERSION = "4.57.6"
UPSTREAM = f"https://github.com/huggingface/transformers/blob/v{TRANSFORMERS_VERSION}/src/transformers/models/llama/modeling_llama.py"
PROMPT_SOURCE = "KernalAgent attention_capture.py public weather-station fixture (prompt and exact token IDs included)"
ENTRY = "llama_rms_norm"


def rms_norm_adapter(forward):
    raw, line = inspect.getsourcelines(inspect.unwrap(forward))
    official = "".join(raw)
    code = dedent(official).replace("def forward(self, hidden_states):", f"def {ENTRY}(hidden_states, weight, variance_epsilon):", 1)
    code = code.replace("self.weight", "weight").replace("self.variance_epsilon", "variance_epsilon")
    source = (f"# Adapted from Transformers v{TRANSFORMERS_VERSION} LlamaRMSNorm.forward (Apache-2.0).\n"
              f"# {UPSTREAM}#L{line}\nimport torch\n\n\n{code}")
    if [item.rule for item in find_rewrites(source, ENTRY)] != ["rms_norm"]:
        raise ValueError("official LlamaRMSNorm forward differs from the supported adapter")
    return source, official, line


def capture_rms_norm(model_dir, output, *, layer=6, tokens=264, padding=8):
    import torch
    from transformers import __version__ as transformers_version
    from transformers.models.llama.modeling_llama import LlamaRMSNorm

    from .benchmark import driver_version

    if transformers_version != TRANSFORMERS_VERSION:
        raise ValueError(f"capture requires Transformers {TRANSFORMERS_VERSION}")
    validate_prompt_length(tokens, padding)
    if output.exists():
        raise ValueError(f"choose a new RMSNorm capture directory: {output}")
    source, official, line = rms_norm_adapter(LlamaRMSNorm.forward)
    source_hash = hashlib.sha256(source.encode("utf-8")).hexdigest()
    symbol = "transformers.models.llama.modeling_llama.LlamaRMSNorm.forward"
    common = {"model": MODEL, "revision": REVISION, "revision_provider": "ModelScope", "transformers": transformers_version,
              "upstream_symbol": symbol, "upstream_url": f"{UPSTREAM}#L{line}", "upstream_line": line,
              "upstream_file_sha256": sha256(Path(inspect.getsourcefile(inspect.unwrap(LlamaRMSNorm.forward)))),
              "upstream_forward_sha256": hashlib.sha256(official.encode("utf-8")).hexdigest(),
              "source_sha256": source_hash, "adapter": "function signature replaces self with explicit weight and variance_epsilon; body unchanged otherwise",
              "layer": layer, "module": f"model.layers.{layer}.input_layernorm", "prompt": PROMPT,
              "prompt_source": PROMPT_SOURCE, "prompt_recipe": "bos + repeat tokenizer.encode(prompt), truncate, left pad"}
    captures = {}
    with execution_lock(Path.home() / ".kernalagent/gpu-benchmark.lock"):
        model, tokenizer, hashes, _ = load_smol(model_dir, REVISION, layer, "float16")
        ids, attention_mask = generation_inputs(tokenizer, tokens, padding)
        module = model.model.layers[layer].input_layernorm
        if type(module) is not LlamaRMSNorm:
            raise ValueError("expected an official LlamaRMSNorm instance")

        def record(normalizer, args, result):
            (hidden,) = args
            stage = {tokens: "prefill", 1: "decode"}.get(hidden.shape[-2])
            if stage is None or stage in captures:
                raise RuntimeError("unexpected RMSNorm call during the selected generation")
            captures[stage] = {"format": FORMAT, "args": [{"tensor": pack_tensor(hidden)}, {"tensor": pack_tensor(normalizer.weight)},
                                                           {"scalar": float(normalizer.variance_epsilon)}], "output": pack_tensor(result)}

        handle = module.register_forward_hook(record)
        try:
            with torch.inference_mode():
                generated = model.generate(input_ids=torch.tensor([ids], device="cuda"),
                                           attention_mask=torch.tensor([attention_mask], device="cuda"), use_cache=True,
                                           min_new_tokens=2, max_new_tokens=2, do_sample=False)
        finally:
            handle.remove()
        if captures.keys() != {"prefill", "decode"} or generated.shape[1] != tokens + 2:
            raise RuntimeError("expected one prompt prefill and one cached single token decode")
        common.update(assets_sha256=hashes, tokenizer=type(tokenizer).__name__, input_ids=ids, attention_mask=attention_mask,
                      generated_token_ids=generated[0, tokens:].tolist(), torch=torch.__version__, cuda=torch.version.cuda,
                      driver=driver_version())
        baseline = load_entry(source, output / "llama_rms_norm.py", ENTRY)
        with torch.no_grad():
            for stage, document in captures.items():
                inputs, expected = restore_capture(document)
                check = check_reference(checked_call(baseline, inputs), expected, {"rtol": 0, "atol": 0})
                document["workload"] = {**common, "stage": stage, "adapter_equivalence": check}
    spec = {"warmup": 20, "samples": 40, "block_size": 16, "rounds": 3, "rtol": 0.001, "atol": 0.0001,
            "scenarios": [{"name": stage, "capture": captures[stage]} for stage in ("prefill", "decode")]}
    settings = validate_inputs(spec, source, ENTRY)
    output.mkdir(parents=True, exist_ok=False)
    save_text(output / "llama_rms_norm.py", source)
    save_result(output / "inputs.json", spec)
    return {"entry": ENTRY, "source_sha256": source_hash,
            "scenarios": [{"name": case["name"], "args": case["args"], "reference": case["capture"]["workload"]["adapter_equivalence"]}
                          for case in settings["scenarios"]]}
