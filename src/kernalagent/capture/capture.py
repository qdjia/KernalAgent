"""Capture official Llama source calls from one pinned SmolLM2 generation."""

import hashlib
import inspect
from pathlib import Path
from textwrap import dedent
from unittest.mock import patch

from kernalagent.capture.attention_capture import MODEL, PROMPT, REVISION, generation_inputs, load_smol, validate_prompt_length
from kernalagent.capture.attention_input import pack_tensor
from kernalagent.benchmarking.experiment import save_result, save_text
from kernalagent.benchmarking.pair import execution_lock
from kernalagent.evidence.portfolio import sha256
from kernalagent.capture.replay import FORMAT, restore_capture
from kernalagent.optimization.rules import find_rewrites
from kernalagent.runtime.inputs import check_reference, checked_call, load_entry, validate_inputs

TRANSFORMERS_VERSION = "4.57.6"
UPSTREAM = f"https://github.com/huggingface/transformers/blob/v{TRANSFORMERS_VERSION}/src/transformers/models/llama/modeling_llama.py"
PROMPT_SOURCE = "KernalAgent attention_capture.py public weather-station fixture (prompt and exact token IDs included)"
ENTRY = "llama_rms_norm"
EAGER_ENTRY = "llama_eager_attention"
ROPE_ENTRY = "rope_query"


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


def capture_smol_source(model_dir, output, *, operator, layer, tokens, padding):
    import torch
    from transformers import __version__ as transformers_version
    from transformers.models.llama import modeling_llama

    from kernalagent.benchmarking.timing import driver_version

    if transformers_version != TRANSFORMERS_VERSION:
        raise ValueError(f"capture requires Transformers {TRANSFORMERS_VERSION}")
    validate_prompt_length(tokens, padding)
    if output.exists():
        raise ValueError(f"choose a new source capture directory: {output}")

    eager = operator == "capture-eager-attention"
    rope = operator == "capture-rope-query"
    repeat_hash, extra = {}, {}
    if eager:
        entry, target = EAGER_ENTRY, modeling_llama.eager_attention_forward
        raw, line = inspect.getsourcelines(target)
        official = "".join(raw)
        repeat = inspect.getsource(modeling_llama.repeat_kv)
        body = official.split("):\n", 1)[1].replace("module.num_key_value_groups", "num_key_value_groups").replace("module.training", "training")
        source = (f"# Adapted from Transformers v{TRANSFORMERS_VERSION} eager_attention_forward and repeat_kv (Apache-2.0).\n"
                  f"# {UPSTREAM}#L{line}\nimport torch\nfrom torch import nn\n\n\n{repeat}\n\n"
                  f"def {entry}(query, key, value, attention_mask, scaling, dropout, num_key_value_groups, training):\n{body}")
        repeat_hash = {"upstream_repeat_kv_sha256": hashlib.sha256(repeat.encode("utf-8")).hexdigest()}
        extra = {"outputs": ["attention_output", "attention_weights"], "capture_boundary": "after RoPE and KV cache update, before repeat_kv"}
        symbol, module_name = "eager_attention_forward", "self_attn"
        adaptation = "explicit num_key_value_groups and training in place of module; unused kwargs omitted; repeat_kv copied verbatim"
    elif rope:
        entry, target = ROPE_ENTRY, modeling_llama.apply_rotary_pos_emb
        raw, line = inspect.getsourcelines(target)
        official = "".join(raw)
        rotate = inspect.getsource(modeling_llama.rotate_half)
        source = (f"# Query branch of Transformers v{TRANSFORMERS_VERSION} apply_rotary_pos_emb (Apache-2.0).\n"
                  f"# {UPSTREAM}#L{line}\nimport torch\n\n\n{rotate}\n\n"
                  f"def {entry}(q, cos, sin):\n    cos = cos.unsqueeze(1)\n    sin = sin.unsqueeze(1)\n"
                  "    rotated = rotate_half(q)\n    return (q * cos) + (rotated * sin)\n")
        symbol, module_name = "apply_rotary_pos_emb", "self_attn"
        adaptation = "query branch with default unsqueeze_dim=1 and verbatim rotate_half; key branch omitted"
    else:
        entry, target = ENTRY, modeling_llama.LlamaRMSNorm.forward
        source, official, line = rms_norm_adapter(target)
        symbol, module_name = "LlamaRMSNorm.forward", "input_layernorm"
        adaptation = "function signature replaces self with explicit weight and variance_epsilon; body unchanged otherwise"
    source_hash = hashlib.sha256(source.encode("utf-8")).hexdigest()
    common = {"model": MODEL, "revision": REVISION, "revision_provider": "ModelScope", "transformers": transformers_version,
              "upstream_symbol": f"transformers.models.llama.modeling_llama.{symbol}",
              "upstream_url": f"{UPSTREAM}#L{line}", "upstream_line": line,
              "upstream_file_sha256": sha256(Path(inspect.getsourcefile(inspect.unwrap(target)))),
              "upstream_forward_sha256": hashlib.sha256(official.encode("utf-8")).hexdigest(), **repeat_hash,
              "source_sha256": source_hash, "adapter": adaptation, "layer": layer, "module": f"model.layers.{layer}.{module_name}",
              "prompt": PROMPT, "prompt_source": PROMPT_SOURCE,
              "prompt_recipe": "bos + repeat tokenizer.encode(prompt), truncate, left pad", **extra}
    captures = {}

    def record(stage, args, result):
        if stage is None or stage in captures:
            raise RuntimeError(f"unexpected {symbol} call during the selected generation")
        captures[stage] = {"format": FORMAT,
                           "args": [{"tensor": pack_tensor(arg)} if isinstance(arg, torch.Tensor) else {"scalar": arg} for arg in args],
                           "output": {"tuple": [pack_tensor(item) for item in result]} if eager else pack_tensor(result)}

    def tap_norm(module, args, result):
        (hidden,) = args
        stage = {tokens: "prefill", 1: "decode"}.get(hidden.shape[-2])
        record(stage, (hidden, module.weight, float(module.variance_epsilon)), result)

    def tap_eager(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        result = target(module, query, key, value, attention_mask, scaling, dropout=dropout, **kwargs)
        if module.layer_idx == layer:
            stage = {(tokens, tokens): "prefill", (1, tokens + 1): "decode"}.get((query.shape[-2], key.shape[-2]))
            record(stage, (query, key, value, attention_mask, float(scaling), float(dropout),
                           module.num_key_value_groups, module.training), result)
        return result

    def tap_rope(query, key, cos, sin, position_ids=None, unsqueeze_dim=1):
        if unsqueeze_dim != 1:
            raise ValueError("the query replay expects the official default unsqueeze_dim=1")
        result = target(query, key, cos, sin, position_ids, unsqueeze_dim)
        record({tokens: "prefill", 1: "decode"}.get(query.shape[-2]), (query, cos, sin), result[0])
        return result

    with execution_lock(Path.home() / ".kernalagent/gpu-benchmark.lock"):
        model, tokenizer, hashes, _ = load_smol(model_dir, REVISION, layer, "float16", attention="eager" if eager else "sdpa")
        ids, attention_mask = generation_inputs(tokenizer, tokens, padding)
        if eager:
            hook = patch.object(modeling_llama, "eager_attention_forward", tap_eager)
        elif rope:
            attention = model.model.layers[layer].self_attn
            forward = attention.forward

            def tap_layer(*args, **kwargs):
                with patch.object(modeling_llama, "apply_rotary_pos_emb", tap_rope):
                    return forward(*args, **kwargs)

            hook = patch.object(attention, "forward", tap_layer)
        else:
            module = model.model.layers[layer].input_layernorm
            if type(module) is not modeling_llama.LlamaRMSNorm:
                raise ValueError("expected an official LlamaRMSNorm instance")
            hook = module.register_forward_hook(tap_norm)
        with torch.inference_mode(), hook:
            generated = model.generate(input_ids=torch.tensor([ids], device="cuda"),
                                       attention_mask=torch.tensor([attention_mask], device="cuda"), use_cache=True,
                                       min_new_tokens=2, max_new_tokens=2, do_sample=False)
        if captures.keys() != {"prefill", "decode"} or generated.shape[1] != tokens + 2:
            raise RuntimeError("expected one prompt prefill and one cached single token decode")
        common.update(assets_sha256=hashes, tokenizer=type(tokenizer).__name__, input_ids=ids, attention_mask=attention_mask,
                      generated_token_ids=generated[0, tokens:].tolist(), torch=torch.__version__, cuda=torch.version.cuda,
                      driver=driver_version())
        if eager:
            common.update(model_query_heads=model.config.num_attention_heads, model_kv_heads=model.config.num_key_value_heads)
        path = output / f"{entry}.py"
        baseline = load_entry(source, path, entry)
        with torch.no_grad():
            for stage, document in captures.items():
                inputs, expected = restore_capture(document)
                check = check_reference(checked_call(baseline, inputs), expected, {"rtol": 0, "atol": 0})
                document["workload"] = {**common, "stage": stage, "adapter_equivalence": check}
    spec = {"warmup": 20, "samples": 40, "block_size": 16, "rounds": 3, "rtol": 0.001, "atol": 0.0001,
            "scenarios": [{"name": stage, "capture": captures[stage]} for stage in ("prefill", "decode")]}
    if rope:
        spec.update(samples=35, block_size=4)
    settings = validate_inputs(spec, source, entry)
    output.mkdir(parents=True, exist_ok=False)
    save_text(path, source)
    save_result(output / "inputs.json", spec)
    return {"entry": entry, "source_sha256": source_hash,
            "scenarios": [{"name": case["name"], "args": case["args"], "reference": case["capture"]["workload"]["adapter_equivalence"]}
                          for case in settings["scenarios"]]}
