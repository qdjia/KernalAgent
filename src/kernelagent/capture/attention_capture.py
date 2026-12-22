"""Capture exact SDPA calls from one real SmolLM2 greedy generation."""

import hashlib
from unittest.mock import patch

from kernelagent.capture.attention_input import describe, pack_tensor, restore_inputs, unpack_tensor, validate_input
from kernelagent.benchmarking.experiment import load_object, save_result

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
REVISION = "c134cb42e51e0d1f29041149173377c623c99b25"  # ModelScope repository revision
PROMPT = (
    "A weather station records temperature and wind every hour. "
    "Explain how to summarize a day of measurements and check for missing observations. "
)
FILES = ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
         "generation_config.json", "model.safetensors")
PINNED_SHA256 = dict(zip(FILES, (
    "8eb740e8bbe4cff95ea7b4588d17a2432deb16e8075bc5828ff7ba9be94d982a",
    "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
    "4ec77d44f62efeb38d7e044a1db318f6a939438425312dfa333b8382dbad98df",
    "2b7379f3ae813529281a5c602bc5a11c1d4e0a99107aaa597fe936c1e813ca52",
    "87b916edaaab66b3899b9d0dd0752727dff6666686da0504d89ae0a6e055a013",
    "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c",
)))


def load_smol(model_dir, revision, layer, dtype, *, attention="sdpa"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, __version__ as transformers_version

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for SmolLM2 capture")
    hashes = {}
    for name in FILES:
        with (model_dir / name).open("rb") as stream:
            hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    if revision == REVISION and hashes != PINNED_SHA256:
        mismatches = ", ".join(name for name in FILES if hashes[name] != PINNED_SHA256[name])
        raise ValueError(f"local assets do not match {MODEL} at {revision}: {mismatches}")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False,
                                                 use_safetensors=True, attn_implementation=attention,
                                                 dtype=getattr(torch, dtype)).eval().to("cuda")
    if model.config.model_type != "llama" or not 0 <= layer < model.config.num_hidden_layers:
        raise ValueError("capture expects the Llama-style SmolLM2 architecture and an existing layer")
    return model, tokenizer, hashes, transformers_version


def validate_prompt_length(tokens, padding):
    if not 0 <= padding < tokens - 1 or tokens > 1024 or tokens < 8 or padding > 64:
        raise ValueError("capture requires 8–1024 prompt positions and at most 64 left-padding positions")


def generation_inputs(tokenizer, tokens, padding, prompt=PROMPT):
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    real_tokens = tokens - padding
    prefix = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []
    ids = [tokenizer.pad_token_id] * padding + (prefix + prompt_ids * (real_tokens // len(prompt_ids) + 1))[:real_tokens]
    attention_mask = [0] * padding + [1] * real_tokens
    return ids, attention_mask


def capture(model_dir, output, revision=REVISION, *, layer=6, tokens=264, padding=8, dtype="float16"):
    import torch
    from transformers.models.llama import modeling_llama

    from kernelagent.benchmarking.timing import driver_version, verify

    validate_prompt_length(tokens, padding)
    if output.exists():
        raise ValueError(f"choose a new attention capture directory: {output}")
    model, tokenizer, hashes, transformers_version = load_smol(model_dir, revision, layer, dtype)
    ids, attention_mask = generation_inputs(tokenizer, tokens, padding)
    captured = {}
    original = torch.nn.functional.scaled_dot_product_attention
    normal_sdpa = modeling_llama.ALL_ATTENTION_FUNCTIONS["sdpa"]

    def tap(selected, query, key, value, mask, *args, **kwargs):
        if selected.layer_idx != layer:
            return normal_sdpa(selected, query, key, value, mask, *args, **kwargs)

        def record(q, k, v, *, attn_mask, dropout_p, scale, is_causal, enable_gqa=False):
            if dropout_p != 0:
                raise RuntimeError("capture requires inference without attention dropout")
            stage = "prefill" if q.shape[-2] == tokens and k.shape[-2] == tokens else "decode"
            if stage in captured or (stage == "decode" and (q.shape[-2] != 1 or k.shape[-2] != tokens + 1)):
                raise RuntimeError("unexpected SDPA call for the selected layer or cache length")
            flags = {"scale": q.shape[-1] ** -0.5 if scale is None else float(scale),
                     "is_causal": bool(is_causal), "enable_gqa": bool(enable_gqa)}
            result = original(q, k, v, attn_mask=attn_mask, dropout_p=0.0, **flags)
            tensors = {name: pack_tensor(tensor) for name, tensor in (("q", q), ("k", k), ("v", v), ("output", result))}
            if attn_mask is not None:
                tensors["mask"] = pack_tensor(attn_mask)
            captured[stage] = {"format": "sdpa_replay_v1", "tensors": tensors, "sdpa": flags,
                               "workload": {"stage": stage, "model_q": describe(query), "model_k": describe(key),
                                            "model_v": describe(value)}}
            return result

        with patch.object(torch.nn.functional, "scaled_dot_product_attention", record):
            return normal_sdpa(selected, query, key, value, mask, *args, **kwargs)

    with torch.inference_mode(), patch.object(modeling_llama, "ALL_ATTENTION_FUNCTIONS", {"sdpa": tap}):
        generated = model.generate(input_ids=torch.tensor([ids], device="cuda"),
                                   attention_mask=torch.tensor([attention_mask], device="cuda"), use_cache=True,
                                   min_new_tokens=2, max_new_tokens=2, do_sample=False)
    if captured.keys() != {"prefill", "decode"} or generated.shape[1] != tokens + 2:
        raise RuntimeError("did not capture exactly one prefill and one cached decode during generation")
    generated_ids = generated[0, tokens:].tolist()
    common = {"model": MODEL, "revision": revision, "revision_provider": "ModelScope", "assets_sha256": hashes,
              "transformers": transformers_version, "tokenizer": type(tokenizer).__name__, "dtype": dtype,
              "layer": layer, "prompt": PROMPT, "prompt_recipe": "bos + repeat tokenizer.encode(prompt), truncate, left pad",
              "input_ids": ids, "attention_mask": attention_mask, "generated_token_ids": generated_ids,
              "model_query_heads": model.config.num_attention_heads, "model_kv_heads": model.config.num_key_value_heads,
              "torch": torch.__version__, "cuda": torch.version.cuda, "driver": driver_version()}
    del model, generated
    output.mkdir(parents=True, exist_ok=False)
    checks = {}
    for stage, recorded in captured.items():
        path = output / f"{stage}-sdpa.json"
        recorded["workload"].update(common)
        save_result(path, recorded)
        restored = load_object(path)
        shape = restored["tensors"]["q"]["shape"]
        validate_input(restored, shape, dtype)
        q, k, v, *mask = restore_inputs(restored, "cuda")
        expected = unpack_tensor(restored["tensors"]["output"], "cuda")
        actual = original(q, k, v, attn_mask=mask[0] if mask else None, dropout_p=0.0, **restored["sdpa"])
        check = verify(actual, expected, rtol=1e-3, atol=1e-3)
        if not check["passed"]:
            raise RuntimeError(f"{stage} SDPA replay differs from the generated layer output: {check}")
        checks[stage] = {**check, "rtol": 1e-3, "atol": 1e-3}
        recorded["workload"]["capture_replay_check"] = checks[stage]
        save_result(path, recorded)
        save_result(output / f"{stage}.json", {"operator": "attention", "shape": shape, "dtype": dtype,
                                              "warmup": 30, "samples": 50, "seed": 0, "input_file": path.name})
    return checks
