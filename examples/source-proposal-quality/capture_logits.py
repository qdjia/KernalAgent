"""Capture inputs for the standalone logit soft cap from pinned SmolLM2 logits."""

from argparse import ArgumentParser
from pathlib import Path

import torch

from kernalagent.capture.attention_capture import MODEL, PROMPT, REVISION, generation_inputs, load_smol
from kernalagent.capture.attention_input import pack_tensor
from kernalagent.benchmarking.experiment import save_result
from kernalagent.benchmarking.pair import execution_lock
from kernalagent.evidence.portfolio import sha256
from kernalagent.capture.capture import PROMPT_SOURCE, UPSTREAM
from kernalagent.capture.replay import FORMAT
from kernalagent.runtime.inputs import load_entry


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path, default=Path(__file__).with_name("logit_softcap.py"))
    parser.add_argument("--entry", default="logit_softcap")
    parser.add_argument("--tokens", type=int, default=24)
    args = parser.parse_args()
    reference = load_entry(args.source.read_bytes().decode("utf-8"), args.source, args.entry)
    with execution_lock(Path.home() / ".kernalagent/gpu-benchmark.lock"), torch.inference_mode():
        model, tokenizer, hashes, version = load_smol(args.model_dir, REVISION, 0, "float16")
        length = args.tokens
        ids, mask = generation_inputs(tokenizer, length, 2)
        inputs = torch.tensor([ids], device="cuda")
        prefill = model(inputs, attention_mask=torch.tensor([mask], device="cuda"), use_cache=True)
        token = prefill.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        decode = model(token, attention_mask=torch.tensor([mask + [1]], device="cuda"),
                       past_key_values=prefill.past_key_values, use_cache=True)
        workload = {"model": MODEL, "revision": REVISION, "layer": model.config.num_hidden_layers,
                    "upstream_symbol": "LlamaForCausalLM.forward (logits producer)", "upstream_url": UPSTREAM,
                    "adapter": "Standalone logit postprocessing on captured logits, outside model forward",
                    "prompt_source": PROMPT_SOURCE, "prompt": PROMPT, "input_ids": ids, "attention_mask": mask,
                    "decode_token": token.item(), "vocabulary_slice": [0, 2048], "assets_sha256": hashes,
                    "transformers": version, "torch": torch.__version__, "cuda": torch.version.cuda,
                    "source_sha256": sha256(args.source)}
        scenarios = []
        for stage, result in (("prefill", prefill), ("decode", decode)):
            logits = result.logits[..., :2048]
            scenarios.append({"name": stage, "capture": {"format": FORMAT, "args": [{"tensor": pack_tensor(logits)}],
                              "output": pack_tensor(reference(logits)), "workload": {**workload, "stage": stage}}})
    save_result(args.output, {"warmup": 20, "samples": 35, "block_size": 4, "rounds": 3, "rtol": 0.001,
                              "atol": 0.0001, "scenarios": scenarios})


if __name__ == "__main__":
    main()
