"""Step 2: validation loss in float, after rounding, after QAT, and of the bit-exact integer model."""
import argparse
import json

import numpy as np
import torch

from fwllm import RESULTS_DIR
from fwllm.checkpoint import count_params, load, load_trained
from fwllm.data import validation_batches
from fwllm.intmodel import IntModel
from fwllm.quant import dequantize_model, quantize_model
from fwllm.torch_model import Llama

DATASETS = ("TinyStories-valid.txt", "TinyStoriesV2-GPT4-valid.txt")


def int_loss(model, batches):
    total, count = 0.0, 0
    for seq in torch.cat(batches).numpy():
        scores, sx = model.forward(seq[:-1])
        lg = model.real_logits(scores, sx)
        lg = lg - lg.max(axis=1, keepdims=True)
        lp = lg - np.log(np.exp(lg).sum(axis=1, keepdims=True))
        total -= lp[np.arange(len(seq) - 1), seq[1:]].sum()
        count += len(seq) - 1
    return total / count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", type=int, default=256)
    args = ap.parse_args()
    torch.set_num_threads(4)
    cfg, w = load()
    _, wq = load_trained()
    print(f"parameters: {count_params(w):,}")
    variants = {
        "float": lambda b: Llama(cfg, w).loss(b),
        "w4 rounded": lambda b: Llama(cfg, dequantize_model(quantize_model(w))).loss(b),
        "w4a8 rounded": lambda b: Llama(cfg, dequantize_model(quantize_model(w)), "float").loss(b),
        "w5a8 rounded": lambda b: Llama(cfg, dequantize_model(quantize_model(w, 5)), "float").loss(b),
        "w4a8 QAT": lambda b: Llama(cfg, dequantize_model(quantize_model(wq)), "float").loss(b),
        "integer model (QAT)": lambda b: int_loss(IntModel(cfg, quantize_model(wq)), b),
    }
    results = {}
    for name in DATASETS:
        batches = validation_batches(name, cfg.max_seq_len, args.seqs)
        tokens = sum(b[:, 1:].numel() for b in batches)
        results[name] = {"tokens": tokens}
        for label, fn in variants.items():
            results[name][label] = fn(batches)
            print(f"{name:30s} {label:22s} {results[name][label]:.4f}", flush=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "quant_loss.json").write_text(json.dumps(results, indent=2) + "\n")
    lines = ["| Model | " + " | ".join(DATASETS) + " |", "|---|" + "---|" * len(DATASETS)]
    for label in variants:
        lines.append(f"| {label} | " + " | ".join(f"{results[d][label]:.4f}" for d in DATASETS) + " |")
    (RESULTS_DIR / "quant_loss.md").write_text(
        f"# Validation loss\n\n{results[DATASETS[0]]['tokens']:,} tokens from the start of each validation file. "
        "Published loss of the float model: 1.2968.\n\n" + "\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
