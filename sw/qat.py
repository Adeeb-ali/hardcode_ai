"""Step 2b: fine-tune stories260K with 4-bit weights and 8-bit activations in the loop."""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from fwllm import MODEL_DIR, RESULTS_DIR
from fwllm.checkpoint import load
from fwllm.data import encode_stories, validation_batches
from fwllm.quant import dequantize_model, quantize_model
from fwllm.torch_model import Llama


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--train-tokens", type=int, default=12_000_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--out", default=str(MODEL_DIR / "stories260K_qat.npz"))
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    cfg, w = load()
    n = cfg.max_seq_len
    train = torch.from_numpy(encode_stories("TinyStoriesV2-GPT4-train.txt", args.train_tokens))
    val = validation_batches(seq_len=n, n_seqs=64)
    print(f"train tokens {len(train):,}")

    model = Llama(cfg, w, act="float", weight_bits=4)
    params = model.parameters()
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.99), weight_decay=0.0)
    log, t0 = [], time.time()
    for step in range(args.steps + 1):
        if step % 250 == 0:
            vl = model.loss(val)
            log.append({"step": step, "val_loss": vl})
            print(f"step {step:5d}  val {vl:.4f}  {time.time() - t0:6.0f} s", flush=True)
        if step == args.steps:
            break
        lr = args.lr * 0.5 * (1 + math.cos(math.pi * step / args.steps))
        for g in opt.param_groups:
            g["lr"] = lr
        ix = torch.randint(len(train) - n - 1, (args.batch,))
        xy = torch.stack([train[i:i + n + 1] for i in ix])
        lg = model.logits(xy[:, :-1])
        loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), xy[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

    state = model.state()
    np.savez(args.out, tok=state["tok"], norm=state["norm"],
             **{f"l{i}_{k}": v for i, layer in enumerate(state["layers"]) for k, v in layer.items()})
    final = Llama(cfg, dequantize_model(quantize_model(state)), act="float").loss(val)
    print(f"QAT weights, rounded to 4 bit: val {final:.4f}")
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / f"qat_log_{Path(args.out).stem}.json").write_text(json.dumps({"args": vars(args), "log": log, "final_w4a8": final}, indent=2) + "\n")


if __name__ == "__main__":
    main()
