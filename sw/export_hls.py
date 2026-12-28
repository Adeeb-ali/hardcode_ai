"""Write the HLS headers and golden vectors from the integer model."""
import argparse
from pathlib import Path

from fwllm import BUILD_DIR
from fwllm.checkpoint import load, load_trained
from fwllm.data import encode_stories
from fwllm.intmodel import IntModel
from fwllm.hlsgen import write_headers
from fwllm.quant import quantize_model


def greedy(model, n, start=1):
    ids = [start]
    for _ in range(n - 1):
        scores, _ = model.forward(ids)
        ids.append(int(scores[-1].argmax()))
    return ids


def write_vectors(model, sequences, vec_path, trace_path):
    with open(vec_path, "w") as fv, open(trace_path, "w") as ft:
        for seq in sequences:
            trace = []
            scores, _ = model.forward(seq, trace)
            best = scores.argmax(axis=1)
            for p, tok in enumerate(seq):
                fv.write(f"{tok} {p} {best[p]} {scores[p, best[p]]}\n")
                ft.write(" ".join(str(v) for t in trace[:-1] for v in t["h"][p]) + "\n")


def build_model(ptq=False):
    cfg, w = load() if ptq else load_trained()
    return IntModel(cfg, quantize_model(w))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ptq", action="store_true")
    ap.add_argument("--out", default=str(BUILD_DIR / "hls_gen"))
    args = ap.parse_args()
    out = Path(args.out)
    model = build_model(args.ptq)
    write_headers(model, out)
    story = encode_stories("TinyStoriesV2-GPT4-valid.txt", 160)
    write_vectors(model, [greedy(model, 64), story.tolist()], out / "vectors.txt", out / "trace.txt")
    short = [greedy(model, 3)]
    write_vectors(model, short, out / "vectors_short.txt", out / "trace_short.txt")
    print("wrote", out)


if __name__ == "__main__":
    main()
