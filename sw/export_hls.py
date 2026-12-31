"""Write the HLS headers and golden vectors from the integer model."""
import argparse
from pathlib import Path

from fwllm import BUILD_DIR
from fwllm.checkpoint import load, load_trained
from fwllm.data import encode_stories
from fwllm.intmodel import F_A, F_T, IntModel, sample
from fwllm.hlsgen import write_headers
from fwllm.quant import quantize_model


GREEDY = (0, 0)
SAMPLED = [(round(0.8 * (1 << F_T)), 3 << F_A), (round(1.2 * (1 << F_T)), 5 << F_A)]


def seed_at(pos, temp):
    return (0x9E3779B9 * (pos + 1) + temp) & 0xFFFFFFFF


def generate(model, n, temp=0, cutoff=0, start=1):
    ids = [start]
    for p in range(n - 1):
        scores, _ = model.forward(ids)
        ids.append(sample(scores[-1], temp, cutoff, seed_at(p, temp)))
    return ids


def write_vectors(model, sequences, vec_path, trace_path):
    """sequences: (token ids, temp, cutoff). One line per position: token pos temp cutoff seed next score."""
    with open(vec_path, "w") as fv, open(trace_path, "w") as ft:
        for seq, temp, cutoff in sequences:
            trace = []
            scores, _ = model.forward(seq, trace)
            for p, tok in enumerate(seq):
                seed = seed_at(p, temp) if temp else 0
                nxt = sample(scores[p], temp, cutoff, seed)
                fv.write(f"{tok} {p} {temp} {cutoff} {seed} {nxt} {scores[p, nxt]}\n")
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
    sequences = [(generate(model, 64), *GREEDY), (story.tolist(), *GREEDY)]
    sequences += [(generate(model, 48, *ts), *ts) for ts in SAMPLED]
    write_vectors(model, sequences, out / "vectors.txt", out / "trace.txt")
    short = [(generate(model, 3), *GREEDY), (generate(model, 3, *SAMPLED[0]), *SAMPLED[0])]
    write_vectors(model, short, out / "vectors_short.txt", out / "trace_short.txt")
    print("wrote", out)


if __name__ == "__main__":
    main()
