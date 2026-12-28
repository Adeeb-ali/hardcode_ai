"""Step 3: zeros, shared products, adders and output range for all 36 weight matrices."""
import argparse
import json
from dataclasses import asdict

from fwllm import RESULTS_DIR
from fwllm.checkpoint import MATRICES, load, load_trained
from fwllm.fixed_matrix import analyse
from fwllm.quant import quantize_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ptq", action="store_true", help="round the original weights instead of using QAT")
    args = ap.parse_args()
    cfg, w = load() if args.ptq else load_trained()
    q = quantize_model(w)
    stats = [analyse(f"L{i}.{m}", layer[m][0]) for i, layer in enumerate(q["layers"]) for m in MATRICES]
    stats.append(analyse("embed", q["tok"][0]))

    cols = ["matrix", "shape", "weights", "zeros", "zero %", "shared", "products",
            "product adders", "tree adders", "adders", "adders / weight", "largest |y|", "y bits"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    tot = dict(weights=0, zeros=0, shared=0, products=0, pa=0, ta=0)
    for s in stats:
        n = s.rows * s.cols
        lines.append(f"| {s.name} | {s.rows}x{s.cols} | {n:,} | {s.zeros:,} | {100 * s.zeros / n:.1f} | {s.shared:,} | "
                     f"{s.distinct_products:,} | {s.product_adders:,} | {s.tree_adders:,} | {s.adders:,} | "
                     f"{s.adders / n:.3f} | {s.max_out:,} | {s.out_bits} |")
        for k, v in (("weights", n), ("zeros", s.zeros), ("shared", s.shared), ("products", s.distinct_products),
                     ("pa", s.product_adders), ("ta", s.tree_adders)):
            tot[k] += v
    lines.append(f"| **all 36** | | {tot['weights']:,} | {tot['zeros']:,} | {100 * tot['zeros'] / tot['weights']:.1f} | "
                 f"{tot['shared']:,} | {tot['products']:,} | {tot['pa']:,} | {tot['ta']:,} | {tot['pa'] + tot['ta']:,} | "
                 f"{(tot['pa'] + tot['ta']) / tot['weights']:.3f} | | |")
    src = "rounded original weights" if args.ptq else "QAT weights"
    text = (f"# Weight analysis\n\n4-bit weights ({src}), signed 8-bit inputs from -128 to 127.\n\n"
            "- **shared**: nonzero weights whose product already exists in the same column (same magnitude)\n"
            "- **products**: distinct product magnitudes over all columns\n"
            "- **product adders**: one adder for each odd magnitude 3, 5 or 7 per column; even ones are shifts\n"
            "- **tree adders**: two-input additions to sum each row's nonzero terms\n"
            "- **largest |y|**: largest possible output magnitude; **y bits** is the signed width it needs\n\n"
            + "\n".join(lines) + "\n")
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "weight_analysis.md").write_text(text)
    (RESULTS_DIR / "weight_analysis.json").write_text(json.dumps([asdict(s) for s in stats], indent=1) + "\n")
    print(text)


if __name__ == "__main__":
    main()
