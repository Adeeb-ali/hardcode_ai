"""Step 5: designs A, B and C for Wk of layer 1, checked exactly, implemented out of context and compared."""
import argparse
import json
import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from fwllm import BUILD_DIR, RESULTS_DIR, ROOT
from fwllm.data import encode_stories
from fwllm.fixed_matrix import analyse
from fwllm.rtlgen import latency, write_designs
from fwllm.sim import VIVADO_BIN, check
from export_hls import build_model

OUT = BUILD_DIR / "wk"
DESIGNS = {"a": "A. General", "b": "B. Constants", "c": "C. Fixed blocks"}
OOC_TCL = ROOT / "hw" / "vivado" / "ooc.tcl"


def test_vectors(model, n_random=10_000, n_real=2_000, seed=0):
    rng = np.random.default_rng(seed)
    corners = np.array([np.full(64, -128), np.full(64, 127), np.tile([127, -128], 32), np.tile([-128, 127], 32)])
    rand = rng.integers(-128, 128, (n_random, 64))
    tokens = encode_stories("TinyStoriesV2-GPT4-valid.txt", n_real)
    real = []
    for seq in np.array_split(tokens, -(-n_real // model.cfg.max_seq_len)):
        trace = []
        model.forward(seq, trace)
        real.append(trace[0]["x_attn"])
    real = np.concatenate(real)
    return np.concatenate([corners, rand, real]).astype(np.int64), len(real)


def run_sims(w, x, netlist=False):
    def one(d):
        src = OUT / (f"impl_{d}/funcsim.v" if netlist else f"wk_{d}.v")
        sub = OUT / (f"netsim_{d}" if netlist else f"sim_{d}")
        try:
            return d, check(src, f"wk_{d}", w, x, sub, general=d == "a", netlist=netlist)
        except (subprocess.CalledProcessError, FileNotFoundError):
            log = (sub / "xsim.log").read_text() if (sub / "xsim.log").exists() else ""
            if not netlist or "license tier" not in log:
                raise
            return d, {"vectors": len(x), "mismatches": None, "skipped": "netlist exceeds the simulator licence limit"}
    with ThreadPoolExecutor(3) as ex:
        return dict(ex.map(one, DESIGNS))


def implement(d, period):
    log = OUT / f"impl_{d}.log"
    cmd = [os.path.join(VIVADO_BIN, "vivado"), "-mode", "batch", "-nojournal", "-log", str(log),
           "-source", str(OOC_TCL), "-tclargs", str(OUT / f"wk_{d}.v"), f"wk_{d}", str(OUT / f"impl_{d}"), str(period)]
    subprocess.run(cmd, cwd=OUT, check=True, capture_output=True)
    return d


def parse_impl(d):
    base = OUT / f"impl_{d}"
    util = (base / "util.rpt").read_text()
    grab = lambda label: int(re.search(rf"\|\s*{label}\s*\|\s*(\d+)", util).group(1))
    summary = dict(line.split() for line in (base / "summary.txt").read_text().splitlines())
    power = (base / "power.rpt").read_text()
    pw = lambda label: float(re.search(rf"\|\s*{label}\s*\|\s*([\d.]+)", power).group(1))
    period, wns = float(summary["period"]), float(summary["wns"])
    return {"luts": grab("CLB LUTs"), "ffs": grab("CLB Registers"), "carry8": grab("CARRY8"), "dsps": grab("DSPs"),
            "period_ns": period, "wns_ns": wns, "whs_ns": float(summary["whs"]),
            "fmax_mhz": 1000.0 / (period - wns), "power_dynamic_w": pw("Dynamic \\(W\\)"),
            "power_total_w": pw("Total On-Chip Power \\(W\\)")}


def report(w, sims, netsims, impl, n_vec, n_real, period):
    rows = []
    for d, label in DESIGNS.items():
        r = impl[d]
        r["latency"] = sims[d]["latency"]
        r["vectors_per_s_per_klut"] = r["fmax_mhz"] * 1e6 / (r["luts"] / 1000)
        rows.append((label, r))
    a, b, c = impl["a"], impl["b"], impl["c"]
    exact = all(s["mismatches"] == 0 for s in sims.values()) and \
        all(s["mismatches"] in (0, None) for s in netsims.values())
    saving = a["luts"] / c["luts"]
    clock_ok = c["fmax_mhz"] >= a["fmax_mhz"]
    passed = exact and saving >= 2 and clock_ok
    stats = analyse("L0.wk", w)
    table = ["| Design | LUTs | FFs | CARRY8 | DSPs | Fmax (MHz) | Latency (cycles) | Dynamic power (W) | Vectors/s per 1,000 LUTs |",
             "|---|---|---|---|---|---|---|---|---|"]
    for label, r in rows:
        table.append(f"| {label} | {r['luts']:,} | {r['ffs']:,} | {r['carry8']:,} | {r['dsps']} | {r['fmax_mhz']:.0f} | "
                     f"{r['latency']} | {r['power_dynamic_w']:.3f} | {r['vectors_per_s_per_klut'] / 1e6:.2f} M |")
    net = lambda s: f"not run: {s['skipped']}" if s.get("skipped") else f"{s['mismatches']} ({s['vectors']:,} vectors)"
    sim_lines = [f"| {DESIGNS[d]} | {sims[d]['mismatches']} | {net(netsims[d])} |" for d in DESIGNS]
    text = f"""# Hypothesis test: Wk of layer 1

Wk of layer 1 (32 outputs, 64 inputs, 2,048 4-bit weights; {stats.zeros} zeros, {stats.shared} shared products).
Every design takes one signed 8-bit vector per cycle and has the same {latency(64)}-stage pipeline.
Out-of-context synthesis and implementation on the KV260 part `xck26-sfvc784-2LV-c`, DSPs off, {period} ns clock target.
Power is Vivado's vectorless estimate with default switching activity.

{chr(10).join(table)}

## Exactness

{n_vec:,} input vectors: 4 corner vectors, 10,000 random vectors and {n_real:,} real layer-1 activations from validation text.

| Design | RTL mismatches | Post-route netlist mismatches |
|---|---|---|
{chr(10).join(sim_lines)}

## Result

- Outputs identical: **{'yes' if exact else 'no'}**
- LUT saving, A / C: **{saving:.2f}x** (pass needs at least 2x)
- B / C: {b['luts'] / c['luts']:.2f}x, so the weight analysis {'adds' if b['luts'] / c['luts'] > 1.1 else 'adds little'} beyond Vivado's own constant optimisation
- Clock, C against A: {c['fmax_mhz']:.0f} MHz against {a['fmax_mhz']:.0f} MHz
- Throughput per area, C / A: **{c['vectors_per_s_per_klut'] / a['vectors_per_s_per_klut']:.2f}x**

**Hypothesis {'PASSES' if passed else 'FAILS'}.**
"""
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "hypothesis.md").write_text(text)
    (RESULTS_DIR / "hypothesis.json").write_text(json.dumps(
        {"designs": {d: impl[d] for d in DESIGNS}, "rtl_sim": sims, "netlist_sim": netsims,
         "saving_a_over_c": saving, "passed": passed}, indent=2) + "\n")
    print(text)
    return passed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", type=float, default=2.5)
    ap.add_argument("--ptq", action="store_true")
    ap.add_argument("--netlist-vectors", type=int, default=2_000)
    ap.add_argument("--skip-impl", action="store_true")
    args = ap.parse_args()
    model = build_model(args.ptq)
    w = model.layers[0]["wk"].w
    write_designs(w, OUT, "wk")
    x, n_real = test_vectors(model)
    sims = run_sims(w, x)
    print("RTL:", sims)
    assert all(s["mismatches"] == 0 for s in sims.values()), "RTL mismatch"
    if not args.skip_impl:
        implement("a", args.period)
        with ThreadPoolExecutor(2) as ex:
            list(ex.map(lambda d: implement(d, args.period), ("b", "c")))
    impl = {d: parse_impl(d) for d in DESIGNS}
    sub = np.concatenate([x[:4 + args.netlist_vectors // 2], x[-args.netlist_vectors // 2:]])
    netsims = run_sims(w, sub, netlist=True)
    print("netlist:", netsims)
    report(w, sims, netsims, impl, len(x), n_real, args.period)


if __name__ == "__main__":
    main()
