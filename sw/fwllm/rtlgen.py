"""Write designs A (general), B (constants) and C (fixed blocks) for one integer matrix.

All three share the ports and the pipeline:
  stage 1  register x
  stage 2  register products
  stage 3+ adder tree, four terms per register, ceil(log4(cols)) stages
"""
import math

import numpy as np

from .fixed_matrix import ODD_RECIPE, X_MAX, X_MIN, bits_signed, odd_part, product_range

GROUP = 4
W_BITS = 4
X_BITS = 8
GENERAL_PRODUCT = (min(a * b for a in (-8, 7) for b in (X_MIN, X_MAX)),
                   max(a * b for a in (-8, 7) for b in (X_MIN, X_MAX)))


def tree_stages(cols):
    return max(1, math.ceil(math.log(cols, GROUP)))


def latency(cols):
    return 2 + tree_stages(cols)


def out_bits(cols):
    lo, hi = GENERAL_PRODUCT
    return bits_signed(lo * cols, hi * cols)


class Writer:
    def __init__(self):
        self.decl, self.body = [], []

    def reg(self, name, lo, hi):
        self.decl.append(f"    reg signed [{bits_signed(lo, hi) - 1}:0] {name};")

    def seq(self, line):
        self.body.append(f"        {line}")


def emit_tree(wr, row, terms, stages):
    """terms: list of (sign, expr, lo, hi). Writes stage registers and returns (name, lo, hi)."""
    for st in range(stages):
        nxt = []
        for g in range(0, max(len(terms), 1), GROUP):
            group = terms[g:g + GROUP]
            name = f"s{st}_{row}_{g // GROUP}"
            if not group:
                wr.reg(name, 0, 0)
                wr.seq(f"{name} <= 0;")
                nxt.append(("+", name, 0, 0))
                continue
            lo = sum(t[2] if t[0] == "+" else -t[3] for t in group)
            hi = sum(t[3] if t[0] == "+" else -t[2] for t in group)
            expr = " ".join(f"{s} {e}" for s, e, _, _ in group).removeprefix("+ ")
            wr.reg(name, lo, hi)
            wr.seq(f"{name} <= {expr};")
            nxt.append(("+", name, lo, hi))
        terms = nxt
    assert len(terms) == 1
    return terms[0][1:]


def header(name, rows, cols, ow, general):
    ports = ["    input  wire clk", f"    input  wire [{cols * X_BITS - 1}:0] x",
             f"    output wire [{rows * ow - 1}:0] y"]
    if general:
        ports[1:1] = ["    input  wire w_en", f"    input  wire [{W_BITS - 1}:0] w_in"]
    return [f"module {name} (", ",\n".join(ports), ");"]


def assemble(name, rows, cols, wr, outs, general=False, extra_decl=(), extra_seq=()):
    ow = out_bits(cols)
    lines = ["`timescale 1ns / 1ps", "", "(* use_dsp = \"no\" *)"] + header(name, rows, cols, ow, general)
    lines += [f"    reg signed [{X_BITS - 1}:0] xr [0:{cols - 1}];", *extra_decl, *wr.decl, "",
              "    integer i;", "    always @(posedge clk) begin",
              f"        for (i = 0; i < {cols}; i = i + 1) xr[i] <= x[i * {X_BITS} +: {X_BITS}];",
              *extra_seq, *wr.body, "    end", ""]
    for r, (sig, _, _) in enumerate(outs):
        lines.append(f"    wire signed [{ow - 1}:0] y{r} = {sig};")
        lines.append(f"    assign y[{r * ow} +: {ow}] = y{r};")
    lines += ["", "endmodule", ""]
    return "\n".join(lines)


def design_general(name, rows, cols):
    """A: weights in a rewritable shift-register chain, general 4 x 8 multipliers."""
    wr = Writer()
    lo, hi = GENERAL_PRODUCT
    n = rows * cols * W_BITS
    decl = [f"    reg [{n - 1}:0] wreg;"]
    seq = [f"        if (w_en) wreg <= {{w_in, wreg[{n - 1}:{W_BITS}]}};"]
    outs = []
    for r in range(rows):
        terms = []
        for c in range(cols):
            p = f"p_{r}_{c}"
            wr.reg(p, lo, hi)
            k = (r * cols + c) * W_BITS
            wr.seq(f"{p} <= $signed(wreg[{k + W_BITS - 1}:{k}]) * xr[{c}];")
            terms.append(("+", p, lo, hi))
        outs.append(emit_tree(wr, r, terms, tree_stages(cols)))
    return assemble(name, rows, cols, wr, outs, True, decl, seq)


def design_constants(name, w):
    """B: the same structure as A with the weights as Verilog constants and plain *."""
    rows, cols = w.shape
    wr = Writer()
    lo, hi = GENERAL_PRODUCT
    outs = []
    for r in range(rows):
        terms = []
        for c in range(cols):
            p = f"p_{r}_{c}"
            v = int(w[r, c])
            lit = f"-5'sd{-v}" if v < 0 else f"5'sd{v}"
            wr.reg(p, lo, hi)
            wr.seq(f"{p} <= {lit} * xr[{c}];")
            terms.append(("+", p, lo, hi))
        outs.append(emit_tree(wr, r, terms, tree_stages(cols)))
    return assemble(name, rows, cols, wr, outs)


def design_fixed(name, w):
    """C: zero weights dropped, one shift-add product per odd magnitude and column, signs in the tree."""
    rows, cols = w.shape
    wr = Writer()
    for c in range(cols):
        odds = sorted({odd_part(abs(int(v)))[0] for v in w[:, c] if v != 0})
        for o in odds:
            p = f"q{o}_{c}"
            wr.reg(p, *product_range(o))
            rec = ODD_RECIPE[o]
            if rec is None:
                wr.seq(f"{p} <= xr[{c}];")
            else:
                op, shift = rec
                wr.seq(f"{p} <= (xr[{c}] <<< {shift}) {op} xr[{c}];")
    outs = []
    for r in range(rows):
        terms = []
        for c in range(cols):
            v = int(w[r, c])
            if v == 0:
                continue
            o, s = odd_part(abs(v))
            lo, hi = product_range(abs(v))
            expr = f"(q{o}_{c} <<< {s})" if s else f"q{o}_{c}"
            terms.append(("+" if v > 0 else "-", expr, lo, hi))
        outs.append(emit_tree(wr, r, terms, tree_stages(cols)))
    return assemble(name, rows, cols, wr, outs)


def write_designs(w, outdir, prefix="matrix"):
    w = np.asarray(w, dtype=np.int64)
    assert w.min() >= -8 and w.max() <= 7
    outdir.mkdir(parents=True, exist_ok=True)
    rows, cols = w.shape
    files = {
        "a": design_general(f"{prefix}_a", rows, cols),
        "b": design_constants(f"{prefix}_b", w),
        "c": design_fixed(f"{prefix}_c", w),
    }
    for k, text in files.items():
        (outdir / f"{prefix}_{k}.v").write_text(text)
    return {"rows": rows, "cols": cols, "out_bits": out_bits(cols), "latency": latency(cols)}
