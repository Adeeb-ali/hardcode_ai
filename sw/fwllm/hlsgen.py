"""Write the C++ headers of the HLS engine: weight ROMs, scales, tables and the hardwired Wk of layer 0."""
import numpy as np

from . import intmodel as im
from .fixed_matrix import ODD_RECIPE, bits_signed, odd_part, product_range

ROM64 = ("wq", "wk", "wv", "wo", "w1", "w3")


def pack_rows(w):
    """int4 rows -> uint64 words, column c at bits 4 (c % 16) of word c // 16."""
    rows, cols = w.shape
    words = -(-cols // 16)
    out = np.zeros((rows, words), dtype=np.uint64)
    u = (w.astype(np.int64) & 0xF).astype(np.uint64)
    for c in range(cols):
        out[:, c // 16] |= u[:, c] << np.uint64(4 * (c % 16))
    return out


def c_array(name, ctype, arr, per_line=8):
    arr = np.asarray(arr)
    dims = "".join(f"[{d}]" for d in arr.shape)
    fmt = (lambda v: f"0x{int(v):016x}ULL") if ctype == "uint64_t" else (lambda v: str(int(v)))
    flat = [fmt(v) for v in arr.reshape(-1)]
    body = ",\n".join("    " + ", ".join(flat[i:i + per_line]) for i in range(0, len(flat), per_line))
    return f"static const {ctype} {name}{dims} = {{\n{body}\n}};\n"


def rom64_layout(model):
    """Row offsets of every 64-column matrix inside one ROM: five layer pages, then the embedding."""
    offsets, row = {}, 0
    for k in ROM64:
        offsets[k] = row
        row += model.layers[0][k].w.shape[0]
    return offsets, row


def weights_header(model: im.IntModel):
    offsets, stride = rom64_layout(model)
    w64 = [L[k].w for L in model.layers for k in ROM64] + [model.emb.w]
    sw64 = [L[k].sw for L in model.layers for k in ROM64] + [model.emb.sw]
    out = ["#pragma once", "#include <stdint.h>", "",
           f"#define LOG2E_C {im.LOG2E_C}LL", f"#define EPS {im.EPS}LL",
           f"#define PAGE {stride}", f"#define OFF_EMB {stride * len(model.layers)}",
           *[f"#define OFF_{k.upper()} {v}" for k, v in offsets.items()], ""]
    out.append(c_array("W64", "uint64_t", pack_rows(np.concatenate(w64)), 4))
    out.append(c_array("SW64", "int32_t", np.concatenate(sw64)))
    out.append(c_array("W_W2", "uint64_t", pack_rows(np.concatenate([L["w2"].w for L in model.layers])), 4))
    out.append(c_array("SW_W2", "int32_t", np.concatenate([L["w2"].sw for L in model.layers])))
    out.append(c_array("ES_EMB", "int32_t", model.es))
    out.append(c_array("G_ATTN", "int32_t", np.stack([L["g_attn"] for L in model.layers])))
    out.append(c_array("G_FFN", "int32_t", np.stack([L["g_ffn"] for L in model.layers])))
    out.append(c_array("G_FINAL", "int32_t", model.g_final))
    out.append(c_array("ROPE_COS", "int32_t", model.cos))
    out.append(c_array("ROPE_SIN", "int32_t", model.sin))
    out.append(c_array("EXP2_LUT", "int32_t", model.exp2, 16))
    out.append(c_array("SILU_LUT", "int32_t", model.silu, 16))
    out.append(c_array("GUMBEL_LUT", "int32_t", im.GUMBEL, 16))
    return "\n".join(out)


def fixed_matvec_header(w, name="wk0_fixed"):
    """Shift-add C++ for y = W x with W known: zero weights dropped, products shared per column."""
    rows, cols = w.shape
    lines = ["#pragma once", "#include <ap_int.h>", "",
             f"static void {name}(const ap_int<8> x[{cols}], ap_int<32> y[{rows}]) {{",
             "#pragma HLS INLINE off", "#pragma HLS PIPELINE II=1"]
    for c in range(cols):
        for o in sorted({odd_part(abs(int(v)))[0] for v in w[:, c] if v != 0}):
            b = bits_signed(*product_range(o))
            rec = ODD_RECIPE[o]
            expr = f"x[{c}]" if rec is None else f"(ap_int<{b}>(x[{c}]) << {rec[1]}) {rec[0]} x[{c}]"
            lines.append(f"    const ap_int<{b}> q{o}_{c} = {expr};")
    for r in range(rows):
        terms, lo, hi = [], 0, 0
        for c in range(cols):
            v = int(w[r, c])
            if v == 0:
                continue
            o, s = odd_part(abs(v))
            plo, phi = product_range(abs(v))
            lo, hi = (lo + plo, hi + phi) if v > 0 else (lo - phi, hi - plo)
            b = bits_signed(plo, phi)
            t = f"(ap_int<{b}>(q{o}_{c}) << {s})" if s else f"q{o}_{c}"
            terms.append(("+ " if v > 0 else "- ") + t)
        b = bits_signed(lo, hi)
        expr = " ".join(terms).removeprefix("+ ") if terms else "0"
        lines.append(f"    y[{r}] = ap_int<{b}>({expr});")
    lines += ["}", ""]
    return "\n".join(lines)


def write_headers(model: im.IntModel, outdir):
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "weights.h").write_text(weights_header(model))
    (outdir / "wk0_fixed.h").write_text(fixed_matvec_header(model.layers[0]["wk"].w))
