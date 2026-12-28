"""4-bit weight and 8-bit activation quantisation."""
import numpy as np
import torch

from .torch_model import weight_scale


def quantize_rows(w, bits=4):
    """Symmetric per-row quantisation with the same scale search as training. Returns int weights and scales."""
    qmax = 2 ** (bits - 1) - 1
    t = torch.from_numpy(np.ascontiguousarray(w, dtype=np.float32))
    s = weight_scale(t, bits)
    q = torch.clamp(torch.round(t / s), -qmax - 1, qmax)
    return q.numpy().astype(np.int8), s[:, 0].numpy().astype(np.float32)


def quantize_model(w, bits=4):
    """Quantise every matrix and the shared embedding. Norm scales stay in floating point here."""
    out = {"tok": quantize_rows(w["tok"], bits), "norm": w["norm"], "layers": []}
    for layer in w["layers"]:
        out["layers"].append({k: (quantize_rows(v, bits) if v.ndim == 2 else v) for k, v in layer.items()})
    return out


def dequantize_model(q):
    def deq(v):
        return v[0].astype(np.float32) * v[1][:, None] if isinstance(v, tuple) else v
    return {"tok": deq(q["tok"]), "norm": q["norm"],
            "layers": [{k: deq(v) for k, v in layer.items()} for layer in q["layers"]]}
