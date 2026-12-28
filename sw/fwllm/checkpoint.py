"""Load the stories260K checkpoint as NumPy arrays."""
from dataclasses import dataclass

import numpy as np
import torch

from . import MODEL_DIR


@dataclass(frozen=True)
class Config:
    dim: int = 64
    n_layers: int = 5
    n_heads: int = 8
    n_kv_heads: int = 4
    vocab_size: int = 512
    hidden_dim: int = 172
    max_seq_len: int = 512
    norm_eps: float = 1e-5

    @property
    def head_dim(self):
        return self.dim // self.n_heads

    @property
    def kv_dim(self):
        return self.n_kv_heads * self.head_dim


MATRICES = ("wq", "wk", "wv", "wo", "w1", "w2", "w3")


def load(path=None):
    """Return (Config, dict) with float32 arrays named tok, norm, layers[i][name]."""
    path = path or MODEL_DIR / "weights" / "stories260K.pt"
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    sd = {k.removeprefix("_orig_mod."): v.float().numpy() for k, v in ckpt["model"].items()}
    a = ckpt["model_args"]
    cfg = Config(a["dim"], a["n_layers"], a["n_heads"], a["n_kv_heads"], a["vocab_size"],
                 sd["layers.0.feed_forward.w1.weight"].shape[0], a["max_seq_len"])
    layers = []
    for i in range(cfg.n_layers):
        p = f"layers.{i}."
        layers.append({
            "wq": sd[p + "attention.wq.weight"], "wk": sd[p + "attention.wk.weight"],
            "wv": sd[p + "attention.wv.weight"], "wo": sd[p + "attention.wo.weight"],
            "w1": sd[p + "feed_forward.w1.weight"], "w2": sd[p + "feed_forward.w2.weight"],
            "w3": sd[p + "feed_forward.w3.weight"],
            "attn_norm": sd[p + "attention_norm.weight"], "ffn_norm": sd[p + "ffn_norm.weight"],
        })
    assert np.array_equal(sd["tok_embeddings.weight"], sd["output.weight"])
    return cfg, {"tok": sd["tok_embeddings.weight"], "norm": sd["norm.weight"], "layers": layers}


def count_params(w):
    n = w["tok"].size + w["norm"].size
    return n + sum(v.size for layer in w["layers"] for v in layer.values())


def load_trained(path=None):
    """QAT weights saved by qat.py, in the same layout as load()."""
    cfg, base = load()
    path = path or MODEL_DIR / "stories260K_qat.npz"
    z = np.load(path)
    layers = [{k: z[f"l{i}_{k}"] for k in base["layers"][i]} for i in range(cfg.n_layers)]
    return cfg, {"tok": z["tok"], "norm": z["norm"], "layers": layers}
