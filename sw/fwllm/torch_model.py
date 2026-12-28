"""Batched PyTorch Llama used to measure validation loss, with optional 8-bit activations."""
import numpy as np
import torch
import torch.nn.functional as F

from .checkpoint import Config


def fake_quant(x, mode):
    """Round a vector per token to int8 with a symmetric scale. mode: None, 'float' or 'pow2'."""
    if mode is None:
        return x
    amax = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    s = amax / 127
    if mode == "pow2":
        s = torch.exp2(torch.ceil(torch.log2(s)))
    xq = torch.clamp(torch.round(x / s), -127, 127) * s
    return x + (xq - x).detach()


CLIP_RATIOS = torch.linspace(0.6, 1.0, 9)


@torch.no_grad()
def weight_scale(w, bits):
    """Per-row scale: the clip ratio of max|w| with the smallest squared rounding error."""
    qmax = 2 ** (bits - 1) - 1
    amax = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
    best_s, best_e = None, None
    for r in CLIP_RATIOS:
        s = amax * r / qmax
        e = ((torch.clamp(torch.round(w / s), -qmax - 1, qmax) * s - w) ** 2).sum(1, keepdim=True)
        best_s = s if best_s is None else torch.where(e < best_e, s, best_s)
        best_e = e if best_e is None else torch.minimum(e, best_e)
    return best_s


def fake_quant_weight(w, bits):
    """Per-row symmetric weight rounding with a straight-through gradient."""
    qmax = 2 ** (bits - 1) - 1
    s = weight_scale(w, bits)
    wq = torch.clamp(torch.round(w / s), -qmax - 1, qmax) * s
    return w + (wq - w).detach()


def rope_tables(cfg: Config, n):
    freqs = 1.0 / (10000.0 ** (torch.arange(0, cfg.head_dim, 2).float() / cfg.head_dim))
    ang = torch.outer(torch.arange(n).float(), freqs)
    return torch.cos(ang), torch.sin(ang)


def apply_rope(x, cos, sin):
    xr, xi = x[..., 0::2], x[..., 1::2]
    out = torch.stack((xr * cos - xi * sin, xr * sin + xi * cos), dim=-1)
    return out.flatten(-2)


class Llama:
    def __init__(self, cfg: Config, w, act=None, weight_bits=None):
        self.cfg, self.act, self.weight_bits = cfg, act, weight_bits
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))
        self.tok, self.norm = t(w["tok"]), t(w["norm"])
        self.layers = [{k: t(v) for k, v in layer.items()} for layer in w["layers"]]

    def rmsnorm(self, x, g):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.cfg.norm_eps) * g

    def linear(self, x, m):
        if self.weight_bits:
            m = fake_quant_weight(m, self.weight_bits)
        return fake_quant(x, self.act) @ m.T

    def parameters(self):
        return [self.tok, self.norm] + [v for layer in self.layers for v in layer.values()]

    def state(self):
        return {"tok": self.tok.detach().numpy(), "norm": self.norm.detach().numpy(),
                "layers": [{k: v.detach().numpy() for k, v in layer.items()} for layer in self.layers]}

    def logits(self, idx):
        cfg = self.cfg
        b, n = idx.shape
        cos, sin = rope_tables(cfg, n)
        tok = fake_quant_weight(self.tok, self.weight_bits) if self.weight_bits else self.tok
        h = tok[idx]
        rep = cfg.n_heads // cfg.n_kv_heads
        for L in self.layers:
            x = self.rmsnorm(h, L["attn_norm"])
            q = self.linear(x, L["wq"]).view(b, n, cfg.n_heads, cfg.head_dim)
            k = self.linear(x, L["wk"]).view(b, n, cfg.n_kv_heads, cfg.head_dim)
            v = self.linear(x, L["wv"]).view(b, n, cfg.n_kv_heads, cfg.head_dim)
            q, k = apply_rope(q, cos[:, None], sin[:, None]), apply_rope(k, cos[:, None], sin[:, None])
            k = k.repeat_interleave(rep, dim=2)
            v = v.repeat_interleave(rep, dim=2)
            a = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True)
            h = h + self.linear(a.transpose(1, 2).reshape(b, n, cfg.dim), L["wo"])
            x = self.rmsnorm(h, L["ffn_norm"])
            h = h + self.linear(F.silu(self.linear(x, L["w1"])) * self.linear(x, L["w3"]), L["w2"])
        return fake_quant(self.rmsnorm(h, self.norm), self.act) @ tok.T

    @torch.no_grad()
    def loss(self, batches):
        total, count = 0.0, 0
        for xy in batches:
            lg = self.logits(xy[:, :-1])
            total += F.cross_entropy(lg.reshape(-1, lg.shape[-1]), xy[:, 1:].reshape(-1), reduction="sum").item()
            count += xy[:, 1:].numel()
        return total / count
