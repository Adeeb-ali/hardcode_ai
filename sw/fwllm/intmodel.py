"""Bit-exact integer model of stories260K. The hardware must reproduce every value here.

Number formats (F = fractional bits):
  residual h, q, k, v, attention and FFN values   int32, F_A = 12
  matrix inputs                                    int8, one dynamic scale SX per vector, F_S = 24
  weights                                          int4, one scale SW per row, F_W = 16
  KV cache                                         int16, keys F_K = 8, values F_A = 12
All rounding is (v + half) >> shift, an arithmetic shift, so it is identical in C++ and Verilog.

Sampling is Gumbel-max on the integer logits: temperature T has F_T = 8 fractional bits, the cutoff is in F_A, and the
random numbers come from xorshift32 seeded per token, so hardware and model draw the same token.
"""
from dataclasses import dataclass

import numpy as np

from .checkpoint import Config

F_A, F_S, F_W, F_G, F_K, F_ROPE, F_U = 12, 24, 16, 12, 8, 14, 10
EXP_ONE = 1 << 15
EPS = round(1e-5 * (1 << (2 * F_A)))
SILU_STEP, SILU_RANGE = 5, 16
LOG2E_SCALE = 30
F_T, GUMBEL_BITS = 8, 10


def rshift(v, s):
    """Round half up, then arithmetic shift right."""
    v = np.asarray(v, dtype=np.int64)
    return (v + (np.int64(1) << np.int64(s - 1))) >> np.int64(s) if s > 0 else v << np.int64(-s)


def clip(v, bits):
    lim = (1 << (bits - 1)) - 1
    return np.clip(v, -lim, lim)


def isqrt(v):
    v = np.asarray(v, dtype=np.int64)
    r = np.floor(np.sqrt(v.astype(np.float64))).astype(np.int64)
    r = np.where(r * r > v, r - 1, r)
    return np.where((r + 1) * (r + 1) <= v, r + 1, r)


def rope_table(cfg: Config):
    i = np.arange(cfg.head_dim // 2)
    freqs = 1.0 / (10000.0 ** (2 * i / cfg.head_dim))
    ang = np.outer(np.arange(cfg.max_seq_len), freqs)
    return np.round(np.cos(ang) * (1 << F_ROPE)).astype(np.int64), np.round(np.sin(ang) * (1 << F_ROPE)).astype(np.int64)


def exp2_table():
    f = np.arange(1 << F_U)
    return np.round(EXP_ONE * 2.0 ** (-f / (1 << F_U))).astype(np.int64)


def silu_table():
    n = 2 * SILU_RANGE << (F_A - SILU_STEP)
    a = (np.arange(n) - n // 2) * 2.0 ** (SILU_STEP - F_A)
    return np.round(a / (1 + np.exp(-a)) * (1 << F_A)).astype(np.int64)


def gumbel_table():
    u = (np.arange(1 << GUMBEL_BITS) + 0.5) / (1 << GUMBEL_BITS)
    return np.round(-np.log(-np.log(u)) * (1 << F_A)).astype(np.int64)


GUMBEL = gumbel_table()


def xorshift32(s):
    s ^= (s << 13) & 0xFFFFFFFF
    s ^= s >> 17
    return s ^ ((s << 5) & 0xFFFFFFFF)


def sample(scores, temp=0, cutoff=0, seed=0):
    """Next token from one row of integer logits: the first maximum when temp is 0, otherwise the largest
    logit + (temp * Gumbel noise) >> F_T among the logits within cutoff of the top."""
    scores = [int(v) for v in scores]
    best = max(range(len(scores)), key=lambda r: (scores[r], -r))
    if temp == 0:
        return best
    top, state, pick, pick_key = scores[best], seed & 0xFFFFFFFF, best, None
    for r, v in enumerate(scores):
        state = xorshift32(state)
        key = v + ((temp * int(GUMBEL[state >> (32 - GUMBEL_BITS)])) >> F_T)
        if v >= top - cutoff and (pick_key is None or key > pick_key):
            pick, pick_key = r, key
    return pick


LOG2E_C = round(np.log2(np.e) / np.sqrt(8) * (1 << LOG2E_SCALE))


@dataclass
class IntMatrix:
    w: np.ndarray
    sw: np.ndarray

    @classmethod
    def from_quant(cls, qs):
        q, s = qs
        return cls(q.astype(np.int64), np.round(s.astype(np.float64) * (1 << F_W)).astype(np.int64))


class IntModel:
    def __init__(self, cfg: Config, qmodel):
        self.cfg = cfg
        self.emb = IntMatrix.from_quant(qmodel["tok"])
        self.es = rshift(self.emb.sw, F_W - F_A)
        self.g_final = np.round(qmodel["norm"].astype(np.float64) * (1 << F_G)).astype(np.int64)
        self.layers = []
        for L in qmodel["layers"]:
            d = {k: IntMatrix.from_quant(L[k]) for k in ("wq", "wk", "wv", "wo", "w1", "w2", "w3")}
            d["g_attn"] = np.round(L["attn_norm"].astype(np.float64) * (1 << F_G)).astype(np.int64)
            d["g_ffn"] = np.round(L["ffn_norm"].astype(np.float64) * (1 << F_G)).astype(np.int64)
            self.layers.append(d)
        self.cos, self.sin = rope_table(cfg)
        self.exp2 = exp2_table()
        self.silu = silu_table()

    @staticmethod
    def quantize_vector(a):
        """int8 x with x = round(127 a / max|a|) through one reciprocal. Returns x and max|a|."""
        m = np.abs(a).max(axis=-1, keepdims=True)
        m_safe = np.maximum(m, 1)
        sh = np.maximum(bitlen(m_safe) - 16, 0)
        mn = m_safe >> sh
        rcp = (np.int64(127) << np.int64(24)) // mn
        x = rshift((a >> sh) * rcp, 24)
        return np.clip(x, -127, 127), m

    def rmsnorm_quant(self, h, g):
        a = h * g
        x, m = self.quantize_vector(a)
        mean = (h * h).sum(axis=-1, keepdims=True) >> 6
        sq = isqrt((mean + EPS) << 8)
        sx = (m << (F_S + 4)) // (127 * (1 << F_G) * sq)
        return x, sx

    def plain_quant(self, a):
        x, m = self.quantize_vector(a)
        return x, (m << (F_S - F_A)) // 127

    @staticmethod
    def matvec(m: IntMatrix, x):
        return x @ m.w.T

    @staticmethod
    def dequant(acc, m: IntMatrix, sx):
        return rshift(acc * m.sw * sx, F_W + F_S - F_A)

    def rope(self, v, pos):
        """v: (T, heads, head_dim) in F_A; pairs (2i, 2i+1) rotate by angle(pos, i)."""
        c, s = self.cos[pos][:, None, :], self.sin[pos][:, None, :]
        re, im = v[..., 0::2], v[..., 1::2]
        out = np.empty_like(v)
        out[..., 0::2] = rshift(re * c - im * s, F_ROPE)
        out[..., 1::2] = rshift(re * s + im * c, F_ROPE)
        return out

    def attention(self, q, kc, vc):
        """q: (T, H, hd) F_K; kc: (T, KV, hd) F_K; vc: (T, KV, hd) F_A. Causal. Returns (T, H*hd) F_A."""
        cfg = self.cfg
        n = q.shape[0]
        rep = cfg.n_heads // cfg.n_kv_heads
        out = np.zeros((n, cfg.n_heads, cfg.head_dim), dtype=np.int64)
        causal = np.tril(np.ones((n, n), dtype=bool))
        for h in range(cfg.n_heads):
            kv = h // rep
            acc = q[:, h, :] @ kc[:, kv, :].T
            u = (acc * LOG2E_C) >> (2 * F_K + LOG2E_SCALE - F_U)
            u = np.where(causal, u, np.iinfo(np.int64).min // 4)
            d = u.max(axis=1, keepdims=True) - u
            ip, fp = d >> F_U, d & ((1 << F_U) - 1)
            e = np.where(causal & (ip < 16), self.exp2[fp] >> np.minimum(ip, 63), 0)
            total = e.sum(axis=1, keepdims=True)
            rcp = (np.int64(1) << np.int64(38)) // total
            nv = e @ vc[:, kv, :]
            out[:, h, :] = rshift(nv * rcp, 38)
        return out.reshape(n, -1)

    def silu_mul(self, a1, a3):
        n = len(self.silu)
        idx = (a1 >> SILU_STEP) + n // 2
        s = np.where(idx >= n, a1, np.where(idx < 0, 0, self.silu[np.clip(idx, 0, n - 1)]))
        return rshift(s * a3, F_A)

    def forward(self, tokens, trace=None):
        """All positions of one sequence. Returns integer logits (T, vocab) in F_A and the final SX."""
        cfg = self.cfg
        tokens = np.asarray(tokens)
        n = len(tokens)
        pos = np.arange(n)
        h = self.emb.w[tokens] * self.es[tokens][:, None]
        for li, L in enumerate(self.layers):
            x, sx = self.rmsnorm_quant(h, L["g_attn"])
            q = self.dequant(self.matvec(L["wq"], x), L["wq"], sx).reshape(n, cfg.n_heads, cfg.head_dim)
            k = self.dequant(self.matvec(L["wk"], x), L["wk"], sx).reshape(n, cfg.n_kv_heads, cfg.head_dim)
            v = self.dequant(self.matvec(L["wv"], x), L["wv"], sx).reshape(n, cfg.n_kv_heads, cfg.head_dim)
            q16 = clip(rshift(self.rope(q, pos), F_A - F_K), 16)
            k16 = clip(rshift(self.rope(k, pos), F_A - F_K), 16)
            v16 = clip(v, 16)
            att = self.attention(q16, k16, v16)
            xa, sa = self.plain_quant(att)
            h = h + self.dequant(self.matvec(L["wo"], xa), L["wo"], sa)
            x, sx = self.rmsnorm_quant(h, L["g_ffn"])
            a1 = self.dequant(self.matvec(L["w1"], x), L["w1"], sx)
            a3 = self.dequant(self.matvec(L["w3"], x), L["w3"], sx)
            xb, sb = self.plain_quant(self.silu_mul(a1, a3))
            h = h + self.dequant(self.matvec(L["w2"], xb), L["w2"], sb)
            if trace is not None:
                trace.append({"layer": li, "x_attn": x, "k": k16, "v": v16, "h": h.copy()})
        x, sx = self.rmsnorm_quant(h, self.g_final)
        scores = self.dequant(self.matvec(self.emb, x), self.emb, sx)
        if trace is not None:
            trace.append({"x_final": x, "sx_final": sx})
        return scores, sx

    @staticmethod
    def real_logits(scores, sx=None):
        return scores.astype(np.float64) * 2.0 ** -F_A


def bitlen(v):
    v = np.asarray(v, dtype=np.int64)
    out = np.zeros_like(v)
    t = v.copy()
    for s in (32, 16, 8, 4, 2, 1):
        big = t >= (np.int64(1) << np.int64(s))
        out += np.where(big, s, 0)
        t = np.where(big, t >> np.int64(s), t)
    return out + (t > 0)
