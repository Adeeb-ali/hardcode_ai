"""Weight analysis for a hardwired integer matrix y = W x with signed 8-bit x."""
from dataclasses import dataclass

import numpy as np

X_MIN, X_MAX = -128, 127

# Odd product magnitudes as one shift and one add: 3x = 2x + x, 5x = 4x + x, 7x = 8x - x.
# Even magnitudes are shifts of these, so they cost no adder.
ODD_RECIPE = {1: None, 3: ("+", 1), 5: ("+", 2), 7: ("-", 3)}


def odd_part(m):
    s = 0
    while m % 2 == 0:
        m //= 2
        s += 1
    return m, s


def bits_signed(lo, hi):
    """Smallest two's-complement width that holds every integer in [lo, hi]."""
    b = 1
    while not (-(1 << (b - 1)) <= lo and hi <= (1 << (b - 1)) - 1):
        b += 1
    return b


def product_range(m):
    return min(m * X_MIN, m * X_MAX), max(m * X_MIN, m * X_MAX)


@dataclass
class MatrixStats:
    name: str
    rows: int
    cols: int
    zeros: int
    nonzeros: int
    shared: int
    distinct_products: int
    product_adders: int
    tree_adders: int
    max_out: int
    out_bits: int

    @property
    def adders(self):
        return self.product_adders + self.tree_adders


def column_products(col):
    """Distinct odd magnitudes a column needs, and how many shift-add adders build them."""
    odds = {odd_part(abs(int(v)))[0] for v in col if v != 0}
    adders = sum(1 for o in odds if o != 1)
    return odds, adders


def analyse(name, w):
    w = np.asarray(w, dtype=np.int64)
    rows, cols = w.shape
    nz = w != 0
    distinct = 0
    product_adders = 0
    for c in range(cols):
        col = w[:, c]
        distinct += len({abs(int(v)) for v in col if v != 0})
        product_adders += column_products(col)[1]
    per_row = nz.sum(axis=1)
    tree_adders = int(np.maximum(per_row - 1, 0).sum())
    hi = np.where(w > 0, w * X_MAX, w * X_MIN).sum(axis=1)
    lo = np.where(w > 0, w * X_MIN, w * X_MAX).sum(axis=1)
    max_out = int(max(hi.max(), -lo.min()))
    out_bits = max(bits_signed(int(a), int(b)) for a, b in zip(lo, hi))
    return MatrixStats(name, rows, cols, int((~nz).sum()), int(nz.sum()),
                       int(nz.sum()) - distinct, distinct, product_adders, tree_adders, max_out, out_bits)
