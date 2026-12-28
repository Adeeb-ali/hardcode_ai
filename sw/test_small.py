"""Step 4 check: designs A, B and C on a handwritten 3 x 4 matrix with inputs I1 to I4."""
import numpy as np

from fwllm import BUILD_DIR
from fwllm.fixed_matrix import analyse
from fwllm.rtlgen import write_designs
from fwllm.sim import check

W = np.array([[3, 0, -6, 7],
              [-8, 5, 3, 0],
              [0, -1, 6, -8]])


def main():
    out = BUILD_DIR / "small"
    write_designs(W, out, "small")
    rng = np.random.default_rng(1)
    corners = np.array([[-128] * 4, [127] * 4, [127, -128, 127, -128], [-128, 127, -128, 127], [0] * 4])
    x = np.concatenate([corners, rng.integers(-128, 128, (500, 4))])
    print(analyse("small", W))
    ok = True
    for d in "abc":
        r = check(out / f"small_{d}.v", f"small_{d}", W, x, out / f"sim_{d}", general=d == "a")
        print(d, r)
        ok &= r["mismatches"] == 0 and r["latency"] == r["expected_latency"]
    print("PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
