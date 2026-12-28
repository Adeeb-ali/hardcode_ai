"""On the board: check every output against the golden vectors, then measure speed.   sudo python3 test_board.py"""
import os
import sys
import time

from fwllm import HERE, FixedWeightLLM


def read_rails():
    try:
        from pynq import get_rails
        return {name: rail.power.value for name, rail in get_rails().items() if rail.power is not None}
    except Exception:
        return {}


def main():
    llm = FixedWeightLLM()
    bad = n = 0
    for line in open(os.path.join(HERE, "vectors.txt")):
        token, pos, want_next, want_score = map(int, line.split())
        got = llm.step(token, pos)
        n += 1
        if got != (want_next, want_score):
            bad += 1
            print(f"pos {pos}: got {got}, want {(want_next, want_score)}")
    print(f"{n - bad}/{n} tokens bit-exact")

    text, ids, _ = llm.generate("", 512)
    print(text)
    for ctx in (1, 64, 256, 511):
        t = time.perf_counter()
        for _ in range(50):
            llm.step(ids[0], ctx)
        dt = (time.perf_counter() - t) / 50
        print(f"position {ctx:3d}: {dt * 1e6:8.1f} us per token, {1 / dt:9.0f} tokens/s (including Python calls)")
    idle = read_rails()
    t = time.perf_counter()
    while time.perf_counter() - t < 2:
        llm.step(ids[0], 256)
    busy = read_rails()
    for k in busy:
        print(f"rail {k}: idle {idle.get(k, float('nan')):.3f} W, running {busy[k]:.3f} W")
    sys.exit(bad != 0)


if __name__ == "__main__":
    main()
