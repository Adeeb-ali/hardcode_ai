"""On the board: check every output against the golden vectors, then measure speed and power.   sudo python3 test_board.py"""
import glob
import os
import sys
import time

from fwllm import HERE, FixedWeightLLM


def power_sensor():
    for d in glob.glob("/sys/class/hwmon/hwmon*"):
        if open(os.path.join(d, "name")).read().startswith("ina260"):
            return os.path.join(d, "power1_input")
    return None


def mean_power(sensor, seconds, work=None):
    samples = []
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        if work:
            work()
        else:
            time.sleep(0.002)
        samples.append(int(open(sensor).read()) / 1e6)
    return sum(samples) / len(samples)


def main():
    llm = FixedWeightLLM()
    bad = n = 0
    for line in open(os.path.join(HERE, "vectors.txt")):
        token, pos, temp, cutoff, seed, want_next, want_score = map(int, line.split())
        got = llm.step(token, pos, temp, cutoff, seed)
        n += 1
        if got != (want_next, want_score):
            bad += 1
            print(f"pos {pos}: got {got}, want {(want_next, want_score)}")
    print(f"{n - bad}/{n} tokens bit-exact")

    t = time.perf_counter()
    text, ids, times = llm.generate("", 512)
    total = time.perf_counter() - t
    print(text)
    print(f"generated {len(times)} tokens in {total * 1e3:.1f} ms: {len(times) / total:.0f} tokens/s end to end")
    for seed in (1, 2):
        print(f"sampled, temperature 0.8, seed {seed}:")
        print(llm.generate("Once upon a time", 200, temperature=0.8, seed=seed)[0])

    for ctx in (0, 63, 255, 511):
        t = time.perf_counter()
        for _ in range(200):
            llm.step(ids[0], ctx)
        dt = (time.perf_counter() - t) / 200
        print(f"position {ctx:3d}: {dt * 1e6:7.1f} us per token, {1 / dt:7.0f} tokens/s")

    sensor = power_sensor()
    if sensor:
        idle = mean_power(sensor, 3)
        busy = mean_power(sensor, 3, lambda: llm.step(ids[0], 255))
        print(f"board power (INA260): idle {idle:.3f} W, running {busy:.3f} W, core adds {busy - idle:.3f} W")
    sys.exit(bad != 0)


if __name__ == "__main__":
    main()
