# Hypothesis test: Wk of layer 1

Wk of layer 1 (32 outputs, 64 inputs, 2,048 4-bit weights; 191 zeros, 1417 shared products).
Every design takes one signed 8-bit vector per cycle and has the same 5-stage pipeline.
Out-of-context synthesis and implementation on the KV260 part `xck26-sfvc784-2LV-c`, DSPs off, 2.5 ns clock target.
Power is Vivado's vectorless estimate with default switching activity.

| Design | LUTs | FFs | CARRY8 | DSPs | Fmax (MHz) | Latency (cycles) | Dynamic power (W) | Vectors/s per 1,000 LUTs |
|---|---|---|---|---|---|---|---|---|
| A. General | 79,049 | 44,097 | 9,568 | 0 | 341 | 5 | 4.465 | 4.31 M |
| B. Constants | 20,474 | 14,545 | 2,010 | 0 | 410 | 5 | 1.565 | 20.00 M |
| C. Fixed blocks | 16,612 | 10,606 | 1,593 | 0 | 406 | 5 | 1.316 | 24.45 M |

## Exactness

12,004 input vectors: 4 corner vectors, 10,000 random vectors and 2,000 real layer-1 activations from validation text.

| Design | RTL mismatches | Post-route netlist mismatches |
|---|---|---|
| A. General | 0 | not run: netlist exceeds the simulator licence limit |
| B. Constants | 0 | not run: netlist exceeds the simulator licence limit |
| C. Fixed blocks | 0 | 0 (2,004 vectors) |

## Result

- Outputs identical: **yes**
- LUT saving, A / C: **4.76x** (pass needs at least 2x)
- B / C: 1.23x, so the weight analysis adds beyond Vivado's own constant optimisation
- Clock, C against A: 406 MHz against 341 MHz
- Throughput per area, C / A: **5.67x**

**Hypothesis PASSES.**
