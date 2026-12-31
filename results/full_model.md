# Full model on the KV260

Bitstream `board/overlay/fwllm.bit.bin`: Zynq UltraScale+ processor plus the HLS engine on AXI-Lite, 200 MHz PL clock.

## Timing and resources (whole design, after routing)

| Resource | Used | Available | Share |
|---|---|---|---|
| CLB LUTs | 52,260 | 117,120 | 44.6% |
| CLB registers | 41,791 | 234,240 | 17.8% |
| Block RAM tiles | 93 | 144 | 64.6% |
| URAM | 16 | 64 | 25.0% |
| DSPs | 218 | 1,248 | 17.5% |

Setup slack +0.056 ns and hold slack +0.010 ns at 200 MHz. Vivado's vectorless power estimate: 3.61 W on chip,
of which 3.31 W is dynamic (including the processor system).

## Latency per token (RTL co-simulation)

11,041 cycles at position 0, plus 10 cycles for every earlier position in the context (two passes over the cache in
each of the five layers). Measured for positions 0 to 63 before sampling was added;
later positions follow from the same loop. The current core gives the same count at positions 0 to 2, and sampling adds
521 cycles (2.6 µs) to a token.

| Position | Cycles | Time at 200 MHz | Tokens/s |
|---|---|---|---|
| 0 | 11,041 | 55.2 µs | 18,100 |
| 63 | 11,671 | 58.4 µs | 17,100 |
| 256 | 13,601 | 68.0 µs | 14,700 |
| 511 | 16,151 | 80.8 µs | 12,400 |

## Exactness

| Check | Coverage | Mismatches |
|---|---|---|
| C++ against the Python integer model | 320 positions, 224 greedy and 96 sampled: next token, score and all 64 residual values after each layer | 0 |
| RTL co-simulation, current core | 6 positions, 3 greedy and 3 sampled: next token and score | 0 |
| RTL co-simulation, before sampling was added | 64 consecutive positions: next token and score | 0 |
