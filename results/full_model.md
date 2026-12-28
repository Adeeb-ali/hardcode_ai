# Full model on the KV260

Bitstream `board/overlay/fwllm.bit`: Zynq UltraScale+ processor plus the HLS engine on AXI-Lite, 200 MHz PL clock.

## Timing and resources (whole design, after routing)

| Resource | Used | Available | Share |
|---|---|---|---|
| CLB LUTs | 51,937 | 117,120 | 44.3% |
| CLB registers | 41,897 | 234,240 | 17.9% |
| Block RAM tiles | 92.5 | 144 | 64.2% |
| URAM | 16 | 64 | 25.0% |
| DSPs | 218 | 1,248 | 17.5% |

Setup slack +0.133 ns and hold slack +0.010 ns at 200 MHz. Vivado's vectorless power estimate: 3.61 W on chip,
of which 3.30 W is dynamic (including the processor system).

## Latency per token (RTL co-simulation)

11,041 cycles at position 0, plus 10 cycles for every earlier position in the context (two passes over the cache in
each of the five layers). Measured for positions 0 to 63; later positions follow from the same loop.

| Position | Cycles | Time at 200 MHz | Tokens/s |
|---|---|---|---|
| 0 | 11,041 | 55.2 µs | 18,100 |
| 63 | 11,671 | 58.4 µs | 17,100 |
| 256 | 13,601 | 68.0 µs | 14,700 |
| 511 | 16,151 | 80.8 µs | 12,400 |

## Exactness

| Check | Coverage | Mismatches |
|---|---|---|
| C++ against the Python integer model | 224 positions in two sequences: next token, score and all 64 residual values after each layer | 0 |
| RTL co-simulation against the Python integer model | 64 consecutive positions: next token and score | 0 |
