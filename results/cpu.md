# The same model on a desktop CPU

Intel Core i7-8700, one thread, gcc 11.4, float weights, `sw/bench_cpu.c` around the `forward()` of
[llama2.c](https://github.com/karpathy/llama2.c). More threads were slower on whole stories.

| Test | `-O3`, tokens/s | `-Ofast -march=native`, tokens/s |
|---|---|---|
| 300-token story | 4,235 | 13,891 |
| Position 0 | 6,247 | 34,016 |
| Position 63 | 5,225 | 22,228 |
| Position 255 | 3,578 | 10,864 |
| Position 511 | 2,370 | 6,758 |

Repeated runs of the optimised build gave 13,900 to 15,800 tokens/s on the story. CPU power was not measured.
