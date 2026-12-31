# Board run on the KV260

Kria Ubuntu 24.04, overlay loaded with `xmutil`, PL clock 200 MHz, core with on-chip sampling.

## Test output

`python3 test_board.py`, story text and power line left out (power is measured separately below):

```
320/320 tokens bit-exact
generated 301 tokens in 24.1 ms: 12467 tokens/s end to end
position   0:    65.7 us per token,   15226 tokens/s
position  63:    68.9 us per token,   14519 tokens/s
position 255:    78.7 us per token,   12713 tokens/s
position 511:    90.9 us per token,   11002 tokens/s
```

The 320 vectors are 224 greedy positions and 96 sampled ones (temperature 0.8 and 1.2).

## Whole stories against the Python integer model

Generated on the board, then recomputed with `sw/fwllm/intmodel.py`. The five prompt tokens are given, not generated.

| Decoding | Seed | Tokens in the story | Generated tokens that differ |
|---|---|---|---|
| greedy | | 302 | 0 |
| temperature 0.8 | 1 | 195 | 0 |
| temperature 0.8 | 2 | 442 | 0 |
| temperature 0.8 | 3 | 267 | 0 |
| temperature 1.2 | 4 | 343 | 0 |

## Greedy against sampled

A second run, median of five groups of 400 calls, Python included. Runs differ by up to about 5%.

| Position | Greedy, tokens/s | Sampled, tokens/s |
|---|---|---|
| 0 | 14,487 | 13,937 |
| 255 | 12,179 | 11,806 |
| 511 | 10,501 | 10,231 |

Whole greedy story: median of 30 runs, 12,604 tokens/s.

## Power

INA260 sensor on the SOM, four rounds of 3 s per state:

| State | Round 1 | Round 2 | Round 3 | Round 4 | Mean |
|---|---|---|---|---|---|
| Idle | 3.311 | 3.318 | 3.317 | 3.314 | 3.32 W |
| One ARM core busy, FPGA core idle | 3.488 | 3.491 | 3.486 | 3.494 | 3.49 W |
| Model running, one ARM core polling | 3.567 | 3.567 | 3.569 | 3.574 | 3.57 W |

The idle state sleeps between readings. The single reading that `test_board.py` prints is less reliable: just after boot
it showed no difference between idle and running.

## Greedy story

Once upon a time, there was a little girl named Lily. She loved to play in the park with her friends. One day, Lily and her friends were playing in the park. They played with their toys and had lots of fun.
Lily's friend, Tom, came to play. Tom saw Lily and said, "Lily, I want to play with you." Lily was very happy. She asked, "Can I play with your toys?" Tom said, "Yes, I can help you."
Lily smiled and said, "Yes, I can help you." Tom was happy. He said, "Yes, Lily. Let's play with you." Lily and Tom played with the toys and had fun. They played together and had fun.
After a while, Lily and Tom went to the park. They saw a big box of toys and put it in a small hole. They were happy. They played with the toys and had fun. Lily and Tom were happy. They played together and had fun.
