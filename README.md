# Fixed-weight LLM on the KV260

A complete language model running inside an FPGA, with its weights built into the chip. The model is
[stories260K](https://huggingface.co/karpathy/tinyllamas/tree/main/stories260K), a 260,032-parameter Llama that writes
short children's stories. It runs on an AMD Kria KV260 and never reads a weight from external memory.

The project has two parts:

1. **An experiment.** One weight matrix is built three ways, to measure what hardware gains when the weights are fixed.
2. **A working system.** The whole model runs on the board, bit for bit equal to its Python specification, with a
   notebook for writing stories.

> **Hypothesis.** Because the weight values and their positions are known at design time, hardware built around them is
> smaller, and at equal area faster, than general hardware doing the same computation.

## Results

**The experiment**, on one 32 × 64 matrix (Wk of layer 1), after place and route:

| | General multipliers | Fixed-weight blocks | Gain |
|---|---|---|---|
| LUTs | 79,049 | 16,612 | **4.76× fewer** |
| Maximum clock | 341 MHz | 406 MHz | 1.19× higher |
| Throughput per LUT | 4.3 M vectors/s per 1,000 | 24.4 M | **5.67× higher** |
| Outputs | exact | exact | identical |

**The full model**, measured on the KV260 at 200 MHz:

| Measure | Result |
|---|---|
| Correctness | 320/320 test tokens and five whole stories identical to the Python integer model |
| Speed, called from Python | 15,200 tokens/s at the start of a story, 11,000 at the full 512-token context |
| Whole 301-token story | about 24 ms, 12,500 tokens/s |
| Power | 3.57 W for the whole module, 0.25 W above idle |
| Resources | 45% of LUTs, 65% of block RAM, 25% of URAM, 17% of DSPs |
| Model quality | validation loss 1.421 with 4-bit weights, against 1.317 for the float original |

### What the results do and do not show

- **The hypothesis is tested on one matrix, not on the whole model.** In the full model only that matrix, 0.8% of the
  weights, is hardwired. The others sit in on-chip ROM and share a set of multipliers, because hardwiring all of them
  would not fit. The tokens/s figures therefore show that the system works; they are not evidence for the hypothesis.
- **The high token rate comes mostly from the small model.** One core of a desktop CPU reaches a similar speed: see
  [Comparison with a desktop CPU](#comparison-with-a-desktop-cpu).
- **It is a story generator, not a chatbot.** With 260 thousand parameters and a 512-token vocabulary it knows only simple
  children's stories. It cannot answer questions, and unfamiliar names tend to turn into familiar ones.

## Contents

- [Results](#results)
- [Quick start](#quick-start)
- [The model](#the-model)
- [Repository layout](#repository-layout)
- [Reproducing the results](#reproducing-the-results)
- [Step 1: reference](#step-1-reference)
- [Step 2: 4-bit quantisation](#step-2-4-bit-quantisation)
- [Step 3: weight analysis](#step-3-weight-analysis)
- [Step 4: Verilog generator](#step-4-verilog-generator)
- [Step 5: hypothesis test](#step-5-hypothesis-test)
- [Steps 6 and 7: the full model in hardware](#steps-6-and-7-the-full-model-in-hardware)
- [Step 8: running on the board](#step-8-running-on-the-board)
- [Comparison with a desktop CPU](#comparison-with-a-desktop-cpu)
- [Integer number formats](#integer-number-formats)
- [Design decisions](#design-decisions)
- [Next steps](#next-steps)
- [Licence](#licence)

## Quick start

A built bitstream is included, so a KV260 running Kria Ubuntu is all that is needed. Copy `board/` to it, then:

```bash
sudo ./install.sh            # load the design; repeat after each reboot
sudo python3 test_board.py   # check every test vector, then measure speed and power
```

```python
from fwllm import FixedWeightLLM

llm = FixedWeightLLM()
print(llm.generate("Once upon a time", steps=200)[0])                             # greedy: always the same story
print(llm.generate("Once upon a time", steps=200, temperature=0.8, seed=1)[0])    # sampled on the FPGA
```

## The model

stories260K is a 260,032-parameter Llama trained on TinyStories: width 64, 5 layers, 8 query heads sharing 4
key/value heads, feed-forward width 172, a 512-token vocabulary and a 512-token context. The embedding table is
reused as the output layer.

| Part | Shape | Weights |
|---|---|---|
| Wq, Wo (each layer) | 64 × 64 each | 8,192 |
| Wk, Wv (each layer) | 32 × 64 each | 4,096 |
| W1, W3, W2 (each layer) | 172 × 64, 172 × 64, 64 × 172 | 33,024 |
| Five layers | | 226,560 |
| Embedding, reused as output | 512 × 64 | 32,768 |
| Norm scales | 11 × 64 | 704 |
| **Total** | | **260,032** |

## Repository layout

```
├── Makefile                 every step as one target
├── requirements.txt
├── sw/                      Python: model, quantisation, analysis, generators, tests
│   ├── fwllm/
│   │   ├── checkpoint.py    load stories260K
│   │   ├── torch_model.py   batched PyTorch Llama with fake quantisation (loss, QAT)
│   │   ├── quant.py         4-bit per-row weight quantisation
│   │   ├── intmodel.py      bit-exact integer model: the specification the hardware must match
│   │   ├── fixed_matrix.py  weight analysis: zeros, shared products, adders, output widths
│   │   ├── rtlgen.py        Verilog designs A, B and C for one matrix
│   │   ├── hlsgen.py        C++ headers for the HLS engine: ROMs, tables, hardwired Wk
│   │   ├── sim.py           Vivado simulator runner and exact output checker
│   │   └── data.py          TinyStories tokenisation
│   ├── fetch.py             download model and data (checksummed)
│   ├── check_reference.py   step 1
│   ├── eval_quant.py        step 2
│   ├── qat.py               step 2, quantisation-aware training
│   ├── analyze.py           step 3
│   ├── test_small.py        step 4
│   ├── hypothesis.py        step 5
│   ├── export_hls.py        steps 6 and 7: headers and golden vectors
│   └── bench_cpu.c          speed of the float model on a desktop CPU
├── hw/
│   ├── tb/tb_matrix.v       shared testbench for designs A, B and C
│   ├── hls/                 full-model engine in C++ and its testbench
│   └── vivado/              out-of-context flow and KV260 bitstream flow
├── board/                   driver, tokenizer, board test, storyLLM notebook, overlay and installer
├── model/                   trained 4-bit weights (downloads go to model/weights and model/data)
└── results/                 measured tables and reports
```

## Reproducing the results

Needs Python 3.10+, Vivado and Vitis HLS 2026.1 (with `vivado`, `vitis-run` and `bootgen` on
`PATH`). The default bitstream build runs four jobs in parallel and can exhaust 16 GB of memory; `JOBS=1` avoids that and
takes about 40 minutes.

```bash
make venv fetch        # Python environment, stories260K and TinyStories slices
make reference         # step 1
make quant             # step 2: loss table (make qat retrains the 4-bit model)
make analysis          # step 3
make small             # step 4: designs A, B, C on a handwritten 3 x 4 matrix
make hypothesis        # step 5: about one hour
make csim              # steps 6 and 7: C simulation against the integer model
make hls               # HLS synthesis and IP export
make cosim             # RTL co-simulation
JOBS=1 make bitstream  # board/overlay/fwllm.bit.bin and fwllm.hwh
make board             # copy tokenizer and golden vectors next to the driver
```

`model/stories260K_qat.npz` holds the trained weights, so every step after step 2 runs without retraining.

## Step 1: reference

`make reference` decodes greedily from the start token with the float model and compares the text with the sample
published with stories260K. It matches character for character; llama2.c's `run.c` gives the same text.

## Step 2: 4-bit quantisation

Weights are rounded to integers from −8 to +7 with one scale per row; each row's scale is the clip ratio of its
largest weight, out of nine candidates, with the least squared error. Every matrix input is rounded to an 8-bit
integer with one scale per vector.

Rounding alone costs 0.16 to 0.17 nats, so the model was retrained with the rounding in the loop: 2,000 steps on
12 million TinyStories tokens with straight-through gradients, about 30 minutes on a CPU (`make qat`).

| Model | TinyStories-valid | TinyStoriesV2-GPT4-valid |
|---|---|---|
| float | 1.3171 | 1.3635 |
| 4-bit weights, rounded | 1.4845 | 1.5247 |
| 4-bit weights, 8-bit activations, rounded | 1.4860 | 1.5263 |
| 5-bit weights, 8-bit activations, rounded | 1.3545 | 1.4016 |
| **4-bit weights, 8-bit activations, retrained** | **1.4207** | **1.4251** |
| **bit-exact integer model (what the hardware computes)** | **1.4210** | **1.4254** |

131,072 tokens from each validation file. The published loss of 1.2968 was measured on llama2.c's own validation
shard; the float model scores slightly higher on both public files. Retraining recovers 39 to 62% of the loss that rounding costs,
and the integer model loses only 0.0003 nats more. Greedy text from the integer model:

> Once upon a time, there was a little girl named Lily. She loved to play in the park with her friends. One day,
> Lily and her friends were playing in the park. They played with their toys and had lots of fun.
> Lily's friend, Tom, came to play. Tom saw Lily and said, "Lily, I want to play with you." Lily was very happy.

## Step 3: weight analysis

`make analysis` writes [results/weight_analysis.md](results/weight_analysis.md), one row for each of the 36 matrices.

| Matrix | Weights | Zeros | Shared products | Adders | Adders per weight | Largest output | Output bits |
|---|---|---|---|---|---|---|---|
| Wk, layer 1 | 2,048 | 191 (9.3%) | 1,417 | 1,993 | 0.97 | 33,039 | 17 |
| Wq, layer 1 | 4,096 | 499 (12.2%) | 3,134 | 3,714 | 0.91 | 28,976 | 16 |
| All 36 matrices | 259,328 | 33,684 (13.0%) | 205,607 | 229,920 | 0.89 | | |

With 4-bit weights, a column of 32 to 512 rows meets at most eight distinct magnitudes, so most products are
shared: a fixed block computes about 0.2 products per weight and needs fewer than one adder per weight.

## Step 4: Verilog generator

`sw/fwllm/rtlgen.py` reads one integer matrix and writes three designs with the same ports and the same pipeline
(input register, product register, then an adder tree that registers every four terms):

| Design | Weights are in | Multiplication |
|---|---|---|
| A. General | a shift-register chain that can be rewritten | general signed 4 × 8-bit multipliers |
| B. Constants | Verilog constants | plain `*`, optimised by Vivado |
| C. Fixed blocks | wiring from the weight analysis | shifts, adds, shared products |

Design C follows four rules:

- A weight of 0 gets no hardware.
- A column computes each odd magnitude once (3x = 2x + x, 5x = 4x + x, 7x = 8x − x); even magnitudes are shifts of these, and every row that meets the same magnitude in that column reuses it.
- A negative weight reuses the positive product, and the row subtracts it.
- Every register is as wide as the largest value it can hold, found by interval arithmetic.

One testbench, [hw/tb/tb_matrix.v](hw/tb/tb_matrix.v), drives all three designs. `make small` checks them on a
handwritten 3 × 4 matrix with inputs I1 to I4.

## Step 5: hypothesis test

Three designs compute Wk of layer 1 (32 outputs, 64 inputs, 2,048 weights). Each accepts one new input vector per
cycle through the same 5-stage pipeline, with DSPs off, and is synthesised and implemented out of context on the
KV260 part with the same 2.5 ns clock target (`make hypothesis`, full report in
[results/hypothesis.md](results/hypothesis.md)).

| Design | LUTs | Flip-flops | Fmax | Latency | Dynamic power | Vectors/s per 1,000 LUTs |
|---|---|---|---|---|---|---|
| A. General | 79,049 | 44,097 | 341 MHz | 5 cycles | 4.47 W | 4.3 M |
| B. Constants | 20,474 | 14,545 | 410 MHz | 5 cycles | 1.57 W | 20.0 M |
| C. Fixed blocks | **16,612** | **10,606** | **406 MHz** | 5 cycles | **1.32 W** | **24.4 M** |

Power is Vivado's vectorless estimate with default switching activity.

**The hypothesis passes.**

- **Identical outputs.** All three designs match `W x` exactly on 12,004 vectors: 4 corner vectors, 10,000 random
  vectors and 2,000 real layer-1 activations. The routed netlist of C also matches on 2,004 of them; the routed
  netlists of A and B have more cells than the simulator's BASIC licence allows (50,000), so they are checked at RTL only.
- **Area.** C uses 4.76 times fewer LUTs than A; the plan predicted 4.5.
- **Clock.** C closes at 406 MHz, faster than A at 341 MHz, which at 67% of the device was congested.
- **Throughput per area,** the deciding number: C is 5.67 times A.
- **Scope.** The three designs are fully parallel, one multiplication per weight per cycle. The comparison says nothing
  about designs that store weights in memory and reuse a few multipliers.
- **B against C.** Vivado alone removes most of the cost of general multipliers once the weights are constants,
  but the weight analysis still saves another 19% of LUTs and 27% of flip-flops.

## Steps 6 and 7: the full model in hardware

The whole model runs in one HLS block, [hw/hls/fwllm_core.cpp](hw/hls/fwllm_core.cpp), that mirrors the integer
model operation for operation. The processor writes a token, its position and the sampling settings over
AXI-Lite and reads back the next token and its score; nothing else crosses the boundary.

```mermaid
flowchart TB
    T["token, position, sampling settings (AXI-Lite)"] --> E["embedding: ROM page"]
    E --> N1
    subgraph L["one layer, run five times with a different ROM page"]
        N1["RMSNorm + 8-bit rounding"] --> Q["Wq, Wv: ROM engine"]
        N1 --> K["Wk: hardwired in layer 1, ROM in layers 2 to 5"]
        Q --> R["RoPE (ROM table)"]
        K --> R
        R --> C["KV cache: URAM, 16-bit"]
        C --> A["attention: 8 heads in parallel on DSPs, exp table"]
        A --> O["Wo: ROM engine, + residual"]
        O --> N2["RMSNorm + 8-bit rounding"]
        N2 --> F["W1, W3: ROM engine"]
        F --> S["SiLU table × W3, 8-bit rounding"]
        S --> W2["W2: 172-wide ROM engine, + residual"]
    end
    W2 --> NF["final RMSNorm"]
    NF --> LO["output layer: embedding ROM, argmax or sampling"]
    LO --> NX["next token, score (AXI-Lite)"]
```

- **ROM engines.** Wq, Wk, Wv, Wo, W1, W3 and the embedding share one 64-input engine: each cycle it reads one
  256-bit ROM row and computes one output with 64 LUT multipliers. Each layer is one page of the same ROM, so the
  five layers reuse the same hardware. W2, with 172 inputs, has its own engine.
- **Hardwired Wk.** Wk of layer 1 is generated from the same weight analysis as design C, as shift-add C++
  ([sw/fwllm/hlsgen.py](sw/fwllm/hlsgen.py)); layers 2 to 5 read their Wk from ROM.
- **Attention** multiplies two changing values, so it uses DSPs: 64 multiply-accumulates per cycle for the scores
  and 64 for the weighted values, all eight heads at once.
- **Sampling.** At temperature 0 the core returns the most likely token. Above 0 it adds scaled Gumbel noise to every logit
  within a cutoff of the best and returns the largest, which draws from the softmax distribution without computing it.
  The noise comes from a 1,024-entry table indexed by a 32-bit xorshift generator, seeded for each token by the
  processor, so every sampled story can be reproduced. It costs 521 cycles per token and about 320 LUTs.
- **Nothing is read from DDR.** Weights are in BRAM, the KV cache (5 layers × 512 positions × 64 values) is in URAM.

### Resources and latency

From [results/full_model.md](results/full_model.md): the whole design after routing, with timing met at 200 MHz
(setup slack +0.056 ns).

| LUTs | Registers | BRAM tiles | URAM | DSPs | Estimated power |
|---|---|---|---|---|---|
| 52,260 (45%) | 41,791 (18%) | 93 (65%) | 16 (25%) | 218 (17%) | 3.61 W on chip |

| Position in context | Cycles per token | Time | Tokens/s |
|---|---|---|---|
| 0 | 11,041 | 55.2 µs | 18,100 |
| 256 | 13,601 | 68.0 µs | 14,700 |
| 511 | 16,151 | 80.8 µs | 12,400 |

These are greedy tokens, without the processor's share. Each earlier position adds 10 cycles: two passes over the cache in each of the five layers. The plan's peak of
2.07 µs assumed 1,024 weights and 1,024 attention multiplies per cycle; this engine uses 64 to 172 weight
multipliers and 64 attention multiply-accumulates per cycle, and runs norms, rounding and softmax one value at a time.

### Verification

Every stage is checked against the same integer model, with no tolerance:

| Check | Coverage | Mismatches |
|---|---|---|
| C++ against Python (`make csim`) | 320 positions, 224 greedy and 96 sampled: next token, score and all 64 residual values after each of the 5 layers | 0 |
| RTL co-simulation, current core | 6 positions, 3 greedy and 3 sampled: next token and score | 0 |
| RTL co-simulation, before sampling was added | 64 consecutive positions: next token and score | 0 |
| KV260 against Python (`test_board.py`) | the same 320 positions: next token and score | 0 |
| KV260 against Python, whole stories | one greedy and four sampled stories: every generated token | 0 |

## Step 8: running on the board

The board runs the standard Kria Ubuntu image; PYNQ is not needed. Copy `board/` to the KV260, then:

```bash
sudo ./install.sh          # compiles overlay/fwllm.dts, installs it with the bitstream, loads it with xmutil
sudo python3 test_board.py
```

`install.sh` exposes the core as the UIO device `fwllm` and gives the `fwllm` group access to it, adding the calling
user, so after the next login the driver runs without root. `test_board.py` checks every golden vector bit for bit,
writes a story, times single tokens at several positions and reads board power from the SOM's INA260 sensor.

`generate` takes a `temperature` (0 is greedy), a `cutoff` in logits below the best token (default 3.0) and a `seed`.

### storyLLM notebook

[board/storyLLM.ipynb](board/storyLLM.ipynb) is a chat-style page for JupyterLab: type the start of a story, press
**Write story**, and the FPGA completes it, with the time it took. The **Creativity** slider sets the temperature: 0 always
gives the same story, 0.8 gives a new one each time. It needs `ipywidgets` in the Jupyter environment
and the files `fwllm.py`, `tokenizer.py` and `tok512.bin` beside it:

```bash
mkdir -p ~/jupyter/notebooks/storyLLM
cp storyLLM.ipynb fwllm.py tokenizer.py tok512.bin ~/jupyter/notebooks/storyLLM/
```

### Measured on the KV260

From [results/board.md](results/board.md), greedy decoding with the PL clock at 200 MHz.

| Position in context | Time per token, called from Python | Tokens/s | Hardware alone |
|---|---|---|---|
| 0 | 65.7 µs | 15,230 | 55.2 µs |
| 63 | 68.9 µs | 14,520 | 58.4 µs |
| 255 | 78.7 µs | 12,710 | 68.0 µs |
| 511 | 90.9 µs | 11,000 | 80.8 µs |

About 10 µs of each call is Python writing and reading registers. Sampling lowers the speed by another 3 to 4%.

| Board power (INA260, whole module) | Watts |
|---|---|
| Idle, design loaded | 3.32 |
| One ARM core busy, FPGA core idle | 3.49 |
| Model running | 3.57 |

Running the model adds 0.25 W. About 0.17 W of that is the ARM core waiting for results, and 0.08 W is the FPGA core. At
12,600 tokens/s this is 20 µJ per token above idle, or 0.28 mJ for the whole module.

## Comparison with a desktop CPU

The float model on one core of an Intel Core i7-8700, using llama2.c compiled with `-Ofast -march=native`
([results/cpu.md](results/cpu.md)):

| Test | KV260, tokens/s | CPU, tokens/s | Faster |
|---|---|---|---|
| Position 0 | 15,200 | 34,000 | CPU, 2.2× |
| Whole story, about 300 tokens | 12,500 | 13,900 to 15,800 | CPU, 1.1 to 1.3× |
| Position 511 | 11,000 | 6,800 | KV260, 1.6× |

The FPGA slows down less as the story grows, because all eight attention heads are computed in parallel. The comparison is
not exact: the CPU runs float weights in C, while the FPGA runs 4-bit weights and is called from Python. CPU power was
not measured.

## Integer number formats

[sw/fwllm/intmodel.py](sw/fwllm/intmodel.py) is the specification. It uses only integer operations: adds,
multiplies, shifts, divisions of positive numbers, an integer square root and lookup tables, so C++ and Python
agree exactly.

| Value | Format |
|---|---|
| weights | int4, one scale per row (16 fractional bits) |
| matrix inputs | int8, one scale per vector (24 fractional bits), x = round(127 a / max\|a\|) |
| residual, q, k, v, attention and FFN values | int32, 12 fractional bits |
| keys in the cache | int16, 8 fractional bits |
| values in the cache | int16, 12 fractional bits |
| RMSNorm | integer square root of the mean square; the per-vector scale absorbs it |
| softmax | base-2 exponent from a 1,024-entry table, one reciprocal per head |
| SiLU | 4,096-entry table over −16 to 16 |
| RoPE | cos and sin table for 512 positions, 14 fractional bits |

## Design decisions

- **The hypothesis test uses hand-generated Verilog; the full model uses HLS.** The test needs exact control over
  the three designs, so they are written by a generator. The full model needs norms, softmax and a cache, and HLS
  keeps the C++ line for line with the Python integer model.
- **16-bit KV cache instead of 8-bit.** It needs 320 KB, which uses 16 of the 64 URAMs and removes one rounding step from attention.
- **One dynamic scale per vector** for every matrix input. RMSNorm divides by the root mean square, and the
  per-vector scale divides by the largest value, so the square root affects only the scale, not the integers.
- **Logits are compared as integers.** The hardware returns the chosen token and its score in the same fixed-point format as the Python model.

## Next steps

- Put more hardwired matrices into the full model and compare it with the ROM version on the board, which would test the
  hypothesis at system level.
- Use the free LUTs for wider ROM engines, since the weight multipliers limit the speed at short context.
- Train a model of about one million parameters, close to the limit for weights held in this chip's block RAM.

## Licence

stories260K and its tokenizer are released by Andrej Karpathy under the MIT licence.
