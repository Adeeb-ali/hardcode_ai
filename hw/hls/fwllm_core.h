#pragma once
#include <ap_int.h>
#include <stdint.h>

constexpr int DIM = 64;
constexpr int HD = 8;
constexpr int NH = 8;
constexpr int NKV = 4;
constexpr int KVD = NKV * HD;
constexpr int HID = 172;
constexpr int VOCAB = 512;
constexpr int NL = 5;
constexpr int SEQ = 512;

constexpr int F_A = 12;
constexpr int F_S = 24;
constexpr int F_W = 16;
constexpr int F_G = 12;
constexpr int F_K = 8;
constexpr int F_ROPE = 14;
constexpr int F_U = 10;
constexpr int LOG2E_SCALE = 30;
constexpr int SILU_STEP = 5;
constexpr int SILU_N = 4096;
constexpr int F_T = 8;
constexpr int GUMBEL_BITS = 10;

typedef ap_int<8> act_t;

void fwllm_core(int token, int pos, int *next, long long *score, int temp, int cutoff, unsigned seed);

#ifdef FWLLM_TRACE
extern int32_t trace_h[NL][DIM];
#endif
