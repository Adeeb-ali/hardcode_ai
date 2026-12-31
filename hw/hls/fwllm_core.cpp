#include "fwllm_core.h"

#include "weights.h"
#include "wk0_fixed.h"

#ifdef FWLLM_TRACE
int32_t trace_h[NL][DIM];
#endif

typedef ap_int<64> i64;
typedef ap_uint<64> u64;

static i64 rshift(i64 v, int s) { return (v + (i64(1) << (s - 1))) >> s; }

static i64 clip16(i64 v) { return v > 32767 ? i64(32767) : (v < -32767 ? i64(-32767) : v); }

static int bitlen(u64 v) {
    int n = 0;
    for (int i = 0; i < 64; i++) {
#pragma HLS UNROLL
        if (v[i]) n = i + 1;
    }
    return n;
}

static u64 isqrt(u64 v) {
    u64 r = 0, rem = v;
    for (int i = 31; i >= 0; i--) {
        u64 b = u64(1) << (2 * i);
        if (rem >= r + b) {
            rem -= r + b;
            r = (r >> 1) + b;
        } else {
            r >>= 1;
        }
    }
    return r;
}

static ap_int<4> nibble(uint64_t word, int c) {
    ap_uint<4> u = (word >> (4 * (c % 16))) & 0xF;
    return ap_int<4>(u);
}

typedef ap_uint<31> sx_t;

template <int N, typename T>
static void quantize_vector(const T a[N], ap_uint<48> m, act_t x[N]) {
    ap_uint<48> ms = m > 0 ? m : ap_uint<48>(1);
    int sh = bitlen(ms) - 16;
    if (sh < 0) sh = 0;
    ap_uint<17> mn = ms >> sh;
    ap_uint<31> rcp = (ap_uint<31>(127) << 24) / mn;
    for (int c = 0; c < N; c++) {
#pragma HLS PIPELINE II=1
        ap_int<18> as = ap_int<48>(a[c]) >> sh;
        ap_int<50> v = (ap_int<50>(as) * rcp + (ap_int<50>(1) << 23)) >> 24;
        x[c] = v > 127 ? 127 : (v < -127 ? -127 : int(v));
    }
}

static void rmsnorm_quant(const int32_t h[DIM], const int32_t *g, act_t x[DIM], sx_t &sx) {
    ap_int<48> a[DIM];
    ap_uint<48> m = 0;
    ap_uint<48> ss = 0;
    for (int c = 0; c < DIM; c++) {
#pragma HLS PIPELINE II=1
        ap_int<48> v = ap_int<48>(h[c]) * ap_int<17>(g[c]);
        a[c] = v;
        ap_uint<48> av = v < 0 ? ap_uint<48>(-v) : ap_uint<48>(v);
        if (av > m) m = av;
        ss += ap_uint<48>(ap_int<64>(h[c]) * h[c]);
    }
    quantize_vector<DIM, ap_int<48> >(a, m, x);
    ap_uint<48> mean = ss >> 6;
    ap_uint<24> sq = isqrt(u64((mean + EPS) << 8));
    ap_uint<76> num = ap_uint<76>(m) << (F_S + 4);
    ap_uint<44> den = ap_uint<44>(127 << F_G) * sq;
    sx = sx_t(num / den);
}

static ap_uint<48> abs48(int32_t v) { return v < 0 ? ap_uint<48>(-ap_int<48>(v)) : ap_uint<48>(v); }

// m = max |v|, found by the loop that produced v.
template <int N>
static void plain_quant(const int32_t v[N], ap_uint<48> m, act_t x[N], sx_t &sx) {
    quantize_vector<N, int32_t>(v, m, x);
    sx = sx_t((ap_uint<60>(m) << (F_S - F_A)) / 127);
}

static int32_t dequant(ap_int<24> acc, int32_t sw, sx_t sx) {
    ap_int<42> t = ap_int<42>(acc) * sw;
    ap_int<74> p = ap_int<74>(t) * sx;
    return int32_t((p + (ap_int<74>(1) << (F_W + F_S - F_A - 1))) >> (F_W + F_S - F_A));
}

// Rows row0 .. row0 + rows - 1 of the shared ROM into y[yoff ..]; best is the first row with the largest output.
static void matvec64(int row0, int rows, const act_t x[DIM], sx_t sx, int32_t y[VOCAB], int yoff, int &best) {
    int32_t best_v = 0;
    for (int r = 0; r < rows; r++) {
#pragma HLS LOOP_TRIPCOUNT max=512
#pragma HLS PIPELINE II=1
        ap_int<24> acc = 0;
        for (int c = 0; c < DIM; c++) {
#pragma HLS UNROLL
            ap_int<12> p;
#pragma HLS BIND_OP variable=p op=mul impl=fabric
            p = nibble(W64[row0 + r][c / 16], c) * x[c];
            acc += p;
        }
        int32_t v = dequant(acc, SW64[row0 + r], sx);
        y[yoff + r] = v;
        if (r == 0 || v > best_v) {
            best_v = v;
            best = r;
        }
    }
}

static void matvec_w2(int l, const act_t x[HID], sx_t sx, int32_t y[DIM]) {
    for (int r = 0; r < DIM; r++) {
#pragma HLS PIPELINE II=1
        ap_int<24> acc = 0;
        for (int c = 0; c < HID; c++) {
#pragma HLS UNROLL
            ap_int<12> p;
#pragma HLS BIND_OP variable=p op=mul impl=fabric
            p = nibble(W_W2[l * DIM + r][c / 16], c) * x[c];
            acc += p;
        }
        y[r] = dequant(acc, SW_W2[l * DIM + r], sx);
    }
}

static void dequant_fixed(const ap_int<32> acc[KVD], sx_t sx, int32_t y[VOCAB]) {
    for (int r = 0; r < KVD; r++) {
#pragma HLS PIPELINE II=1
        y[DIM + r] = dequant(ap_int<24>(acc[r]), SW64[OFF_WK + r], sx);
    }
}

static void rope(const int32_t v[VOCAB], int off, int heads, int pos, int16_t out[]) {
    for (int i = 0; i < heads * HD / 2; i++) {
#pragma HLS PIPELINE II=1
        int f = i % (HD / 2);
        i64 re = v[off + 2 * i], im = v[off + 2 * i + 1];
        i64 c = ROPE_COS[pos][f], s = ROPE_SIN[pos][f];
        out[2 * i] = int16_t(clip16(rshift(rshift(re * c - im * s, F_ROPE), F_A - F_K)));
        out[2 * i + 1] = int16_t(clip16(rshift(rshift(re * s + im * c, F_ROPE), F_A - F_K)));
    }
}

static ap_uint<512> KC[NL * SEQ];
static ap_uint<512> VC[NL * SEQ];
static i64 SC[NH][SEQ];

static void attention(int l, int pos, const int16_t q[DIM], int32_t out[DIM], ap_uint<48> &m) {
#pragma HLS ARRAY_PARTITION variable=SC dim=1 complete
    i64 mx[NH], sum[NH], nv[NH][HD];
#pragma HLS ARRAY_PARTITION variable=mx complete
#pragma HLS ARRAY_PARTITION variable=sum complete
#pragma HLS ARRAY_PARTITION variable=nv complete dim=0
    for (int h = 0; h < NH; h++) {
#pragma HLS UNROLL
        mx[h] = i64(-1) << 62;
        sum[h] = 0;
        for (int d = 0; d < HD; d++) nv[h][d] = 0;
    }
scores:
    for (int t = 0; t <= pos; t++) {
#pragma HLS LOOP_TRIPCOUNT max=512
#pragma HLS PIPELINE II=1
        ap_uint<512> kw = KC[l * SEQ + t];
        for (int h = 0; h < NH; h++) {
#pragma HLS UNROLL
            i64 acc = 0;
            for (int d = 0; d < HD; d++) {
                int16_t k = kw.range(16 * ((h / 2) * HD + d) + 15, 16 * ((h / 2) * HD + d));
                acc += i64(q[h * HD + d]) * k;
            }
            i64 u = (acc * LOG2E_C) >> (2 * F_K + LOG2E_SCALE - F_U);
            SC[h][t] = u;
            if (u > mx[h]) mx[h] = u;
        }
    }
weights:
    for (int t = 0; t <= pos; t++) {
#pragma HLS LOOP_TRIPCOUNT max=512
#pragma HLS PIPELINE II=1
        ap_uint<512> vw = VC[l * SEQ + t];
        for (int h = 0; h < NH; h++) {
#pragma HLS UNROLL
            i64 dd = mx[h] - SC[h][t];
            i64 ip = dd >> F_U;
            int fp = int(dd & ((1 << F_U) - 1));
            i64 e = ip < 16 ? i64(EXP2_LUT[fp] >> int(ip)) : i64(0);
            sum[h] += e;
            for (int d = 0; d < HD; d++) {
                int16_t v = vw.range(16 * ((h / 2) * HD + d) + 15, 16 * ((h / 2) * HD + d));
                nv[h][d] += e * v;
            }
        }
    }
    ap_uint<24> rcp[NH];
#pragma HLS ARRAY_PARTITION variable=rcp complete
    for (int h = 0; h < NH; h++) {
#pragma HLS PIPELINE II=1
        rcp[h] = (ap_uint<40>(1) << 38) / ap_uint<26>(sum[h]);
    }
    m = 0;
    for (int i = 0; i < DIM; i++) {
#pragma HLS PIPELINE II=1
        int32_t v = int32_t(rshift(nv[i / HD][i % HD] * rcp[i / HD], 38));
        out[i] = v;
        if (abs48(v) > m) m = abs48(v);
    }
}

static int32_t silu_mul(int32_t a1, int32_t a3) {
    int idx = (a1 >> SILU_STEP) + SILU_N / 2;
    i64 s = idx >= SILU_N ? i64(a1) : (idx < 0 ? i64(0) : i64(SILU_LUT[idx]));
    return int32_t(rshift(s * a3, F_A));
}

// Gumbel-max sampling over the logits within cutoff of the top; temp 0 keeps the first maximum.
static int sample(const int32_t y[VOCAB], int best, int temp, int cutoff, unsigned seed) {
    const int32_t floor_v = y[best] - cutoff;
    ap_uint<32> s = seed;
    int pick = best;
    ap_int<48> pick_key = 0;
    bool have = false;
    for (int r = 0; r < VOCAB; r++) {
#pragma HLS PIPELINE II=1
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        int32_t v = y[r];
        ap_int<48> key = ap_int<48>(v) + ((ap_int<48>(temp) * GUMBEL_LUT[s >> (32 - GUMBEL_BITS)]) >> F_T);
        if (v >= floor_v && (!have || key > pick_key)) {
            pick = r;
            pick_key = key;
            have = true;
        }
    }
    return pick;
}

void fwllm_core(int token, int pos, int *next, long long *score, int temp, int cutoff, unsigned seed) {
#pragma HLS INTERFACE mode=s_axilite port=token
#pragma HLS INTERFACE mode=s_axilite port=pos
#pragma HLS INTERFACE mode=s_axilite port=next
#pragma HLS INTERFACE mode=s_axilite port=score
#pragma HLS INTERFACE mode=s_axilite port=temp
#pragma HLS INTERFACE mode=s_axilite port=cutoff
#pragma HLS INTERFACE mode=s_axilite port=seed
#pragma HLS INTERFACE mode=s_axilite port=return
#pragma HLS BIND_STORAGE variable=KC type=ram_t2p impl=uram
#pragma HLS BIND_STORAGE variable=VC type=ram_t2p impl=uram
#pragma HLS ARRAY_PARTITION variable=W64 dim=2 complete
#pragma HLS ARRAY_PARTITION variable=W_W2 dim=2 complete
#pragma HLS ALLOCATION function instances=matvec64 limit=1

    int32_t h[DIM], y[VOCAB], q[DIM], a1[HID];
    int best = 0;
    int16_t q16[DIM], k16[KVD];
    act_t x[DIM], xh[HID];
    ap_int<32> kacc[KVD];
#pragma HLS ARRAY_PARTITION variable=h complete
#pragma HLS ARRAY_PARTITION variable=x complete
#pragma HLS ARRAY_PARTITION variable=xh complete
#pragma HLS ARRAY_PARTITION variable=q16 complete
#pragma HLS ARRAY_PARTITION variable=kacc complete
    sx_t sx;

    for (int c = 0; c < DIM; c++) {
#pragma HLS UNROLL
        h[c] = int32_t(nibble(W64[OFF_EMB + token][c / 16], c) * ES_EMB[token]);
    }

layers:
    for (int l = 0; l < NL; l++) {
        const int page = l * PAGE;
        ap_uint<48> m;
        rmsnorm_quant(h, G_ATTN[l], x, sx);
        if (l == 0) {
            matvec64(page + OFF_WQ, DIM, x, sx, y, 0, best);
            wk0_fixed(x, kacc);
            dequant_fixed(kacc, sx, y);
            matvec64(page + OFF_WV, KVD, x, sx, y, DIM + KVD, best);
        } else {
            matvec64(page + OFF_WQ, DIM + 2 * KVD, x, sx, y, 0, best);
        }
        rope(y, 0, NH, pos, q16);
        rope(y, DIM, NKV, pos, k16);
        ap_uint<512> kw = 0, vw = 0;
        for (int i = 0; i < KVD; i++) {
#pragma HLS UNROLL
            kw.range(16 * i + 15, 16 * i) = ap_uint<16>(k16[i]);
        }
        for (int i = 0; i < KVD; i++) {
#pragma HLS PIPELINE II=1
            vw.range(16 * i + 15, 16 * i) = ap_uint<16>(int16_t(clip16(y[DIM + KVD + i])));
        }
        KC[l * SEQ + pos] = kw;
        VC[l * SEQ + pos] = vw;

        attention(l, pos, q16, q, m);
        plain_quant<DIM>(q, m, x, sx);
        matvec64(page + OFF_WO, DIM, x, sx, y, 0, best);
        for (int c = 0; c < DIM; c++) {
#pragma HLS PIPELINE II=1
            h[c] += y[c];
        }

        rmsnorm_quant(h, G_FFN[l], x, sx);
        matvec64(page + OFF_W1, 2 * HID, x, sx, y, 0, best);
        m = 0;
        for (int i = 0; i < HID; i++) {
#pragma HLS PIPELINE II=1
            int32_t v = silu_mul(y[i], y[HID + i]);
            a1[i] = v;
            if (abs48(v) > m) m = abs48(v);
        }
        plain_quant<HID>(a1, m, xh, sx);
        matvec_w2(l, xh, sx, y);
        for (int c = 0; c < DIM; c++) {
#pragma HLS PIPELINE II=1
            h[c] += y[c];
        }
#ifdef FWLLM_TRACE
        for (int c = 0; c < DIM; c++) trace_h[l][c] = h[c];
#endif
    }

    rmsnorm_quant(h, G_FINAL, x, sx);
    matvec64(OFF_EMB, VOCAB, x, sx, y, 0, best);
    if (temp != 0) best = sample(y, best, temp, cutoff, seed);
    *next = best;
    *score = y[best];
}
