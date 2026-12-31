#include <cstdio>
#include <cstdlib>

#include "fwllm_core.h"

// Reads golden vectors written by sw/export_hls.py: "token pos temp cutoff seed next score" per line,
// and with FWLLM_TRACE the residual after every layer. Returns the number of mismatches.
int main(int argc, char **argv) {
    const char *vec_path = argc > 1 ? argv[1] : "vectors.txt";
    const char *trace_path = argc > 2 ? argv[2] : "trace.txt";
    int limit = argc > 3 ? atoi(argv[3]) : 1 << 30;
    FILE *fv = fopen(vec_path, "r");
    if (!fv) {
        printf("cannot open %s\n", vec_path);
        return 1;
    }
#ifdef FWLLM_TRACE
    FILE *ft = fopen(trace_path, "r");
    if (!ft) {
        printf("cannot open %s\n", trace_path);
        return 1;
    }
#endif
    int token, pos, temp, cutoff, want_next, n = 0, bad = 0, bad_trace = 0;
    unsigned seed;
    long long want_score;
    while (n < limit && fscanf(fv, "%d %d %d %d %u %d %lld", &token, &pos, &temp, &cutoff, &seed, &want_next,
                               &want_score) == 7) {
        int next;
        long long score;
        fwllm_core(token, pos, &next, &score, temp, cutoff, seed);
        if (next != want_next || score != want_score) {
            if (bad < 10) printf("pos %d token %d: got %d %lld, want %d %lld\n", pos, token, next, score, want_next, want_score);
            bad++;
        }
#ifdef FWLLM_TRACE
        for (int l = 0; l < NL; l++)
            for (int c = 0; c < DIM; c++) {
                int v;
                if (fscanf(ft, "%d", &v) != 1) return 1;
                if (v != trace_h[l][c]) {
                    if (bad_trace < 10) printf("pos %d layer %d dim %d: h %d, want %d\n", pos, l, c, trace_h[l][c], v);
                    bad_trace++;
                }
            }
#endif
        n++;
    }
    printf("%d tokens, %d output mismatches, %d residual mismatches\n", n, bad, bad_trace);
    return bad + bad_trace ? 1 : 0;
}
