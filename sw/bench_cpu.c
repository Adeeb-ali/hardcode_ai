// Speed of the float model on a desktop CPU, using llama2.c's run.c (place it on the include path).
//   gcc -Ofast -march=native -I<llama2.c> sw/bench_cpu.c -o build/bench_cpu -lm
//   build/bench_cpu model/weights/stories260K.bin
#define TESTING
#include "run.c"

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s stories260K.bin\n", argv[0]);
        return 1;
    }
    Transformer t;
    build_transformer(&t, argv[1]);

    int tokens = 0;
    double start = now();
    while (now() - start < 4) {
        int token = 1;
        for (int pos = 0; pos < 300; pos++) {
            token = sample_argmax(forward(&t, token, pos), t.config.vocab_size);
            tokens++;
            if (token == 1) break;
        }
    }
    printf("300-token story: %.0f tokens/s\n", tokens / (now() - start));

    const int positions[] = {0, 63, 255, 511};
    for (int i = 0; i < 4; i++) {
        int n = 0;
        start = now();
        for (; now() - start < 1.5; n++) forward(&t, 1, positions[i]);
        printf("position %3d: %.0f tokens/s\n", positions[i], n / (now() - start));
    }
    free_transformer(&t);
    return 0;
}
