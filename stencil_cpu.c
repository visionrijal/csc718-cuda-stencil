/* stencil_cpu.c - sequential CPU reference.   Usage: ./stencil_cpu N */
#include "common.h"

int main(int argc, char **argv)
{
    if (argc != 2) { fprintf(stderr, "Usage: %s N\n", argv[0]); return 1; }
    int N = atoi(argv[1]);
    if (N < 1) { fprintf(stderr, "N must be positive\n"); return 1; }

    size_t bytes = (size_t)N * N * sizeof(float);
    float *A = (float *)malloc(bytes);
    float *B = (float *)malloc(bytes);
    if (!A || !B) { fprintf(stderr, "malloc failed\n"); return 1; }
    init_input(A, N);

    /* Time one stencil application per trial; report the median. */
    double t[NUM_TRIALS];
    for (int k = 0; k < NUM_TRIALS; k++) {
        double t0 = now_ms();
        stencil_cpu(A, B, N);
        t[k] = now_ms() - t0;
    }

    printf("[CPU] N=%d\n", N);
    printf("  trials (ms):");
    for (int k = 0; k < NUM_TRIALS; k++) printf(" %.3f", t[k]);
    printf("\n");
    printf("  checksum = %.6f\n", checksum(B, N));
    printf("RESULT impl=cpu N=%d BLOCK=- cpu_ms=%.4f\n", N, median(t, NUM_TRIALS));

    free(A); free(B);
    return 0;
}
