/* common.h - shared helpers for the CPU, basic CUDA and tiled CUDA stencil programs. */
#ifndef COMMON_H
#define COMMON_H

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>

#define NUM_TRIALS 5     /* repeated measurements, median is reported   */
#define BATCH      20    /* kernel launches per kernel-only measurement  */
#define TOL        1e-5f /* correctness tolerance                        */

/* Deterministic input required by the assignment. */
static inline void init_input(float *A, int N)
{
    for (int row = 0; row < N; row++)
        for (int col = 0; col < N; col++)
            A[row * N + col] = ((row * 17 + col * 13) % 101) / 100.0f;
}

/* Sequential five-point stencil; boundary cells are copied. */
static inline void stencil_cpu(const float *A, float *B, int N)
{
    for (int r = 0; r < N; r++) {
        for (int c = 0; c < N; c++) {
            int i = r * N + c;
            if (r == 0 || c == 0 || r == N - 1 || c == N - 1)
                B[i] = A[i];
            else
                B[i] = (A[i] + A[i - N] + A[i + N] + A[i - 1] + A[i + 1]) / 5.0f;
        }
    }
}

/* Sum of all output elements (accumulated in double to limit rounding). */
static inline double checksum(const float *B, int N)
{
    double s = 0.0;
    for (long i = 0; i < (long)N * N; i++) s += B[i];
    return s;
}

static inline float max_abs_error(const float *ref, const float *out, int N)
{
    float m = 0.0f;
    for (long i = 0; i < (long)N * N; i++) {
        float d = fabsf(ref[i] - out[i]);
        if (d > m || d != d) m = d; /* d != d catches NaN so it counts as FAIL */
    }
    return m;
}

/* Monotonic wall-clock time in milliseconds. */
static inline double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

static inline int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static inline double median(double *v, int n)
{
    qsort(v, n, sizeof(double), cmp_double);
    return (n % 2) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

#endif
