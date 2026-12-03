/* gpu_common.cuh - shared host-side driver used by stencil_basic.cu and stencil_tiled.cu.
 * Each program supplies a launch function; this file does setup, correctness checking
 * and timing so both CUDA versions are measured in exactly the same way. */
#ifndef GPU_COMMON_CUH
#define GPU_COMMON_CUH

#include <cuda_runtime.h>
#include "common.h"

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err_ = (call);                                              \
        if (err_ != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call, __FILE__,    \
                    __LINE__, cudaGetErrorString(err_));                        \
            exit(1);                                                            \
        }                                                                       \
    } while (0)

/* Check for launch-configuration errors right after a kernel launch. */
#define CUDA_CHECK_LAUNCH() CUDA_CHECK(cudaGetLastError())

typedef void (*launch_fn)(const float *dA, float *dB, int N, int BLOCK);

static int run_gpu(const char *name, launch_fn launch, int argc, char **argv)
{
    if (argc != 3) { fprintf(stderr, "Usage: %s N BLOCK\n", argv[0]); return 1; }
    int N = atoi(argv[1]);
    int BLOCK = atoi(argv[2]);
    if (N < 1 || BLOCK < 1) { fprintf(stderr, "N and BLOCK must be positive\n"); return 1; }

    /* Device information (execution evidence) and block-size check. */
    int dev;
    cudaDeviceProp p;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaGetDeviceProperties(&p, dev));
    printf("[%s] GPU: %s (CC %d.%d, %d SMs, maxThreadsPerBlock=%d, sharedMemPerBlock=%zu B)\n",
           name, p.name, p.major, p.minor, p.multiProcessorCount,
           p.maxThreadsPerBlock, p.sharedMemPerBlock);
    if (BLOCK * BLOCK > p.maxThreadsPerBlock) {
        fprintf(stderr, "BLOCK=%d needs %d threads/block but GPU supports %d\n",
                BLOCK, BLOCK * BLOCK, p.maxThreadsPerBlock);
        return 1;
    }

    /* Host and device allocation + initialization (not timed). */
    size_t bytes = (size_t)N * N * sizeof(float);
    float *hA = (float *)malloc(bytes);
    float *hB = (float *)malloc(bytes);
    float *hRef = (float *)malloc(bytes);
    if (!hA || !hB || !hRef) { fprintf(stderr, "malloc failed\n"); return 1; }
    init_input(hA, N);
    stencil_cpu(hA, hRef, N); /* CPU reference for verification */

    float *dA, *dB;
    CUDA_CHECK(cudaMalloc(&dA, bytes));
    CUDA_CHECK(cudaMalloc(&dB, bytes));

    /* ---------- Correctness: one launch, compare every element with CPU ---------- */
    CUDA_CHECK(cudaMemcpy(dA, hA, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(dB, 0, bytes));
    launch(dA, dB, N, BLOCK);
    CUDA_CHECK_LAUNCH();
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(hB, dB, bytes, cudaMemcpyDeviceToHost));

    float err = max_abs_error(hRef, hB, N);
    int pass = err <= TOL;
    int grid = (N + BLOCK - 1) / BLOCK;
    printf("[%s] N=%d BLOCK=%d grid=%dx%d\n", name, N, BLOCK, grid, grid);
    printf("  CPU checksum = %.6f\n", checksum(hRef, N));
    printf("  GPU checksum = %.6f\n", checksum(hB, N));
    printf("  max abs error = %.3e  -> %s\n", err, pass ? "PASS" : "FAIL");

    /* ---------- Kernel-only timing ---------- */
    /* Input is already on the device. One unmeasured warm-up launch, then
       NUM_TRIALS batches of BATCH launches; each batch is bracketed by syncs. */
    launch(dA, dB, N, BLOCK);
    CUDA_CHECK_LAUNCH();
    CUDA_CHECK(cudaDeviceSynchronize());
    double tk[NUM_TRIALS];
    for (int k = 0; k < NUM_TRIALS; k++) {
        CUDA_CHECK(cudaDeviceSynchronize());
        double t0 = now_ms();
        for (int i = 0; i < BATCH; i++) launch(dA, dB, N, BLOCK);
        CUDA_CHECK(cudaDeviceSynchronize());
        tk[k] = (now_ms() - t0) / BATCH;
        CUDA_CHECK_LAUNCH();
    }

    /* ---------- End-to-end timing: H2D copy + 1 kernel + D2H copy ---------- */
    double te[NUM_TRIALS];
    for (int k = 0; k < NUM_TRIALS; k++) {
        CUDA_CHECK(cudaDeviceSynchronize());
        double t0 = now_ms();
        CUDA_CHECK(cudaMemcpy(dA, hA, bytes, cudaMemcpyHostToDevice));
        launch(dA, dB, N, BLOCK);
        CUDA_CHECK(cudaMemcpy(hB, dB, bytes, cudaMemcpyDeviceToHost)); /* blocking */
        CUDA_CHECK(cudaDeviceSynchronize());
        te[k] = now_ms() - t0;
        CUDA_CHECK_LAUNCH();
    }

    printf("  kernel avg per launch (ms), %d trials of %d launches:", NUM_TRIALS, BATCH);
    for (int k = 0; k < NUM_TRIALS; k++) printf(" %.4f", tk[k]);
    printf("\n  end-to-end (ms), %d trials:", NUM_TRIALS);
    for (int k = 0; k < NUM_TRIALS; k++) printf(" %.4f", te[k]);
    printf("\n");
    printf("RESULT impl=%s N=%d BLOCK=%d kernel_ms=%.4f e2e_ms=%.4f maxerr=%.3e %s\n",
           name, N, BLOCK, median(tk, NUM_TRIALS), median(te, NUM_TRIALS), err,
           pass ? "PASS" : "FAIL");

    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));
    free(hA); free(hB); free(hRef);
    return pass ? 0 : 2;
}

#endif
