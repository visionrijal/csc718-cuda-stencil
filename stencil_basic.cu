/* stencil_basic.cu - basic CUDA five-point stencil reading directly from global memory.
 * Usage: ./stencil_basic N BLOCK */
#include "gpu_common.cuh"

/* One thread per output element, 2D grid of 2D blocks. */
__global__ void stencil_basic_kernel(const float *A, float *B, int N)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x; /* global column */
    int r = blockIdx.y * blockDim.y + threadIdx.y; /* global row    */
    if (r >= N || c >= N) return;                  /* extra threads do nothing */

    int i = r * N + c;
    if (r == 0 || c == 0 || r == N - 1 || c == N - 1)
        B[i] = A[i];                               /* boundary: copy */
    else
        B[i] = (A[i] + A[i - N] + A[i + N] + A[i - 1] + A[i + 1]) / 5.0f;
}

static void launch_basic(const float *dA, float *dB, int N, int BLOCK)
{
    dim3 block(BLOCK, BLOCK);
    dim3 grid((N + BLOCK - 1) / BLOCK, (N + BLOCK - 1) / BLOCK); /* ceiling division */
    stencil_basic_kernel<<<grid, block>>>(dA, dB, N);
}

int main(int argc, char **argv)
{
    return run_gpu("basic", launch_basic, argc, argv);
}
