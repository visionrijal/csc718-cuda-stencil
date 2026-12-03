/* stencil_tiled.cu - shared-memory tiled CUDA five-point stencil.
 * Usage: ./stencil_tiled N BLOCK
 *
 * Each BLOCK x BLOCK thread block stages a (BLOCK+2) x (BLOCK+2) tile in dynamic
 * shared memory: its own BLOCK x BLOCK cells plus a one-cell halo on each side.
 * Threads on the block's edges load the halo cells. All loads are bounds-checked so
 * nothing outside the N x N array is read. Every thread reaches __syncthreads()
 * (no early return), and only then does each thread compute its output from the tile. */
#include "gpu_common.cuh"

__global__ void stencil_tiled_kernel(const float *A, float *B, int N)
{
    extern __shared__ float tile[];   /* (BLOCK+2) * (BLOCK+2) floats */
    const int W = blockDim.x + 2;     /* tile width including halo   */

    int tx = threadIdx.x, ty = threadIdx.y;
    int c = blockIdx.x * blockDim.x + tx; /* global column */
    int r = blockIdx.y * blockDim.y + ty; /* global row    */
    int sx = tx + 1, sy = ty + 1;         /* position inside the tile (offset by halo) */
    bool inside = (r < N && c < N);

    /* 1. Center value. */
    if (inside) tile[sy * W + sx] = A[r * N + c];

    /* 2. Halo values: edge threads load the neighbor just outside the block,
          only if that neighbor exists in the global array. Corners are not
          needed by a five-point stencil. In a partial edge block the last valid
          thread is on the domain boundary, so it never needs a halo neighbor. */
    if (inside) {
        if (tx == 0 && c > 0)                              tile[sy * W + 0]      = A[r * N + c - 1];
        if (tx == blockDim.x - 1 && c + 1 < N)             tile[sy * W + sx + 1] = A[r * N + c + 1];
        if (ty == 0 && r > 0)                              tile[0 * W + sx]      = A[(r - 1) * N + c];
        if (ty == blockDim.y - 1 && r + 1 < N)             tile[(sy + 1) * W + sx] = A[(r + 1) * N + c];
    }

    /* 3. Barrier reached by every thread in the block. */
    __syncthreads();

    /* 4. Compute from shared memory. */
    if (inside) {
        int i = r * N + c;
        if (r == 0 || c == 0 || r == N - 1 || c == N - 1)
            B[i] = tile[sy * W + sx];   /* boundary: copy */
        else
            B[i] = (tile[sy * W + sx] + tile[(sy - 1) * W + sx] + tile[(sy + 1) * W + sx] +
                    tile[sy * W + sx - 1] + tile[sy * W + sx + 1]) / 5.0f;
    }
}

static void launch_tiled(const float *dA, float *dB, int N, int BLOCK)
{
    dim3 block(BLOCK, BLOCK);
    dim3 grid((N + BLOCK - 1) / BLOCK, (N + BLOCK - 1) / BLOCK); /* ceiling division */
    size_t shmem = (size_t)(BLOCK + 2) * (BLOCK + 2) * sizeof(float);
    stencil_tiled_kernel<<<grid, block, shmem>>>(dA, dB, N);
}

int main(int argc, char **argv)
{
    return run_gpu("tiled", launch_tiled, argc, argv);
}
