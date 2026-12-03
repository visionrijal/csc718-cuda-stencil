# CSC 718 Assignment 4: 2D Five-Point Stencil in CUDA

## Files

| File | Purpose |
|---|---|
| `common.h` | Deterministic init, CPU stencil, checksum, max-error, monotonic timer, median (shared by all programs) |
| `stencil_cpu.c` | Sequential CPU reference: `./stencil_cpu N` |
| `gpu_common.cuh` | CUDA error checking, device info, correctness check and timing driver shared by both CUDA programs |
| `stencil_basic.cu` | Basic CUDA kernel (global memory only): `./stencil_basic N BLOCK` |
| `stencil_tiled.cu` | Shared-memory tiled CUDA kernel: `./stencil_tiled N BLOCK` |
| `Makefile` | Builds all three programs with `-O2` |
| `run_all.sh` | Runs every required experiment and saves evidence to `results/` |
| `make_tables.py` | Turns `results/summary.txt` into the report tables (times, speedups) |

## Build (exact commands)

On the Open OnDemand GPU node (Jupyter terminal, or prefix each line with `!` in a notebook cell):

```
make
```

That runs:

```
gcc -O2 -Wall -o stencil_cpu stencil_cpu.c -lm
nvcc -O2 -o stencil_basic stencil_basic.cu
nvcc -O2 -o stencil_tiled stencil_tiled.cu
```

If `nvcc` is not on the PATH, load it first (for example `module load cuda`).

## Run (exact commands)

```
./stencil_cpu 513
./stencil_basic 513 16
./stencil_tiled 513 16
```

All experiments at once (default performance sizes N = 4096 and 8192):

```
bash run_all.sh            # or: bash run_all.sh 4096 8192
python3 make_tables.py     # prints the report tables from results/summary.txt
```

`run_all.sh` records `nvidia-smi`, `nvcc --version`, the N = 513 correctness runs, extra correctness runs (N = 1, 2, 3, 17, 100, 1000 with BLOCK = 8, 16, 32), the BLOCK = 16 main comparison for both large N, and the BLOCK = 8/16/32 experiment at the larger N. Everything goes to `results/evidence.txt`; the one-line `RESULT` summaries go to `results/summary.txt`.

## Environment

Results were collected in a Jupyter session on the DSU Open OnDemand cluster (node `Slurm-3-3`). The full log is `results/evidence.txt`.

- GPU: MIG partition `1g.12gb` of an NVIDIA H100 NVL (compute capability 9.0, 16 SMs, 11008 MiB, maxThreadsPerBlock = 1024, 48 KB shared memory per block)
- Driver: 610.57.04
- CUDA compiler: nvcc 13.3 (V13.3.73), from `/usr/local/cuda/bin`; host compiler gcc 12.2.0 (Debian)
- Each CUDA program prints the GPU name, compute capability, SM count, `maxThreadsPerBlock` and shared memory per block. It refuses to run if BLOCK x BLOCK exceeds `maxThreadsPerBlock`, so it confirms that BLOCK = 32 (1024 threads) is supported.

`nvcc` is not on the PATH by default on the cluster. In a notebook cell, add it with:

```python
import os
os.environ["PATH"] = "/usr/local/cuda/bin:" + os.environ["PATH"]
```

## Problem sizes and block sizes

- Correctness: N = 513, BLOCK = 16 (513 is not a multiple of 16, so the last block row and column are partial).
- Performance: N = 4096 and N = 8192, BLOCK = 16 for all three implementations.
- Block-size experiment: N = 8192, BLOCK in {8, 16, 32}.

## Results (H100 NVL MIG 1g.12gb)

All 30 GPU runs in `run_all.sh` passed, including the extra non-divisible N checks. Times are in ms, median of 5 trials.

**Correctness (N = 513, BLOCK = 16)**

| Version | CPU checksum | GPU checksum | Max abs error | Status |
|---|---|---|---|---|
| basic | 131584.147807 | 131584.147807 | 0.000e+00 | PASS |
| tiled | 131584.147807 | 131584.147807 | 0.000e+00 | PASS |

**Main comparison (BLOCK = 16)**

| N | CPU | basic kernel | tiled kernel | basic end-to-end | tiled end-to-end |
|---|---|---|---|---|---|
| 4096 | 16.853 | 0.5460 | 0.7476 | 10.420 | 10.721 |
| 8192 | 66.283 | 2.1793 | 2.9786 | 41.292 | 42.119 |

**Speedups (BLOCK = 16)**

| N | basic kernel | tiled kernel | basic end-to-end | tiled end-to-end | tiled vs basic kernel |
|---|---|---|---|---|---|
| 4096 | 30.9x | 22.5x | 1.62x | 1.57x | 0.730x |
| 8192 | 30.4x | 22.3x | 1.61x | 1.57x | 0.732x |

**Block-size experiment (N = 8192, kernel time)**

| BLOCK | threads/block | basic kernel | tiled kernel | tiled vs basic |
|---|---|---|---|---|
| 8 | 64 | 2.4274 | 3.4517 | 0.703x |
| 16 | 256 | 2.1792 | 2.9879 | 0.729x |
| 32 | 1024 | 2.5583 | 3.3050 | 0.774x |

On this GPU the tiled kernel is slower than the basic kernel at every block size; see `report/report.pdf` for the discussion.

## Implementation summary

- **Stencil**: `B[r,c] = (A[r,c] + A[r-1,c] + A[r+1,c] + A[r,c-1] + A[r,c+1]) / 5.0f` for interior cells; first/last row and column are copied. Input is `A[row*N+col] = ((row*17 + col*13) % 101) / 100.0f`. All single precision.
- **Basic CUDA**: one thread per output element, 2D grid of 2D BLOCK x BLOCK blocks, grid = `ceil(N/BLOCK)` in each dimension. `r = blockIdx.y*blockDim.y + threadIdx.y`, `c = blockIdx.x*blockDim.x + threadIdx.x`; threads with `r >= N` or `c >= N` do nothing. All five values are read from global memory.
- **Tiled CUDA**: each block uses dynamic shared memory of `(BLOCK+2) x (BLOCK+2)` floats. Every in-range thread loads its own cell; threads on the block's left/right/top/bottom edges also load the one-cell halo, but only if that neighbor index is inside `[0, N)`. Corners are not needed. Every thread reaches `__syncthreads()` (there is no early return). Afterwards each in-range thread computes its output from the tile using the same boundary rule.

## Correctness method

Each CUDA program initializes the same input, computes the CPU reference on the host, runs one kernel launch, synchronizes, copies the result back and compares **every** element. It prints the CPU and GPU checksums (sum of all outputs, accumulated in double), the maximum absolute error, and `PASS` if the error is at most 1e-5 (otherwise `FAIL`, exit code 2). NaN outputs count as FAIL. All CUDA API calls are wrapped in `CUDA_CHECK`; launches are followed by `cudaGetLastError()` and `cudaDeviceSynchronize()`.

## Timing method

- **CPU**: `clock_gettime(CLOCK_MONOTONIC)` around one stencil application; 5 trials; median reported.
- **GPU kernel-only**: input copied to the device first; one unmeasured warm-up launch; `cudaDeviceSynchronize()`; time 20 back-to-back launches on the same buffers; `cudaDeviceSynchronize()`; batch time / 20. Repeated 5 times; median reported.
- **GPU end-to-end**: host and device buffers allocated beforehand; timer starts right before the host-to-device `cudaMemcpy`, includes one kernel launch and the device-to-host `cudaMemcpy`, then `cudaDeviceSynchronize()` before stopping. 5 trials; median reported.
- Initialization, CPU reference computation, verification, printing and allocation are outside all timed regions.

## Assumptions and known limitations

- Square N x N arrays and square BLOCK x BLOCK blocks only.
- Host memory is ordinary pageable memory (`malloc`), so end-to-end times include pageable-transfer overhead.
- Indices use `int`; N up to about 46,000 is safe (N*N < 2^31). That is far beyond what fits in GPU memory for this assignment.
- Timings use a host wall-clock timer with explicit device synchronization, not CUDA events.
