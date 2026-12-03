# Build all three programs with optimization enabled.
#   make                 -> uses nvcc / gcc from PATH
#   make NVCCFLAGS="-O2 -arch=sm_80"   (optional: target a specific GPU)
CC        ?= gcc
NVCC      ?= nvcc
CFLAGS    ?= -O2 -Wall
NVCCFLAGS ?= -O2

all: stencil_cpu stencil_basic stencil_tiled

stencil_cpu: stencil_cpu.c common.h
	$(CC) $(CFLAGS) -o $@ stencil_cpu.c -lm

stencil_basic: stencil_basic.cu gpu_common.cuh common.h
	$(NVCC) $(NVCCFLAGS) -o $@ stencil_basic.cu

stencil_tiled: stencil_tiled.cu gpu_common.cuh common.h
	$(NVCC) $(NVCCFLAGS) -o $@ stencil_tiled.cu

clean:
	rm -f stencil_cpu stencil_basic stencil_tiled

.PHONY: all clean
