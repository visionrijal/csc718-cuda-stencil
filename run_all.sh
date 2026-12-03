#!/bin/bash
# run_all.sh - build and run every experiment required by Assignment 4.
# All output is saved under results/ as execution evidence.
#   Usage: bash run_all.sh [N1] [N2]      (defaults: 4096 8192)
set -u
N1=${1:-4096}
N2=${2:-8192}
OUT=results
mkdir -p "$OUT"
LOG="$OUT/evidence.txt"
: > "$LOG"

log() { echo "$@" | tee -a "$LOG"; }
run() { log "\$ $*"; "$@" 2>&1 | tee -a "$LOG"; log ""; }

log "===== Environment ====="
run date
run hostname
run nvidia-smi
run nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv
run nvcc --version
run gcc --version

log "===== Build ====="
run make clean
run make

log "===== R1/R2 correctness: N=513 BLOCK=16 ====="
run ./stencil_cpu 513
run ./stencil_basic 513 16
run ./stencil_tiled 513 16

log "===== Extra correctness: N not divisible by BLOCK, all block sizes ====="
for B in 8 16 32; do
    for N in 1 2 3 17 100 1000; do
        run ./stencil_tiled $N $B
    done
done

log "===== Main comparison: BLOCK=16, N=$N1 and N=$N2 ====="
for N in $N1 $N2; do
    run ./stencil_cpu $N
    run ./stencil_basic $N 16
    run ./stencil_tiled $N 16
done

log "===== Block-size experiment: N=$N2, BLOCK in {8,16,32} ====="
for B in 8 16 32; do
    run ./stencil_basic $N2 $B
    run ./stencil_tiled $N2 $B
done

# One-line summary of every run (used for the report tables).
grep '^RESULT' "$LOG" > "$OUT/summary.txt"
echo "PASS/FAIL count:"; grep -c ' PASS' "$OUT/summary.txt"; grep -c ' FAIL' "$OUT/summary.txt"
echo "Done. Evidence in $LOG, summary in $OUT/summary.txt"
