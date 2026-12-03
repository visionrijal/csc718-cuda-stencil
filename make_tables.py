#!/usr/bin/env python3
"""Turn results/summary.txt (RESULT lines from run_all.sh) into report tables with speedups.
Usage: python3 make_tables.py [results/summary.txt]"""
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "results/summary.txt"
rows = []
for line in open(path):
    d = dict(tok.split("=", 1) for tok in line.split()[1:] if "=" in tok)
    rows.append(d)

cpu = {int(d["N"]): float(d["cpu_ms"]) for d in rows if d["impl"] == "cpu"}
# run_all.sh runs (N2, BLOCK=16) twice: once in the main comparison and again in the
# block-size study. Main tables use the first run; the block-size table uses the last.
gpu, gpu_last = {}, {}
for d in rows:
    if d["impl"] != "cpu":
        key = (d["impl"], int(d["N"]), int(d["BLOCK"]))
        gpu.setdefault(key, d)
        gpu_last[key] = d

print("## Correctness (N=513, BLOCK=16)\n")
print("| Version | max abs error | Status |\n|---|---|---|")
for impl in ("basic", "tiled"):
    d = gpu.get((impl, 513, 16))
    if d:
        status = "PASS" if float(d["maxerr"]) <= 1e-5 else "FAIL"
        print(f"| {impl} | {d['maxerr']} | {status} |")

big = sorted(n for n in cpu if n != 513)
print("\n## Main comparison (BLOCK=16), times in ms (median of 5)\n")
print("| N | CPU | basic kernel | tiled kernel | basic e2e | tiled e2e |\n|---|---|---|---|---|---|")
for n in big:
    b, t = gpu[("basic", n, 16)], gpu[("tiled", n, 16)]
    print(f"| {n} | {cpu[n]:.3f} | {float(b['kernel_ms']):.4f} | {float(t['kernel_ms']):.4f} | "
          f"{float(b['e2e_ms']):.3f} | {float(t['e2e_ms']):.3f} |")

print("\n## Speedups (BLOCK=16)\n")
print("| N | basic kernel | tiled kernel | basic e2e | tiled e2e | tiled vs basic kernel |\n|---|---|---|---|---|---|")
for n in big:
    b, t = gpu[("basic", n, 16)], gpu[("tiled", n, 16)]
    bk, tk, be, te = (float(b["kernel_ms"]), float(t["kernel_ms"]), float(b["e2e_ms"]), float(t["e2e_ms"]))
    print(f"| {n} | {cpu[n]/bk:.1f}x | {cpu[n]/tk:.1f}x | {cpu[n]/be:.2f}x | {cpu[n]/te:.2f}x | {bk/tk:.3f}x |")

nmax = max(big)
print(f"\n## Block-size experiment (N={nmax}), kernel ms\n")
print("| BLOCK | threads/block | basic kernel | tiled kernel | tiled vs basic |\n|---|---|---|---|---|")
for B in (8, 16, 32):
    b, t = gpu_last.get(("basic", nmax, B)), gpu_last.get(("tiled", nmax, B))
    if b and t:
        bk, tk = float(b["kernel_ms"]), float(t["kernel_ms"])
        print(f"| {B} | {B*B} | {bk:.4f} | {tk:.4f} | {bk/tk:.3f}x |")
