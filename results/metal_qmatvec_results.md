# Native Metal Q4_0 Matvec Results

Measured Apple Silicon results from `metal_q4_matvec`.

## System

- Mac model: not recorded
- Apple GPU: Apple M3 integrated GPU
- Chip: Apple M3
- macOS version: not recorded
- Build type: Release
- Timing source: Metal command-buffer GPU timestamps when available; otherwise host high-resolution wall-clock
- Notes: system model and macOS version should be recorded on the next benchmark run

## Benchmark Matrix

| Shape N x K | Kernel | Reps | p50 latency ms | p95 latency ms | Bandwidth GB/s | RMSE | Validation | Notes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 512 x 512 | naive | 50 | 0.068708 | 0.069625 | 17.437186 | 0.000003 | PASS | Apple M3 |
| 512 x 512 | rowgroup | 50 | 0.079333 | 0.080369 | 15.101848 | 0.000003 | PASS | Apple M3 |
| 1024 x 1024 | naive | 50 | 0.150500 | 0.242448 | 31.815442 | 0.000006 | PASS | Apple M3 |
| 1024 x 1024 | rowgroup | 50 | 0.152021 | 0.153254 | 31.497158 | 0.000006 | PASS | Apple M3 |
| 4096 x 4096 | naive | 50 | 1.067583 | 1.075019 | 71.715649 | 0.000026 | PASS | Apple M3 |
| 4096 x 4096 | rowgroup | 50 | 0.775521 | 0.778069 | 98.723888 | 0.000025 | PASS | Apple M3 |

## Rowgroup vs Naive

| Shape N x K | Naive p50 ms | Rowgroup p50 ms | Speedup rowgroup vs naive |
| --- | ---: | ---: | ---: |
| 512 x 512 | 0.068708 | 0.079333 | 0.87x |
| 1024 x 1024 | 0.150500 | 0.152021 | 0.99x |
| 4096 x 4096 | 1.067583 | 0.775521 | 1.38x |

## Commands

```bash
./build/metal_q4_matvec --n 512 --k 512 --kernel naive --reps 50
./build/metal_q4_matvec --n 512 --k 512 --kernel rowgroup --reps 50
./build/metal_q4_matvec --n 1024 --k 1024 --kernel naive --reps 50
./build/metal_q4_matvec --n 1024 --k 1024 --kernel rowgroup --reps 50
./build/metal_q4_matvec --n 4096 --k 4096 --kernel naive --reps 50
./build/metal_q4_matvec --n 4096 --k 4096 --kernel rowgroup --reps 50
```

## Metric Definitions

- Latency: per-dispatch command-buffer GPU time when available; otherwise host wait time.
- Bandwidth: logical bytes processed divided by p50 latency. Logical bytes include Q4_0 weight bytes, per-row input-vector reads, and output writes.
- RMSE: Metal output versus CPU reference output computed from the same Q4_0 bytes.
- Speedup: `naive_p50_ms / rowgroup_p50_ms`, filled only after both kernels are measured on the same machine and build.
