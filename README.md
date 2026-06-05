# Raw Native Metal Q4_0 Matvec

This project is a small raw Metal/MSL inference-kernel demo for:

```text
y = dequant(W_q4_0) @ x
```

`W_q4_0` uses the llama.cpp-style Q4_0 block layout:

- 32 weights per block
- 1 FP16 scale per block
- 16 bytes containing 32 packed 4-bit values
- 18 bytes per block, or 4.5 bits per weight

The packed nibble convention is lower nibble for weights 0..15 and upper nibble for weights 16..31. Dequantization uses `(q - 8) * scale`.

## Native Metal Q4_0 Matvec

The Metal path uses raw Metal APIs only:

- `MTLDevice`
- `MTLCommandQueue`
- `MTLBuffer`
- `MTLComputePipelineState`
- `MTLCommandBuffer`
- `MTLComputeCommandEncoder`

It does not use MPS, Core ML, PyTorch Metal, Apple Accelerate, or model-level runtime abstractions.

Two kernels are included:

- `naive`: one Metal thread computes one output row and loops over all Q4_0 blocks in that row.
- `rowgroup`: one Metal threadgroup computes one output row; threads split the K dimension by Q4_0 blocks, accumulate partial sums, reduce through threadgroup memory, then write one output value.

Synthetic data is enough for this first kernel validation because the kernel only depends on the Q4_0 byte layout, the input vector, and the dequantization convention. The CLI generates random FP32 weights and inputs, quantizes the weights into the exact Q4_0 block layout, runs the Metal kernel, and compares the output against a CPU reference that dequantizes the Q4_0 blocks directly. A full model is not needed to prove this isolated matrix-vector primitive.

## Build

On macOS with CMake and Xcode command line tools:

```bash
cmake -S . -B build
cmake --build build --config Release
```

The Metal target is enabled only on Apple platforms. On Linux or Windows, CMake will configure without creating the Metal executable.

The `.metal` files are compiled at runtime with `newLibraryWithSource`, and CMake copies `shaders/metal` next to the executable.

## Run

```bash
./build/metal_q4_matvec --n 4096 --k 4096 --kernel naive --reps 50
./build/metal_q4_matvec --n 4096 --k 4096 --kernel rowgroup --reps 50
```

CLI options:

```text
--n OUTPUT_ROWS
--k INPUT_COLUMNS        must be a multiple of 32
--kernel naive|rowgroup
--reps TIMING_REPS
--seed RANDOM_SEED
--no-validate
```

## Validation

Validation compares Metal output with a CPU reference computed from the quantized Q4_0 bytes, not from the original FP32 matrix. This isolates GPU kernel correctness from quantization error.

Reported correctness metrics:

- `max_abs_err`
- `RMSE`
- validation pass/fail

## Benchmark Metrics

The CLI reports:

- best latency ms
- average latency ms
- p50 latency ms
- p95 latency ms
- rows/sec
- effective memory bandwidth GB/s
- bits/weight
- approximate GPU buffer memory footprint

When Metal command-buffer GPU timestamps are available, those are used. Otherwise the CLI falls back to high-resolution host wall-clock timing and labels the timing source clearly.

This project reports only this isolated kernel benchmark. It does not claim model-level throughput, iPhone or iPad performance, or speedups until measured on real hardware. Results for a MacBook Air should be described as Apple Silicon / on-device Apple GPU measurements.
