# ONNX CUDA Simple Ops

A minimal C++/CUDA project that adds two custom ONNX Runtime operators:

- `cuda.simple::AddScalar` — adds a scalar value to each `float32` input element.
- `cuda.simple::MulScalar` — multiplies each `float32` input element by a scalar value.

This starter includes:
- a **CUDA smoke test** (correctness)
- a **CUDA benchmark** (timing + throughput metrics)

## Layout

- `src/kernels.cu`: CUDA kernels and launch wrappers.
- `src/custom_ops.cc`: ONNX Runtime custom op registration + kernel dispatch.
- `tests/cuda_kernels_smoke.cu`: CUDA runtime correctness validation.
- `tests/cuda_kernels_benchmark.cu`: CUDA timing + effective throughput metrics.
- `python/build_test_model.py`: creates a tiny ONNX model using the custom ops.
- `python/run_inference.py`: runs model inference with CUDA EP.

## Build ONNX Runtime custom-op library

Requirements:

- CUDA toolkit (`nvcc`)
- ONNX Runtime build/install with headers + shared library
- CMake 3.21+

```bash
cd onnx-cuda-ops
cmake -S . -B build -DORT_ROOT=/absolute/path/to/onnxruntime
cmake --build build -j
```

## One-command validation

Use this command in Ubuntu WSL or any CUDA-enabled Linux environment:

```bash
cd onnx-cuda-ops
./scripts/run_validation.sh
```

The script validates Python helpers, then runs CUDA smoke and benchmark checks when `nvcc` is available.

## Run CUDA smoke test (no ORT needed)

```bash
cd onnx-cuda-ops
cmake -S . -B build-smoke -DBUILD_ORT_CUSTOM_OPS=OFF -DBUILD_CUDA_SMOKE_TEST=ON -DBUILD_CUDA_BENCHMARK=OFF
cmake --build build-smoke -j
./build-smoke/cuda_kernels_smoke_test
```

## Run CUDA benchmark (no ORT needed)

```bash
cd onnx-cuda-ops
cmake -S . -B build-bench -DBUILD_ORT_CUSTOM_OPS=OFF -DBUILD_CUDA_SMOKE_TEST=OFF -DBUILD_CUDA_BENCHMARK=ON
cmake --build build-bench -j
./build-bench/cuda_kernels_benchmark
```

Optional benchmark parameters:

```bash
CUDA_BENCH_SIZE=16777216 CUDA_BENCH_WARMUP=30 CUDA_BENCH_ITERS=200 ./build-bench/cuda_kernels_benchmark
```

Output includes:

- GPU name
- total elapsed time (ms)
- time per iteration (ms)
- effective ops/sec
- effective memory bandwidth (GB/s)

## Run ONNX demo

```bash
cd onnx-cuda-ops/python
python build_test_model.py
python run_inference.py
```

## WSL + Codex + GitHub handoff

See `WSL_CODEX_SETUP.md` for exact steps to push this branch to your GitHub account, clone in Ubuntu WSL, run Codex in that clone, and execute CUDA tests/benchmarks on your NVIDIA GPU.

## Code review notes

See `CODE_REVIEW.md` for the review summary, fixes made during review, and validation status.
