#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

python -m py_compile python/build_test_model.py python/run_inference.py

if ! command -v nvcc >/dev/null 2>&1; then
  echo "WARN: nvcc not found; skipping CUDA configure/build/run validation." >&2
  exit 0
fi

cmake -S . -B build-smoke \
  -DBUILD_ORT_CUSTOM_OPS=OFF \
  -DBUILD_CUDA_SMOKE_TEST=ON \
  -DBUILD_CUDA_BENCHMARK=OFF
cmake --build build-smoke -j
ctest --test-dir build-smoke --output-on-failure

cmake -S . -B build-bench \
  -DBUILD_ORT_CUSTOM_OPS=OFF \
  -DBUILD_CUDA_SMOKE_TEST=OFF \
  -DBUILD_CUDA_BENCHMARK=ON
cmake --build build-bench -j
CUDA_BENCH_SIZE="${CUDA_BENCH_SIZE:-16777216}" \
CUDA_BENCH_WARMUP="${CUDA_BENCH_WARMUP:-30}" \
CUDA_BENCH_ITERS="${CUDA_BENCH_ITERS:-200}" \
  ./build-bench/cuda_kernels_benchmark
