# ONNX CUDA Simple Ops

A minimal C++/CUDA project that adds two custom ONNX Runtime operators:

- `cuda.simple::AddScalar` — adds a scalar value to each `float32` input element.
- `cuda.simple::MulScalar` — multiplies each `float32` input element by a scalar value.

This starter now includes a **CUDA-only smoke test** so you can quickly validate the kernels on your GPU before wiring ONNX Runtime.

## Layout

- `src/kernels.cu`: CUDA kernels and launch wrappers.
- `src/custom_ops.cc`: ONNX Runtime custom op registration + kernel dispatch.
- `tests/cuda_kernels_smoke.cu`: CUDA runtime validation for both operators.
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

## Run CUDA smoke test (no ORT needed)

```bash
cd onnx-cuda-ops
cmake -S . -B build-smoke -DBUILD_ORT_CUSTOM_OPS=OFF -DBUILD_CUDA_SMOKE_TEST=ON
cmake --build build-smoke -j
./build-smoke/cuda_kernels_smoke_test
```

The smoke test verifies this transform for each element:

```text
y = (x + 3.0) * 0.5
```

## Run ONNX demo

```bash
cd onnx-cuda-ops/python
python build_test_model.py
python run_inference.py
```
