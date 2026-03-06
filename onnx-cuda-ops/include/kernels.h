#pragma once

#include <cuda_runtime.h>

#include <cstdint>

void LaunchAddScalarKernel(cudaStream_t stream, const float* input, float* output, float scalar, int64_t size);
void LaunchMulScalarKernel(cudaStream_t stream, const float* input, float* output, float scalar, int64_t size);
