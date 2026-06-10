#include "kernels.h"

namespace {
__global__ void AddScalarKernelCuda(const float* input, float* output, float scalar, int64_t size) {
  const int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < size) {
    output[idx] = input[idx] + scalar;
  }
}

__global__ void MulScalarKernelCuda(const float* input, float* output, float scalar, int64_t size) {
  const int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < size) {
    output[idx] = input[idx] * scalar;
  }
}
}  // namespace

void LaunchAddScalarKernel(cudaStream_t stream, const float* input, float* output, float scalar, int64_t size) {
  if (size <= 0) {
    return;
  }
  constexpr int kThreads = 256;
  const int blocks = static_cast<int>((size + kThreads - 1) / kThreads);
  AddScalarKernelCuda<<<blocks, kThreads, 0, stream>>>(input, output, scalar, size);
}

void LaunchMulScalarKernel(cudaStream_t stream, const float* input, float* output, float scalar, int64_t size) {
  if (size <= 0) {
    return;
  }
  constexpr int kThreads = 256;
  const int blocks = static_cast<int>((size + kThreads - 1) / kThreads);
  MulScalarKernelCuda<<<blocks, kThreads, 0, stream>>>(input, output, scalar, size);
}
