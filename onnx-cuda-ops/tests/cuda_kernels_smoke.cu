#include "kernels.h"

#include <cuda_runtime.h>

#include <cmath>
#include <iostream>
#include <vector>

namespace {
bool NearlyEqual(float a, float b, float eps = 1e-6f) {
  return std::fabs(a - b) <= eps;
}

int Run() {
  constexpr int64_t kSize = 8;
  std::vector<float> host_in(kSize);
  for (int i = 0; i < kSize; ++i) host_in[i] = static_cast<float>(i);

  float *d_in = nullptr, *d_tmp = nullptr, *d_out = nullptr;
  cudaError_t err = cudaSuccess;

  err = cudaMalloc(&d_in, sizeof(float) * kSize);
  if (err != cudaSuccess) return 1;
  err = cudaMalloc(&d_tmp, sizeof(float) * kSize);
  if (err != cudaSuccess) return 2;
  err = cudaMalloc(&d_out, sizeof(float) * kSize);
  if (err != cudaSuccess) return 3;

  err = cudaMemcpy(d_in, host_in.data(), sizeof(float) * kSize, cudaMemcpyHostToDevice);
  if (err != cudaSuccess) return 4;

  LaunchAddScalarKernel(nullptr, d_in, d_tmp, 3.0f, kSize);
  LaunchMulScalarKernel(nullptr, d_tmp, d_out, 0.5f, kSize);

  err = cudaDeviceSynchronize();
  if (err != cudaSuccess) return 5;

  std::vector<float> host_out(kSize, 0.0f);
  err = cudaMemcpy(host_out.data(), d_out, sizeof(float) * kSize, cudaMemcpyDeviceToHost);
  if (err != cudaSuccess) return 6;

  for (int i = 0; i < kSize; ++i) {
    const float expected = (host_in[i] + 3.0f) * 0.5f;
    if (!NearlyEqual(host_out[i], expected)) {
      std::cerr << "Mismatch at " << i << ": got " << host_out[i] << " expected " << expected << "\n";
      return 7;
    }
  }

  cudaFree(d_in);
  cudaFree(d_tmp);
  cudaFree(d_out);

  std::cout << "CUDA smoke test passed" << std::endl;
  return 0;
}
}  // namespace

int main() {
  return Run();
}
