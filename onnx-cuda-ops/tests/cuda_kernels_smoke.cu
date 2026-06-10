#include "kernels.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

namespace {

void CheckCuda(cudaError_t err, const char* where) {
  if (err != cudaSuccess) {
    std::cerr << "CUDA error at " << where << ": " << cudaGetErrorString(err) << "\n";
    std::exit(1);
  }
}

bool NearlyEqual(float a, float b, float eps = 1e-6f) {
  return std::fabs(a - b) <= eps;
}

}  // namespace

int main() {
  constexpr int64_t kSize = 8;
  std::vector<float> host_in(kSize);
  for (int i = 0; i < kSize; ++i) {
    host_in[i] = static_cast<float>(i);
  }

  int device_id = 0;
  CheckCuda(cudaGetDevice(&device_id), "cudaGetDevice");

  cudaDeviceProp prop{};
  CheckCuda(cudaGetDeviceProperties(&prop, device_id), "cudaGetDeviceProperties");

  float *d_in = nullptr, *d_tmp = nullptr, *d_out = nullptr;
  CheckCuda(cudaMalloc(&d_in, sizeof(float) * kSize), "cudaMalloc(d_in)");
  CheckCuda(cudaMalloc(&d_tmp, sizeof(float) * kSize), "cudaMalloc(d_tmp)");
  CheckCuda(cudaMalloc(&d_out, sizeof(float) * kSize), "cudaMalloc(d_out)");

  CheckCuda(cudaMemcpy(d_in, host_in.data(), sizeof(float) * kSize, cudaMemcpyHostToDevice), "cudaMemcpy H2D");

  LaunchAddScalarKernel(nullptr, d_in, d_tmp, 3.0f, kSize);
  CheckCuda(cudaGetLastError(), "LaunchAddScalarKernel");
  LaunchMulScalarKernel(nullptr, d_tmp, d_out, 0.5f, kSize);
  CheckCuda(cudaGetLastError(), "LaunchMulScalarKernel");
  CheckCuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");

  std::vector<float> host_out(kSize, 0.0f);
  CheckCuda(cudaMemcpy(host_out.data(), d_out, sizeof(float) * kSize, cudaMemcpyDeviceToHost), "cudaMemcpy D2H");

  for (int i = 0; i < kSize; ++i) {
    const float expected = (host_in[i] + 3.0f) * 0.5f;
    if (!NearlyEqual(host_out[i], expected)) {
      std::cerr << "Mismatch at " << i << ": got " << host_out[i] << " expected " << expected << "\n";
      cudaFree(d_in);
      cudaFree(d_tmp);
      cudaFree(d_out);
      return 7;
    }
  }

  CheckCuda(cudaFree(d_in), "cudaFree(d_in)");
  CheckCuda(cudaFree(d_tmp), "cudaFree(d_tmp)");
  CheckCuda(cudaFree(d_out), "cudaFree(d_out)");

  std::cout << "CUDA smoke test passed on device " << device_id << " (" << prop.name << ")" << std::endl;
  return 0;
}
