#include "kernels.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <vector>

namespace {

int64_t ReadSizeFromEnv() {
  const char* raw = std::getenv("CUDA_BENCH_SIZE");
  if (raw == nullptr) {
    return 1 << 24;  // ~16.7M floats
  }
  return std::atoll(raw);
}

int ReadIterationsFromEnv() {
  const char* raw = std::getenv("CUDA_BENCH_ITERS");
  if (raw == nullptr) {
    return 200;
  }
  return std::atoi(raw);
}

int ReadWarmupFromEnv() {
  const char* raw = std::getenv("CUDA_BENCH_WARMUP");
  if (raw == nullptr) {
    return 30;
  }
  return std::atoi(raw);
}

void CheckCuda(cudaError_t err, const char* where) {
  if (err != cudaSuccess) {
    std::cerr << "CUDA error at " << where << ": " << cudaGetErrorString(err) << "\n";
    std::exit(1);
  }
}

bool NearlyEqual(float a, float b, float eps = 1e-6f) {
  return std::fabs(a - b) <= eps;
}

void ValidateOutput(const std::vector<float>& host_out, float expected) {
  const int64_t checks[] = {0, static_cast<int64_t>(host_out.size() / 2), static_cast<int64_t>(host_out.size() - 1)};
  for (const auto idx : checks) {
    if (!NearlyEqual(host_out[idx], expected)) {
      std::cerr << "Benchmark validation mismatch at " << idx << ": got " << host_out[idx]
                << " expected " << expected << "\n";
      std::exit(3);
    }
  }
}

}  // namespace

int main() {
  const int64_t size = ReadSizeFromEnv();
  const int iters = ReadIterationsFromEnv();
  const int warmup = ReadWarmupFromEnv();

  if (size <= 0 || iters <= 0 || warmup < 0) {
    std::cerr << "Invalid benchmark parameters\n";
    return 2;
  }

  int device_id = 0;
  CheckCuda(cudaGetDevice(&device_id), "cudaGetDevice");

  cudaDeviceProp prop{};
  CheckCuda(cudaGetDeviceProperties(&prop, device_id), "cudaGetDeviceProperties");

  int runtime_version = 0;
  int driver_version = 0;
  CheckCuda(cudaRuntimeGetVersion(&runtime_version), "cudaRuntimeGetVersion");
  CheckCuda(cudaDriverGetVersion(&driver_version), "cudaDriverGetVersion");

  std::vector<float> host_in(size, 1.25f);

  float *d_in = nullptr, *d_tmp = nullptr, *d_out = nullptr;
  CheckCuda(cudaMalloc(&d_in, sizeof(float) * size), "cudaMalloc(d_in)");
  CheckCuda(cudaMalloc(&d_tmp, sizeof(float) * size), "cudaMalloc(d_tmp)");
  CheckCuda(cudaMalloc(&d_out, sizeof(float) * size), "cudaMalloc(d_out)");
  CheckCuda(cudaMemcpy(d_in, host_in.data(), sizeof(float) * size, cudaMemcpyHostToDevice), "cudaMemcpy H2D");

  for (int i = 0; i < warmup; ++i) {
    LaunchAddScalarKernel(nullptr, d_in, d_tmp, 3.0f, size);
    CheckCuda(cudaGetLastError(), "warmup LaunchAddScalarKernel");
    LaunchMulScalarKernel(nullptr, d_tmp, d_out, 0.5f, size);
    CheckCuda(cudaGetLastError(), "warmup LaunchMulScalarKernel");
  }
  CheckCuda(cudaDeviceSynchronize(), "warmup cudaDeviceSynchronize");

  cudaEvent_t start{}, stop{};
  CheckCuda(cudaEventCreate(&start), "cudaEventCreate(start)");
  CheckCuda(cudaEventCreate(&stop), "cudaEventCreate(stop)");

  CheckCuda(cudaEventRecord(start), "cudaEventRecord(start)");
  for (int i = 0; i < iters; ++i) {
    LaunchAddScalarKernel(nullptr, d_in, d_tmp, 3.0f, size);
    CheckCuda(cudaGetLastError(), "timed LaunchAddScalarKernel");
    LaunchMulScalarKernel(nullptr, d_tmp, d_out, 0.5f, size);
    CheckCuda(cudaGetLastError(), "timed LaunchMulScalarKernel");
  }
  CheckCuda(cudaEventRecord(stop), "cudaEventRecord(stop)");
  CheckCuda(cudaEventSynchronize(stop), "cudaEventSynchronize(stop)");

  float elapsed_ms = 0.0f;
  CheckCuda(cudaEventElapsedTime(&elapsed_ms, start, stop), "cudaEventElapsedTime");

  std::vector<float> host_out(size, 0.0f);
  CheckCuda(cudaMemcpy(host_out.data(), d_out, sizeof(float) * size, cudaMemcpyDeviceToHost), "cudaMemcpy D2H");
  ValidateOutput(host_out, (1.25f + 3.0f) * 0.5f);

  const double total_ops = static_cast<double>(size) * 2.0 * static_cast<double>(iters);
  const double total_seconds = static_cast<double>(elapsed_ms) / 1000.0;
  const double ops_per_sec = total_ops / total_seconds;

  const double bytes_per_elem = sizeof(float) * 3.0;  // one read + one write per op, plus intermediate read/write pair.
  const double total_bytes = bytes_per_elem * static_cast<double>(size) * 2.0 * static_cast<double>(iters);
  const double gb_per_sec = total_bytes / total_seconds / 1e9;

  std::cout << "device_id=" << device_id << "\n";
  std::cout << "device_name=" << prop.name << "\n";
  std::cout << "compute_capability=" << prop.major << "." << prop.minor << "\n";
  std::cout << "global_memory_mb=" << (prop.totalGlobalMem / (1024 * 1024)) << "\n";
  std::cout << "cuda_runtime_version=" << runtime_version << "\n";
  std::cout << "cuda_driver_version=" << driver_version << "\n";
  std::cout << "elements=" << size << "\n";
  std::cout << "warmup_iterations=" << warmup << "\n";
  std::cout << "timed_iterations=" << iters << "\n";
  std::cout << std::fixed << std::setprecision(3);
  std::cout << "elapsed_ms_total=" << elapsed_ms << "\n";
  std::cout << "elapsed_ms_per_iter=" << (elapsed_ms / static_cast<float>(iters)) << "\n";
  std::cout << "effective_ops_per_sec=" << static_cast<long long>(ops_per_sec) << "\n";
  std::cout << "effective_bandwidth_gb_s=" << gb_per_sec << "\n";
  std::cout << "validation=passed\n";

  CheckCuda(cudaEventDestroy(start), "cudaEventDestroy(start)");
  CheckCuda(cudaEventDestroy(stop), "cudaEventDestroy(stop)");
  CheckCuda(cudaFree(d_in), "cudaFree(d_in)");
  CheckCuda(cudaFree(d_tmp), "cudaFree(d_tmp)");
  CheckCuda(cudaFree(d_out), "cudaFree(d_out)");
  return 0;
}
