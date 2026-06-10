cmake_minimum_required(VERSION 3.21)
project(onnx_cuda_simple_ops LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

option(BUILD_ORT_CUSTOM_OPS "Build ONNX Runtime custom-ops shared library" ON)
option(BUILD_CUDA_SMOKE_TEST "Build CUDA-only smoke test for kernels" ON)
option(BUILD_CUDA_BENCHMARK "Build CUDA benchmark executable" ON)

include(CTest)

if(BUILD_ORT_CUSTOM_OPS)
  if(NOT DEFINED ORT_ROOT)
    message(FATAL_ERROR "Please configure with -DORT_ROOT=/path/to/onnxruntime when BUILD_ORT_CUSTOM_OPS=ON")
  endif()

  add_library(onnx_cuda_simple_ops SHARED
    src/custom_ops.cc
    src/kernels.cu
  )

  target_include_directories(onnx_cuda_simple_ops
    PRIVATE
      ${PROJECT_SOURCE_DIR}/include
      ${ORT_ROOT}/include
  )

  target_link_directories(onnx_cuda_simple_ops PRIVATE ${ORT_ROOT}/lib)
  target_link_libraries(onnx_cuda_simple_ops PRIVATE onnxruntime)
  target_compile_definitions(onnx_cuda_simple_ops PRIVATE ORT_API_MANUAL_INIT)
  set_target_properties(onnx_cuda_simple_ops PROPERTIES CUDA_SEPARABLE_COMPILATION ON)

  install(TARGETS onnx_cuda_simple_ops LIBRARY DESTINATION lib)
endif()

if(BUILD_CUDA_SMOKE_TEST)
  add_executable(cuda_kernels_smoke_test
    tests/cuda_kernels_smoke.cu
    src/kernels.cu
  )
  target_include_directories(cuda_kernels_smoke_test PRIVATE ${PROJECT_SOURCE_DIR}/include)
  set_target_properties(cuda_kernels_smoke_test PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
  add_test(NAME cuda_kernels_smoke_test COMMAND cuda_kernels_smoke_test)
endif()

if(BUILD_CUDA_BENCHMARK)
  add_executable(cuda_kernels_benchmark
    tests/cuda_kernels_benchmark.cu
    src/kernels.cu
  )
  target_include_directories(cuda_kernels_benchmark PRIVATE ${PROJECT_SOURCE_DIR}/include)
  set_target_properties(cuda_kernels_benchmark PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
  add_test(NAME cuda_kernels_benchmark_quick COMMAND cuda_kernels_benchmark)
  set_tests_properties(cuda_kernels_benchmark_quick PROPERTIES
    ENVIRONMENT "CUDA_BENCH_SIZE=1048576;CUDA_BENCH_WARMUP=3;CUDA_BENCH_ITERS=10"
  )
endif()
