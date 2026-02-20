#include "custom_ops.h"

#include <stdexcept>

namespace {
AddScalarCustomOp g_add_scalar_op;
MulScalarCustomOp g_mul_scalar_op;

float ReadScalarAttribute(const OrtApi& api, const OrtKernelInfo* info, const char* name, float fallback) {
  float value = fallback;
  auto* status = api.KernelInfoGetAttribute_float(info, name, &value);
  if (status != nullptr) {
    api.ReleaseStatus(status);
    value = fallback;
  }
  return value;
}

int64_t GetNumElements(const OrtApi& api, const OrtValue* value) {
  OrtTensorTypeAndShapeInfo* shape_info = nullptr;
  Ort::ThrowOnError(api.GetTensorTypeAndShape(value, &shape_info));

  size_t dim_count = 0;
  Ort::ThrowOnError(api.GetDimensionsCount(shape_info, &dim_count));

  std::vector<int64_t> dims(dim_count, 0);
  Ort::ThrowOnError(api.GetDimensions(shape_info, dims.data(), dim_count));

  int64_t total = 1;
  for (const auto dim : dims) {
    total *= dim;
  }

  api.ReleaseTensorTypeAndShapeInfo(shape_info);
  return total;
}

std::vector<int64_t> GetShape(const OrtApi& api, const OrtValue* value) {
  OrtTensorTypeAndShapeInfo* shape_info = nullptr;
  Ort::ThrowOnError(api.GetTensorTypeAndShape(value, &shape_info));

  size_t dim_count = 0;
  Ort::ThrowOnError(api.GetDimensionsCount(shape_info, &dim_count));

  std::vector<int64_t> dims(dim_count, 0);
  Ort::ThrowOnError(api.GetDimensions(shape_info, dims.data(), dim_count));

  api.ReleaseTensorTypeAndShapeInfo(shape_info);
  return dims;
}

cudaStream_t GetCudaStream(const OrtApi& api, OrtKernelContext* context) {
  void* stream = nullptr;
  Ort::ThrowOnError(api.KernelContext_GetGPUComputeStream(context, &stream));
  return reinterpret_cast<cudaStream_t>(stream);
}
}  // namespace

AddScalarKernel::AddScalarKernel(const OrtApi& api, const OrtKernelInfo* info)
    : scalar_(ReadScalarAttribute(api, info, "scalar", 1.0f)) {}

void AddScalarKernel::Compute(OrtKernelContext* context) {
  const OrtApi& api = Ort::GetApi();
  const OrtValue* input = api.KernelContext_GetInput(context, 0);

  auto dims = GetShape(api, input);
  OrtValue* output = api.KernelContext_GetOutput(context, 0, dims.data(), dims.size());

  const float* input_data = nullptr;
  float* output_data = nullptr;
  Ort::ThrowOnError(api.GetTensorMutableData(const_cast<OrtValue*>(input), reinterpret_cast<void**>(const_cast<float**>(&input_data))));
  Ort::ThrowOnError(api.GetTensorMutableData(output, reinterpret_cast<void**>(&output_data)));

  const int64_t size = GetNumElements(api, input);
  auto stream = GetCudaStream(api, context);
  LaunchAddScalarKernel(stream, input_data, output_data, scalar_, size);
}

MulScalarKernel::MulScalarKernel(const OrtApi& api, const OrtKernelInfo* info)
    : scalar_(ReadScalarAttribute(api, info, "scalar", 2.0f)) {}

void MulScalarKernel::Compute(OrtKernelContext* context) {
  const OrtApi& api = Ort::GetApi();
  const OrtValue* input = api.KernelContext_GetInput(context, 0);

  auto dims = GetShape(api, input);
  OrtValue* output = api.KernelContext_GetOutput(context, 0, dims.data(), dims.size());

  const float* input_data = nullptr;
  float* output_data = nullptr;
  Ort::ThrowOnError(api.GetTensorMutableData(const_cast<OrtValue*>(input), reinterpret_cast<void**>(const_cast<float**>(&input_data))));
  Ort::ThrowOnError(api.GetTensorMutableData(output, reinterpret_cast<void**>(&output_data)));

  const int64_t size = GetNumElements(api, input);
  auto stream = GetCudaStream(api, context);
  LaunchMulScalarKernel(stream, input_data, output_data, scalar_, size);
}

void* AddScalarCustomOp::CreateKernel(const OrtApi& api, const OrtKernelInfo* info) const { return new AddScalarKernel(api, info); }
const char* AddScalarCustomOp::GetName() const { return "AddScalar"; }
const char* AddScalarCustomOp::GetExecutionProviderType() const { return "CUDAExecutionProvider"; }
size_t AddScalarCustomOp::GetInputTypeCount() const { return 1; }
ONNXTensorElementDataType AddScalarCustomOp::GetInputType(size_t) const { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; }
size_t AddScalarCustomOp::GetOutputTypeCount() const { return 1; }
ONNXTensorElementDataType AddScalarCustomOp::GetOutputType(size_t) const { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; }

void* MulScalarCustomOp::CreateKernel(const OrtApi& api, const OrtKernelInfo* info) const { return new MulScalarKernel(api, info); }
const char* MulScalarCustomOp::GetName() const { return "MulScalar"; }
const char* MulScalarCustomOp::GetExecutionProviderType() const { return "CUDAExecutionProvider"; }
size_t MulScalarCustomOp::GetInputTypeCount() const { return 1; }
ONNXTensorElementDataType MulScalarCustomOp::GetInputType(size_t) const { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; }
size_t MulScalarCustomOp::GetOutputTypeCount() const { return 1; }
ONNXTensorElementDataType MulScalarCustomOp::GetOutputType(size_t) const { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; }

std::vector<const OrtCustomOp*> GetCudaCustomOps() {
  return {
      reinterpret_cast<const OrtCustomOp*>(&g_add_scalar_op),
      reinterpret_cast<const OrtCustomOp*>(&g_mul_scalar_op),
  };
}

OrtStatus* ORT_API_CALL RegisterCustomOps(OrtSessionOptions* options, const OrtApiBase* api_base) {
  Ort::InitApi(api_base->GetApi(ORT_API_VERSION));

  static Ort::CustomOpDomain domain{"cuda.simple"};
  static bool initialized = false;
  if (!initialized) {
    domain.Add(&g_add_scalar_op);
    domain.Add(&g_mul_scalar_op);
    initialized = true;
  }

  Ort::UnownedSessionOptions session_options{options};
  session_options.Add(domain);
  return nullptr;
}
