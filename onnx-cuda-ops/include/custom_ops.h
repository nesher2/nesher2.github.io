#pragma once

#include "kernels.h"
#include <onnxruntime/core/session/onnxruntime_cxx_api.h>

#include <string>
#include <vector>


struct AddScalarKernel {
  explicit AddScalarKernel(const OrtApi& api, const OrtKernelInfo* info);
  void Compute(OrtKernelContext* context);

  float scalar_ = 1.0f;
};

struct MulScalarKernel {
  explicit MulScalarKernel(const OrtApi& api, const OrtKernelInfo* info);
  void Compute(OrtKernelContext* context);

  float scalar_ = 2.0f;
};

struct AddScalarCustomOp : Ort::CustomOpBase<AddScalarCustomOp, AddScalarKernel> {
  void* CreateKernel(const OrtApi& api, const OrtKernelInfo* info) const;
  const char* GetName() const;
  const char* GetExecutionProviderType() const;
  size_t GetInputTypeCount() const;
  ONNXTensorElementDataType GetInputType(size_t index) const;
  size_t GetOutputTypeCount() const;
  ONNXTensorElementDataType GetOutputType(size_t index) const;
};

struct MulScalarCustomOp : Ort::CustomOpBase<MulScalarCustomOp, MulScalarKernel> {
  void* CreateKernel(const OrtApi& api, const OrtKernelInfo* info) const;
  const char* GetName() const;
  const char* GetExecutionProviderType() const;
  size_t GetInputTypeCount() const;
  ONNXTensorElementDataType GetInputType(size_t index) const;
  size_t GetOutputTypeCount() const;
  ONNXTensorElementDataType GetOutputType(size_t index) const;
};

std::vector<const OrtCustomOp*> GetCudaCustomOps();

extern "C" OrtStatus* ORT_API_CALL RegisterCustomOps(OrtSessionOptions* options, const OrtApiBase* api_base);
