#pragma once

#include <cstddef>
#include <cstdint>
#include <dlfcn.h>
#include <string>

// Minimal ABI-stable LiteRT v2.4.1 C API bindings loaded dynamically via dlopen("libLiteRt.so").
// Struct layouts and enum values match official google-ai-edge/LiteRT v2.4.1 C headers exactly,
// verified by static_asserts below.

namespace voidinput {
namespace litert {

// Opaque handle types (pointer-sized, matching LITERT_DEFINE_HANDLE).
struct LiteRtEnvironmentT;
using LiteRtEnvironment = LiteRtEnvironmentT*;
struct LiteRtModelT;
using LiteRtModel = LiteRtModelT*;
struct LiteRtSignatureT;
using LiteRtSignature = LiteRtSignatureT*;
struct LiteRtTensorT;
using LiteRtTensor = LiteRtTensorT*;
struct LiteRtOptionsT;
using LiteRtOptions = LiteRtOptionsT*;
struct LiteRtOpaqueOptionsT;
using LiteRtOpaqueOptions = LiteRtOpaqueOptionsT*;
struct LiteRtCompiledModelT;
using LiteRtCompiledModel = LiteRtCompiledModelT*;
struct LiteRtTensorBufferT;
using LiteRtTensorBuffer = LiteRtTensorBufferT*;
struct LiteRtTensorBufferRequirementsT;
using LiteRtTensorBufferRequirements = LiteRtTensorBufferRequirementsT*;

using LiteRtParamIndex = size_t;
using LiteRtHwAcceleratorSet = int;
using LiteRtHostMemoryDeallocator = void (*)(void*);

enum LiteRtStatus : int {
  kLiteRtStatusOk = 0,
  kLiteRtStatusErrorInvalidArgument = 1,
  kLiteRtStatusErrorMemoryAllocationFailure = 2,
  kLiteRtStatusErrorRuntimeFailure = 3,
  kLiteRtStatusErrorMissingInputTensor = 4,
  kLiteRtStatusErrorUnsupported = 5,
  kLiteRtStatusErrorNotFound = 6,
  kLiteRtStatusErrorTimeoutExpired = 7,
  kLiteRtStatusErrorWrongVersion = 8,
  kLiteRtStatusErrorUnknown = 9,
  kLiteRtStatusErrorAlreadyExists = 10,
  kLiteRtStatusErrorFailedPrecondition = 11,
  kLiteRtStatusCancelled = 100,
};

enum LiteRtHwAccelerators : int {
  kLiteRtHwAcceleratorNone = 0,
  kLiteRtHwAcceleratorCpu = 1 << 0,
  kLiteRtHwAcceleratorGpu = 1 << 1,
  kLiteRtHwAcceleratorNpu = 1 << 2,
};

enum LiteRtTensorBufferLockMode : int {
  kLiteRtTensorBufferLockModeRead = 0,
  kLiteRtTensorBufferLockModeWrite = 1,
  kLiteRtTensorBufferLockModeReadWrite = 2,
};

enum LiteRtAnyType : int {
  kLiteRtAnyTypeNone = 0,
  kLiteRtAnyTypeBool = 1,
  kLiteRtAnyTypeInt = 2,
  kLiteRtAnyTypeReal = 3,
  kLiteRtAnyTypeString = 8,
  kLiteRtAnyTypeVoidPtr = 9,
};

struct LiteRtAny {
  LiteRtAnyType type;
  union {
    bool bool_value;
    int64_t int_value;
    double real_value;
    const char* str_value;
    const void* ptr_value;
  };
};

enum LiteRtEnvOptionTag : int {
  kLiteRtEnvOptionTagCompilerPluginLibraryDir = 0,
  kLiteRtEnvOptionTagDispatchLibraryDir = 1,
  kLiteRtEnvOptionTagCompilerCacheDir = 18,
  kLiteRtEnvOptionTagRuntimeLibraryDir = 22,
  kLiteRtEnvOptionTagAutoRegisterAccelerators = 24,
  kLiteRtEnvOptionTagMinLoggerSeverity = 25,
  kLiteRtEnvOptionTagNull = 255,
};

struct LiteRtEnvOption {
  LiteRtEnvOptionTag tag;
  LiteRtAny value;
};

constexpr int kLiteRtTensorMaxRank = 8;

struct LiteRtLayout {
  unsigned int rank : 7;
  unsigned int has_strides : 1;
  int32_t dimensions[kLiteRtTensorMaxRank];
  uint32_t strides[kLiteRtTensorMaxRank];
};

enum LiteRtElementType : int {
  kLiteRtElementTypeNone = 0,
  kLiteRtElementTypeFloat32 = 1,
  kLiteRtElementTypeInt32 = 2,
  kLiteRtElementTypeUInt8 = 3,
  kLiteRtElementTypeInt64 = 4,
  kLiteRtElementTypeTfString = 5,
  kLiteRtElementTypeBool = 6,
  kLiteRtElementTypeInt16 = 7,
  kLiteRtElementTypeComplex64 = 8,
  kLiteRtElementTypeInt8 = 9,
  kLiteRtElementTypeFloat16 = 10,
  kLiteRtElementTypeFloat64 = 11,
  kLiteRtElementTypeComplex128 = 12,
  kLiteRtElementTypeUInt64 = 13,
  kLiteRtElementTypeUInt32 = 16,
  kLiteRtElementTypeUInt16 = 17,
  kLiteRtElementTypeInt4 = 18,
  kLiteRtElementTypeBFloat16 = 19,
};

enum LiteRtTensorTypeId : int {
  kLiteRtRankedTensorType = 0,
  kLiteRtUnrankedTensorType = 1,
};

struct LiteRtRankedTensorType {
  LiteRtElementType element_type;
  LiteRtLayout layout;
};

enum LiteRtTensorBufferType : int {
  kLiteRtTensorBufferTypeUnknown = 0,
  kLiteRtTensorBufferTypeHostMemory = 1,
  kLiteRtTensorBufferTypeAhwb = 2,
};

#if defined(__SIZEOF_POINTER__) && __SIZEOF_POINTER__ == 8
static_assert(sizeof(LiteRtAny) == 16, "LiteRtAny ABI size mismatch");
static_assert(sizeof(LiteRtEnvOption) == 24, "LiteRtEnvOption ABI size mismatch");
static_assert(offsetof(LiteRtEnvOption, value) == 8, "LiteRtEnvOption value offset mismatch");
static_assert(sizeof(LiteRtLayout) == 68, "LiteRtLayout ABI size mismatch");
static_assert(offsetof(LiteRtLayout, dimensions) == 4, "LiteRtLayout dimensions offset mismatch");
static_assert(offsetof(LiteRtLayout, strides) == 36, "LiteRtLayout strides offset mismatch");
static_assert(sizeof(LiteRtRankedTensorType) == 72, "LiteRtRankedTensorType ABI size mismatch");
static_assert(offsetof(LiteRtRankedTensorType, layout) == 4, "LiteRtRankedTensorType layout offset mismatch");
#endif

inline size_t ElementByteSize(LiteRtElementType t) {
  switch (t) {
    case kLiteRtElementTypeBool:
    case kLiteRtElementTypeInt8:
    case kLiteRtElementTypeUInt8:
      return 1;
    case kLiteRtElementTypeInt16:
    case kLiteRtElementTypeUInt16:
    case kLiteRtElementTypeFloat16:
    case kLiteRtElementTypeBFloat16:
      return 2;
    case kLiteRtElementTypeInt32:
    case kLiteRtElementTypeUInt32:
    case kLiteRtElementTypeFloat32:
      return 4;
    case kLiteRtElementTypeInt64:
    case kLiteRtElementTypeUInt64:
    case kLiteRtElementTypeFloat64:
      return 8;
    default:
      return 0;
  }
}

inline size_t LayoutNumElements(const LiteRtLayout& layout) {
  if (layout.rank == 0) return 1;
  size_t total = 1;
  for (unsigned int i = 0; i < layout.rank && i < kLiteRtTensorMaxRank; ++i) {
    if (layout.dimensions[i] < 0) return 0;
    total *= static_cast<size_t>(layout.dimensions[i]);
  }
  return total;
}

// Dynamically loaded LiteRT C API function table.
struct LiteRtApi {
  void* dl_handle = nullptr;

  LiteRtStatus (*CreateEnvironment)(int, const LiteRtEnvOption*, LiteRtEnvironment*) = nullptr;
  void (*DestroyEnvironment)(LiteRtEnvironment) = nullptr;

  LiteRtStatus (*CreateModelFromFile)(LiteRtEnvironment, const char*, LiteRtModel*) = nullptr;
  LiteRtStatus (*CreateModelFromBuffer)(LiteRtEnvironment, const void*, size_t, LiteRtModel*) = nullptr;
  void (*DestroyModel)(LiteRtModel) = nullptr;
  LiteRtStatus (*GetNumModelSignatures)(LiteRtModel, LiteRtParamIndex*) = nullptr;
  LiteRtStatus (*GetModelSignature)(LiteRtModel, LiteRtParamIndex, LiteRtSignature*) = nullptr;

  LiteRtStatus (*GetSignatureKey)(LiteRtSignature, const char**) = nullptr;
  LiteRtStatus (*GetNumSignatureInputs)(LiteRtSignature, LiteRtParamIndex*) = nullptr;
  LiteRtStatus (*GetSignatureInputName)(LiteRtSignature, LiteRtParamIndex, const char**) = nullptr;
  LiteRtStatus (*GetSignatureInputTensorByIndex)(LiteRtSignature, LiteRtParamIndex, LiteRtTensor*) = nullptr;
  LiteRtStatus (*GetNumSignatureOutputs)(LiteRtSignature, LiteRtParamIndex*) = nullptr;
  LiteRtStatus (*GetSignatureOutputName)(LiteRtSignature, LiteRtParamIndex, const char**) = nullptr;
  LiteRtStatus (*GetSignatureOutputTensorByIndex)(LiteRtSignature, LiteRtParamIndex, LiteRtTensor*) = nullptr;

  LiteRtStatus (*GetTensorTypeId)(LiteRtTensor, LiteRtTensorTypeId*) = nullptr;
  LiteRtStatus (*GetRankedTensorType)(LiteRtTensor, LiteRtRankedTensorType*) = nullptr;

  LiteRtStatus (*CreateOptions)(LiteRtOptions*) = nullptr;
  void (*DestroyOptions)(LiteRtOptions) = nullptr;
  LiteRtStatus (*SetOptionsHardwareAccelerators)(LiteRtOptions, LiteRtHwAcceleratorSet) = nullptr;
  LiteRtStatus (*CreateOpaqueOptions)(const char*, void*, void (*)(void*), LiteRtOpaqueOptions*) = nullptr;
  LiteRtStatus (*AddOpaqueOptions)(LiteRtOptions, LiteRtOpaqueOptions) = nullptr;
  void (*DestroyOpaqueOptions)(LiteRtOpaqueOptions) = nullptr;

  LiteRtStatus (*CreateCompiledModel)(LiteRtEnvironment, LiteRtModel, LiteRtOptions, LiteRtCompiledModel*) = nullptr;
  void (*DestroyCompiledModel)(LiteRtCompiledModel) = nullptr;
  LiteRtStatus (*GetCompiledModelInputBufferRequirements)(LiteRtCompiledModel, LiteRtParamIndex, LiteRtParamIndex, LiteRtTensorBufferRequirements*) = nullptr;
  LiteRtStatus (*GetCompiledModelOutputBufferRequirements)(LiteRtCompiledModel, LiteRtParamIndex, LiteRtParamIndex, LiteRtTensorBufferRequirements*) = nullptr;
  LiteRtStatus (*RunCompiledModel)(LiteRtCompiledModel, LiteRtParamIndex, size_t, LiteRtTensorBuffer*, size_t, LiteRtTensorBuffer*) = nullptr;
  LiteRtStatus (*SetCompiledModelCancellationFunction)(LiteRtCompiledModel, void*, bool (*)(void*)) = nullptr;
  LiteRtStatus (*CompiledModelIsFullyAccelerated)(LiteRtCompiledModel, bool*) = nullptr;
  LiteRtStatus (*CompiledModelIsNonCpuFullyAccelerated)(LiteRtCompiledModel, bool*) = nullptr;

  LiteRtStatus (*CreateManagedTensorBufferFromRequirements)(LiteRtEnvironment, const LiteRtRankedTensorType*, LiteRtTensorBufferRequirements, LiteRtTensorBuffer*) = nullptr;
  LiteRtStatus (*CreateManagedTensorBuffer)(LiteRtEnvironment, LiteRtTensorBufferType, const LiteRtRankedTensorType*, size_t, LiteRtTensorBuffer*) = nullptr;
  LiteRtStatus (*CreateTensorBufferFromHostMemory)(const LiteRtRankedTensorType*, void*, size_t, LiteRtHostMemoryDeallocator, LiteRtTensorBuffer*) = nullptr;
  void (*DestroyTensorBuffer)(LiteRtTensorBuffer) = nullptr;
  LiteRtStatus (*GetTensorBufferSize)(LiteRtTensorBuffer, size_t*) = nullptr;
  LiteRtStatus (*GetTensorBufferPackedSize)(LiteRtTensorBuffer, size_t*) = nullptr;
  LiteRtStatus (*GetTensorBufferTensorType)(LiteRtTensorBuffer, LiteRtRankedTensorType*) = nullptr;
  LiteRtStatus (*GetTensorBufferType)(LiteRtTensorBuffer, LiteRtTensorBufferType*) = nullptr;
  LiteRtStatus (*LockTensorBuffer)(LiteRtTensorBuffer, void**, LiteRtTensorBufferLockMode) = nullptr;
  LiteRtStatus (*UnlockTensorBuffer)(LiteRtTensorBuffer) = nullptr;
  LiteRtStatus (*ClearTensorBuffer)(LiteRtTensorBuffer) = nullptr;

  // Optional (present in Android libLiteRt.so, absent in some Python Linux wheels).
  const char* (*GetStatusString)(LiteRtStatus) = nullptr;

  bool Load(const char* library_path = nullptr, std::string* err_out = nullptr) {
    if (dl_handle != nullptr) return true;
    const char* target = (library_path && library_path[0] != '\0') ? library_path : "libLiteRt.so";
    dl_handle = dlopen(target, RTLD_NOW | RTLD_LOCAL);
    if (!dl_handle) {
      if (err_out) *err_out = std::string("dlopen(") + target + ") failed: " + (dlerror() ? dlerror() : "unknown");
      return false;
    }

    auto resolve = [&](auto& fn, const char* name, bool required = true) -> bool {
      void* sym = dlsym(dl_handle, name);
      if (!sym) {
        if (required && err_out) {
          *err_out = std::string("dlsym(") + name + ") failed";
        }
        return !required;
      }
      fn = reinterpret_cast<std::decay_t<decltype(fn)>>(sym);
      return true;
    };

    bool ok = true;
    ok &= resolve(CreateEnvironment, "LiteRtCreateEnvironment");
    ok &= resolve(DestroyEnvironment, "LiteRtDestroyEnvironment");
    ok &= resolve(CreateModelFromFile, "LiteRtCreateModelFromFile");
    ok &= resolve(CreateModelFromBuffer, "LiteRtCreateModelFromBuffer");
    ok &= resolve(DestroyModel, "LiteRtDestroyModel");
    ok &= resolve(GetNumModelSignatures, "LiteRtGetNumModelSignatures");
    ok &= resolve(GetModelSignature, "LiteRtGetModelSignature");
    ok &= resolve(GetSignatureKey, "LiteRtGetSignatureKey");
    ok &= resolve(GetNumSignatureInputs, "LiteRtGetNumSignatureInputs");
    ok &= resolve(GetSignatureInputName, "LiteRtGetSignatureInputName");
    ok &= resolve(GetSignatureInputTensorByIndex, "LiteRtGetSignatureInputTensorByIndex");
    ok &= resolve(GetNumSignatureOutputs, "LiteRtGetNumSignatureOutputs");
    ok &= resolve(GetSignatureOutputName, "LiteRtGetSignatureOutputName");
    ok &= resolve(GetSignatureOutputTensorByIndex, "LiteRtGetSignatureOutputTensorByIndex");
    ok &= resolve(GetTensorTypeId, "LiteRtGetTensorTypeId");
    ok &= resolve(GetRankedTensorType, "LiteRtGetRankedTensorType");
    ok &= resolve(CreateOptions, "LiteRtCreateOptions");
    ok &= resolve(DestroyOptions, "LiteRtDestroyOptions");
    ok &= resolve(SetOptionsHardwareAccelerators, "LiteRtSetOptionsHardwareAccelerators");
    ok &= resolve(CreateOpaqueOptions, "LiteRtCreateOpaqueOptions", false);
    ok &= resolve(AddOpaqueOptions, "LiteRtAddOpaqueOptions", false);
    ok &= resolve(DestroyOpaqueOptions, "LiteRtDestroyOpaqueOptions", false);
    ok &= resolve(CreateCompiledModel, "LiteRtCreateCompiledModel");
    ok &= resolve(DestroyCompiledModel, "LiteRtDestroyCompiledModel");
    ok &= resolve(GetCompiledModelInputBufferRequirements, "LiteRtGetCompiledModelInputBufferRequirements");
    ok &= resolve(GetCompiledModelOutputBufferRequirements, "LiteRtGetCompiledModelOutputBufferRequirements");
    ok &= resolve(RunCompiledModel, "LiteRtRunCompiledModel");
    ok &= resolve(SetCompiledModelCancellationFunction, "LiteRtSetCompiledModelCancellationFunction");
    ok &= resolve(CompiledModelIsFullyAccelerated, "LiteRtCompiledModelIsFullyAccelerated", false);
    ok &= resolve(CompiledModelIsNonCpuFullyAccelerated, "LiteRtCompiledModelIsNonCpuFullyAccelerated", false);
    ok &= resolve(CreateManagedTensorBufferFromRequirements, "LiteRtCreateManagedTensorBufferFromRequirements");
    ok &= resolve(CreateManagedTensorBuffer, "LiteRtCreateManagedTensorBuffer");
    ok &= resolve(CreateTensorBufferFromHostMemory, "LiteRtCreateTensorBufferFromHostMemory");
    ok &= resolve(DestroyTensorBuffer, "LiteRtDestroyTensorBuffer");
    ok &= resolve(GetTensorBufferSize, "LiteRtGetTensorBufferSize");
    ok &= resolve(GetTensorBufferPackedSize, "LiteRtGetTensorBufferPackedSize");
    ok &= resolve(GetTensorBufferTensorType, "LiteRtGetTensorBufferTensorType");
    ok &= resolve(GetTensorBufferType, "LiteRtGetTensorBufferType", false);
    ok &= resolve(LockTensorBuffer, "LiteRtLockTensorBuffer");
    ok &= resolve(UnlockTensorBuffer, "LiteRtUnlockTensorBuffer");
    ok &= resolve(ClearTensorBuffer, "LiteRtClearTensorBuffer", false);
    ok &= resolve(GetStatusString, "LiteRtGetStatusString", false);

    if (!ok) {
      dlclose(dl_handle);
      dl_handle = nullptr;
    }
    return ok;
  }

  std::string StatusString(LiteRtStatus st) const {
    if (GetStatusString) {
      const char* s = GetStatusString(st);
      if (s) return s;
    }
    return "LiteRtStatus(" + std::to_string(static_cast<int>(st)) + ")";
  }
};

}  // namespace litert
}  // namespace voidinput
