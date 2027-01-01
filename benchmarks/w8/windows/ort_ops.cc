// Experimental ONNX Runtime CPU adapter for the symmetric block-32 issue fixture.
// Include the identical AVX2 microkernel and the same OS/CPU gate as the probe.
#include "probe.cc"
#include <new>
#include <cstring>
#include "onnxruntime_c_api.h"

namespace {
// Request the API of the reporter's wheel. Only calls available by 1.31 are used.
constexpr uint32_t kApi = 31;
struct Kernel {
  const OrtApi* api;
  bool gemv;
};
struct Task {
  const float* x;
  const uint8_t* weights;
  const float* scales;
  float* output;
  size_t k;
};

#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4752)
__declspec(noinline)
#else
__attribute__((target("avx2"), noinline))
#endif
void ExpandFour(const uint8_t* w, const float* scales, float* y, size_t k) {
  for (size_t i = 0; i < k * 4; i += 32) {
    const auto scale = _mm256_set1_ps(scales[i / 32]);
    for (size_t j = i; j < i + 32; j += 8) {
      const auto bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(w + j));
      const auto values = _mm256_sub_epi32(_mm256_cvtepu8_epi32(bytes), _mm256_set1_epi32(128));
      _mm256_storeu_ps(y + j, _mm256_mul_ps(_mm256_cvtepi32_ps(values), scale));
    }
  }
}
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

void run_group(void* raw, size_t group) {
  const Task& t = *static_cast<const Task*>(raw);
  size_t offset = group * 4 * t.k;
  if (t.x) {
    W8GemvFour(t.x, t.weights + offset, t.scales + offset / 32, nullptr, nullptr,
               t.output + 4 * group, t.k, 32);
  } else {
    ExpandFour(t.weights + offset, t.scales + offset / 32, t.output + offset, t.k);
  }
}
#define TRY_ORT(expr) do { if (OrtStatus* error = (expr)) return error; } while (0)
ONNXTensorElementDataType type_for(const OrtCustomOp*, size_t i) {
  return i == 1 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8 : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
}
OrtStatus* create(const OrtCustomOp* op, const OrtApi* api, const OrtKernelInfo*, void** out) noexcept {
  if (!qv_avx2()) return api->CreateStatus(ORT_FAIL, "AVX2 with OS support required");
  *out = new (std::nothrow) Kernel{api, std::strcmp(op->GetName(op), "W8Gemv") == 0};
  return *out ? nullptr : api->CreateStatus(ORT_FAIL, "kernel allocation failed");
}

OrtStatus* compute(void* state, OrtKernelContext* ctx) noexcept {
  const auto& kernel = *static_cast<Kernel*>(state);
  const OrtApi* api = kernel.api;
  const void* data[3]{};
  const int64_t* d[3]{};
  size_t rank[3]{};
  for (size_t i = 0; i < 3; ++i) {
    const OrtValue* x = nullptr;
    ONNXTensorElementDataType type;
    TRY_ORT(api->KernelContext_GetInput(ctx, i, &x));
    if (!x) return api->CreateStatus(ORT_INVALID_ARGUMENT, "missing W8 input");
    TRY_ORT(api->GetTensorElementTypeAndShapeDataReference(x, &type, &d[i], &rank[i]));
    if (type != type_for(nullptr, i) || rank[i] != (i == 0 ? 2u : i == 1 ? 3u : 1u))
      return api->CreateStatus(ORT_INVALID_ARGUMENT, "invalid W8 type or rank");
    TRY_ORT(api->GetTensorData(x, &data[i]));
  }
  const int64_t n = d[1][0], groups = d[1][1];
  if (d[1][2] != 32 || n < 4 || n > 65536 || n % 4 || groups < 1 || groups > 2048 ||
      n * groups > 131072 || d[0][1] != groups * 32 || d[0][0] < 1 ||
      (kernel.gemv && d[0][0] != 1) || d[2][0] != n * groups)
    return api->CreateStatus(ORT_INVALID_ARGUMENT, "expected full symmetric W8 blocks within 16 MiB");
  const int64_t shape[] = {kernel.gemv ? 1 : n, kernel.gemv ? n : groups * 32};
  OrtValue* output = nullptr;
  void* dst = nullptr;
  TRY_ORT(api->KernelContext_GetOutput(ctx, 0, shape, 2, &output));
  TRY_ORT(api->GetTensorMutableData(output, &dst));
  Task task{kernel.gemv ? static_cast<const float*>(data[0]) : nullptr,
            static_cast<const uint8_t*>(data[1]), static_cast<const float*>(data[2]),
            static_cast<float*>(dst), static_cast<size_t>(groups * 32)};
  return api->KernelContext_ParallelFor(ctx, run_group, static_cast<size_t>(n / 4), 0, &task);
}

OrtCustomOp make_op(bool gemv) {
  OrtCustomOp op{};
  op.version = kApi;
  if (gemv) op.GetName = [](const OrtCustomOp*) { return "W8Gemv"; };
  else op.GetName = [](const OrtCustomOp*) { return "W8Expand"; };
  op.GetExecutionProviderType = [](const OrtCustomOp*) { return "CPUExecutionProvider"; };
  op.GetInputTypeCount = [](const OrtCustomOp*) -> size_t { return 3; };
  op.GetOutputTypeCount = [](const OrtCustomOp*) -> size_t { return 1; };
  op.GetInputType = op.GetOutputType = type_for;
  op.GetInputCharacteristic =
      op.GetOutputCharacteristic = [](const OrtCustomOp*, size_t) { return INPUT_OUTPUT_REQUIRED; };
  op.GetInputMemoryType = [](const OrtCustomOp*, size_t) { return OrtMemTypeDefault; };
  op.GetVariadicInputMinArity = op.GetVariadicOutputMinArity = [](const OrtCustomOp*) { return 1; };
  op.GetVariadicInputHomogeneity = op.GetVariadicOutputHomogeneity = op.GetVariadicInputMinArity;
  op.GetStartVersion = op.GetEndVersion = [](const OrtCustomOp*) { return 1; };
  op.CreateKernelV2 = create;
  op.KernelComputeV2 = compute;
  op.KernelDestroy = [](void* s) { delete static_cast<Kernel*>(s); };
  return op;
}
struct Domain {
  const OrtApi* api;
  OrtCustomOp gemv = make_op(true), expand = make_op(false);
  OrtCustomOpDomain* domain = nullptr;
  bool ready = false;
  explicit Domain(const OrtApi* a) : api(a) {
    OrtStatus* e = api->CreateCustomOpDomain("ai.quantivraxis", &domain);
    if (!e) e = api->CustomOpDomain_Add(domain, &gemv);
    if (!e) e = api->CustomOpDomain_Add(domain, &expand);
    if (e)
      api->ReleaseStatus(e);
    else
      ready = true;
  }
  ~Domain() {
    if (domain) api->ReleaseCustomOpDomain(domain);
  }
};
}  // namespace

QV_EXPORT OrtStatus* ORT_API_CALL RegisterCustomOps(OrtSessionOptions* opts, const OrtApiBase* base) {
  const auto* api = base->GetApi(kApi);
  if (!api) return base->GetApi(1)->CreateStatus(ORT_FAIL, "requires ONNX Runtime API 31");
  static Domain state(api);
  if (!state.ready || state.api != api)
    return api->CreateStatus(ORT_FAIL, "cannot register benchmark operator");
  return api->AddCustomOpDomain(opts, state.domain);
}
