// Quantivraxis AI. CPU custom ops for the two-part MatMulNBits graph.
// Both kernels keep the original float32 arithmetic and leading-axis layout.
#include "onnxruntime_c_api.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <new>
#if defined(__x86_64__) && !defined(QUANTIVRAXIS_SCALAR)
#include <immintrin.h>
#define EDGE_AVX 1
#endif

namespace {
using Split = void (*)(const float*, float*, size_t, size_t);

[[maybe_unused]] void split_scalar(const float* x, float* y, size_t n, size_t b) {
  for (size_t i = 0; i < n; i += b) {
    float peak = 0;
    for (size_t j = i; j < i + b; ++j) peak = std::max(peak, std::fabs(x[j]));
    const float raw = peak / 127.f;
    const float step = raw > 0 ? raw : 1.f;
    for (size_t j = i; j < i + b; ++j) {
      const float hi = std::nearbyint(x[j] / step) * step;
      y[j] = hi;
      y[n+j] = x[j] - hi;
    }
  }
}

#ifdef EDGE_AVX
// Block sizes 32 and 128 have no vector tail. Use unaligned loads for ORT views.
__attribute__((target("avx2")))
void split_avx2(const float* x, float* y, size_t n, size_t b) {
  const __m256 sign = _mm256_set1_ps(-0.f);
  for (size_t i = 0; i < n; i += b) {
    __m256 a = _mm256_setzero_ps(), c = a;
    for (size_t j = i; j < i + b; j += 16) {
      a = _mm256_max_ps(a, _mm256_andnot_ps(sign, _mm256_loadu_ps(x+j)));
      c = _mm256_max_ps(c, _mm256_andnot_ps(sign, _mm256_loadu_ps(x+j+8)));
    }
    a = _mm256_max_ps(a, c);
    __m128 m = _mm_max_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
    m = _mm_max_ps(m, _mm_movehl_ps(m,m));
    m = _mm_max_ss(m, _mm_shuffle_ps(m,m,0x55));
    float raw = _mm_cvtss_f32(m) / 127.f;
    const __m256 step = _mm256_set1_ps(raw > 0 ? raw : 1.f);
    for (size_t j = i; j < i + b; j += 8) {
      const __m256 v = _mm256_loadu_ps(x+j);
      const __m256 r = _mm256_div_ps(v, step);
      const __m256 q = _mm256_round_ps(r, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
      const __m256 hi = _mm256_mul_ps(q, step);
      _mm256_storeu_ps(y+j, hi);
      _mm256_storeu_ps(y+n+j, _mm256_sub_ps(v, hi));
    }
  }
}
#endif

Split implementation() {
#ifdef EDGE_AVX
  if (__builtin_cpu_supports("avx2")) return split_avx2;
#endif
  return split_scalar;
}

struct Kernel {
  const OrtApi* api;
  size_t block;  // zero denotes the join operation
  Split split;
};
#define TRY_ORT(expr) do { if (OrtStatus* error = (expr)) return error; } while (0)

template<bool Pack>
OrtStatus* create(const OrtCustomOp*, const OrtApi* api, const OrtKernelInfo* info,
                  void** out) noexcept {
  int64_t block = 0;
  if (Pack) {
    TRY_ORT(api->KernelInfoGetAttribute_int64(info, "block", &block));
    if (block != 32 && block != 128)
      return api->CreateStatus(ORT_INVALID_ARGUMENT, "expected a 32 or 128 value block");
  }
  *out = new (std::nothrow) Kernel{api, static_cast<size_t>(block), implementation()};
  return *out ? nullptr : api->CreateStatus(ORT_FAIL, "kernel allocation failed");
}

OrtStatus* compute(void* state, OrtKernelContext* ctx) noexcept {
  const Kernel& k = *static_cast<Kernel*>(state);
  const OrtApi* api = k.api;
  const OrtValue* input = nullptr;
  TRY_ORT(api->KernelContext_GetInput(ctx, 0, &input));
  const int64_t* dims = nullptr;
  ONNXTensorElementDataType type;
  size_t rank = 0;
  TRY_ORT(api->GetTensorElementTypeAndShapeDataReference(input, &type, &dims, &rank));
  if (type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || rank < 2 || rank > 3)
    return api->CreateStatus(ORT_INVALID_ARGUMENT, "expected rank 2 or 3 float32");
  int64_t shape[3] = {};
  size_t n = 1;
  constexpr size_t max_count = std::numeric_limits<size_t>::max() / (2 * sizeof(float));
  for (size_t d = 0; d < rank; ++d) {
    if (dims[d] <= 0 || static_cast<uint64_t>(dims[d]) > max_count / n)
      return api->CreateStatus(ORT_INVALID_ARGUMENT, "invalid or oversized shape");
    shape[d] = dims[d];
    n *= static_cast<size_t>(dims[d]);
  }
  if (k.block) {
    if (shape[rank-1] % k.block)
      return api->CreateStatus(ORT_INVALID_ARGUMENT, "incomplete feature block");
    shape[0] *= 2;
  } else {
    if (shape[0] % 2)
      return api->CreateStatus(ORT_INVALID_ARGUMENT, "expected even packed dimension");
    shape[0] /= 2;
  }
  OrtValue* output = nullptr;
  TRY_ORT(api->KernelContext_GetOutput(ctx, 0, shape, rank, &output));
  const void* from = nullptr;
  void* to = nullptr;
  TRY_ORT(api->GetTensorData(input, &from));
  TRY_ORT(api->GetTensorMutableData(output, &to));
  const auto* x = static_cast<const float*>(from);
  auto* y = static_cast<float*>(to);
  if (k.block) k.split(x, y, n, k.block);
  else for (size_t i = 0; i < n/2; ++i) y[i] = x[i] + x[n/2+i];
  return nullptr;
}

template<bool Pack>
OrtCustomOp make_op() {
  OrtCustomOp op{};
  op.version = ORT_API_VERSION;
  op.GetName = [](const OrtCustomOp*) { return Pack ? "PackParts" : "SumParts"; };
  op.GetExecutionProviderType = [](const OrtCustomOp*) { return "CPUExecutionProvider"; };
  op.GetInputTypeCount = op.GetOutputTypeCount = [](const OrtCustomOp*) -> size_t { return 1; };
  op.GetInputType = op.GetOutputType = [](const OrtCustomOp*, size_t) {
    return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  };
  op.GetInputCharacteristic = op.GetOutputCharacteristic = [](const OrtCustomOp*, size_t) {
    return INPUT_OUTPUT_REQUIRED;
  };
  op.GetInputMemoryType = [](const OrtCustomOp*, size_t) { return OrtMemTypeDefault; };
  op.GetVariadicInputMinArity = op.GetVariadicOutputMinArity = [](const OrtCustomOp*) {return 1;};
  op.GetVariadicInputHomogeneity = op.GetVariadicOutputHomogeneity = op.GetVariadicInputMinArity;
  op.GetStartVersion = op.GetEndVersion = [](const OrtCustomOp*) {return 1;};
  op.CreateKernelV2 = create<Pack>;
  op.KernelComputeV2 = compute;
  op.KernelDestroy = [](void* s) {delete static_cast<Kernel*>(s);};
  return op;
}

// One immutable domain, initialized once and kept alive for all its sessions.
struct Domain {
  const OrtApi* api;
  OrtCustomOp pack = make_op<true>(), sum = make_op<false>();
  OrtCustomOpDomain* domain = nullptr;
  bool built = false;
  explicit Domain(const OrtApi* a) : api(a) {
    OrtStatus* e = api->CreateCustomOpDomain("ai.quantivraxis", &domain);
    if (!e) e = api->CustomOpDomain_Add(domain, &pack);
    if (!e) e = api->CustomOpDomain_Add(domain, &sum);
    if (e) api->ReleaseStatus(e);
    else built = true;
  }
  ~Domain() {if (domain) api->ReleaseCustomOpDomain(domain);}
};
}  // namespace

extern "C" const char* QuantivraxisBackend() {
  return implementation() == split_scalar ? "scalar" : "avx2";
}
extern "C" OrtStatus* ORT_API_CALL RegisterCustomOps(OrtSessionOptions* opts,
                                                      const OrtApiBase* base) {
  const auto* api = base->GetApi(ORT_API_VERSION);
  if (!api) return base->GetApi(1)->CreateStatus(ORT_FAIL,"requires ONNX Runtime API 32");
  static Domain state(api);
  if (!state.built || state.api != api)
    return api->CreateStatus(ORT_FAIL,"cannot register Quantivraxis operators");
  return api->AddCustomOpDomain(opts, state.domain);
}
