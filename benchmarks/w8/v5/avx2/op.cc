// Experimental ONNX Runtime CPU adapter for the symmetric block-32 issue fixture.
// Include the identical AVX2 microkernel and the same OS/CPU gate as the probe.
#include <cstdlib>
#include <stddef.h>
#include <stdint.h>
#include <immintrin.h>
#ifdef _MSC_VER
#include <intrin.h>
#elif defined(_WIN32)
#include <cpuid.h>
#endif

#ifdef _WIN32
#define QV_EXPORT extern "C" __declspec(dllexport)
#else
#define QV_EXPORT extern "C" __attribute__((visibility("default")))
#endif

#include "row.h"

static bool has_avx2_fma() {
#ifdef _MSC_VER
  int regs[4] = {};
  __cpuidex(regs, 0, 0);
  if (regs[0] < 7) return 0;
  __cpuidex(regs, 1, 0);
  if (!(regs[2] & (1 << 12)) || (regs[2] & (3 << 27)) != (3 << 27) || (_xgetbv(0) & 6) != 6) return 0;
  __cpuidex(regs, 7, 0);
  return (regs[1] >> 5) & 1;
#elif defined(_WIN32)
  unsigned a = 0, b = 0, c = 0, d = 0;
  if (__get_cpuid_max(0, nullptr) < 7) return 0;
  __cpuid_count(1, 0, a, b, c, d);
  if (!(c & (1u << 12)) || (c & (3u << 27)) != (3u << 27)) return 0;
  unsigned lo, hi;
  __asm__ volatile ("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
  if ((lo & 6u) != 6u) return 0;
  __cpuid_count(7, 0, a, b, c, d);
  return (b >> 5) & 1;
#else
  return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
}

// The x86 assembly references the MLAS lane mask even for full-width panels.
extern "C" {
alignas(32) extern const uint32_t MlasMaskMoveTableAvx[16] = {
    ~0u, ~0u, ~0u, ~0u, ~0u, ~0u, ~0u, ~0u, 0, 0, 0, 0, 0, 0, 0, 0};
}

extern "C" size_t MlasGemmFloatKernelFma3(const float*, const float*, float*,
                                         size_t, size_t, size_t, size_t, size_t, float, bool);
#define MLAS_SGEMM_STRIDEN 128
#define MLAS_SGEMM_STRIDEK 128
static void MlasSgemmKernelLoop(const float* a,const float* b,float* c,size_t k,
                                size_t m,size_t n,size_t lda,size_t ldc,float alpha,bool zero) {
    while (m) {
        size_t r = MlasGemmFloatKernelFma3(a,b,c,k,m,n,lda,ldc,alpha,zero);
        if (!r || r > m) std::abort();
        m -= r;
        a += r*lda;
        c += r*ldc;
    }
}

#include "extracted.h"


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
  size_t k, m, n;
};

void run_group(void* raw, size_t group) {
  const auto& t = *static_cast<const Task*>(raw);
  const size_t col = group * (t.m == 1 ? 4 : 128);
  const size_t offset = col * t.k;
  if (t.m == 1) {
    W8GemvFour<true>(t.x, t.weights + offset, t.scales + offset / 32,
                     nullptr, nullptr, t.output + col, t.k, 32);
  } else {
    MlasW8SgemmSlice(t.x, t.weights + offset, t.scales + offset / 32,
                      t.output + col, t.m, t.k, t.n);
  }
}
#define TRY_ORT(expr) do { if (OrtStatus* error = (expr)) return error; } while (0)
ONNXTensorElementDataType type_for(const OrtCustomOp*, size_t i) {
  return i == 1 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8 : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
}
OrtStatus* create(const OrtCustomOp* op, const OrtApi* api, const OrtKernelInfo*, void** out) noexcept {
  if (!has_avx2_fma()) return api->CreateStatus(ORT_FAIL, "AVX2, FMA3 and OS vector state required");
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
  const int64_t m = d[0][0];
  if (!kernel.gemv && (m < 16 || m >= n || n % 128 || groups % 4))
    return api->CreateStatus(ORT_INVALID_ARGUMENT, "expected full multi-row panels");
  const int64_t shape[] = {m, n};
  OrtValue* output = nullptr;
  void* dst = nullptr;
  TRY_ORT(api->KernelContext_GetOutput(ctx, 0, shape, 2, &output));
  TRY_ORT(api->GetTensorMutableData(output, &dst));
  Task task{static_cast<const float*>(data[0]),
            static_cast<const uint8_t*>(data[1]), static_cast<const float*>(data[2]),
            static_cast<float*>(dst), static_cast<size_t>(groups * 32),
            static_cast<size_t>(m), static_cast<size_t>(n)};
  return api->KernelContext_ParallelFor(ctx, run_group, static_cast<size_t>(n / (kernel.gemv ? 4 : 128)), 0, &task);
}

OrtCustomOp make_op(bool gemv) {
  OrtCustomOp op{};
  op.version = kApi;
  if (gemv) op.GetName = [](const OrtCustomOp*) { return "W8Gemv"; };
  else op.GetName = [](const OrtCustomOp*) { return "W8Panels"; };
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
