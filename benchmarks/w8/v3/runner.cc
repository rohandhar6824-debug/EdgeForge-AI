// Thin, CPU-only binding for the standard ONNX Runtime C API.
// The caller supplies all dense tensor buffers. Only OrtApi::Run is timed.
#include <dlfcn.h>

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "onnxruntime_c_api.h"

namespace {
struct Buffer {
  const char* name;
  void* data;
  size_t bytes;
  const int64_t* shape;
  size_t rank;
  int type;
};
thread_local std::string error;

struct Model {
  const OrtApi* api = nullptr;
  const OrtApiBase* base = nullptr;
  OrtEnv* env = nullptr;
  OrtSession* session = nullptr;
  OrtSessionOptions* opts = nullptr;
  OrtMemoryInfo* cpu = nullptr;

  ~Model() {
    if (session) api->ReleaseSession(session);
    if (opts) api->ReleaseSessionOptions(opts);
    if (cpu) api->ReleaseMemoryInfo(cpu);
    if (env) api->ReleaseEnv(env);
  }

  void check(OrtStatus* s) const {
    if (s) {
      std::string reason = api->GetErrorMessage(s);
      api->ReleaseStatus(s);
      throw std::runtime_error(reason);
    }
  }

  void open(const char* file, const char* path, int threads) {
    // Each worker process uses exactly one runtime, loaded until process exit.
    void* lib = dlopen(file, RTLD_NOW | RTLD_LOCAL);
    if (!lib) throw std::runtime_error(dlerror());
    auto get =
        reinterpret_cast<decltype(&OrtGetApiBase)>(dlsym(lib, "OrtGetApiBase"));
    if (!get) throw std::runtime_error("Missing OrtGetApiBase");
    base = get();
    api = base->GetApi(ORT_API_VERSION);
    if (!api) throw std::runtime_error("Incompatible ORT C API");
    const bool trace = std::getenv("QV_TRACE") != nullptr;
    check(api->CreateEnv(
        trace ? ORT_LOGGING_LEVEL_INFO : ORT_LOGGING_LEVEL_WARNING,
        "Quantivraxis AI", &env));
    check(api->DisableTelemetryEvents(env));
    check(api->CreateSessionOptions(&opts));
    if (trace)
      check(api->SetSessionLogSeverityLevel(opts, ORT_LOGGING_LEVEL_INFO));
    check(api->SetIntraOpNumThreads(opts, threads));
    check(api->SetInterOpNumThreads(opts, 1));
    check(api->SetSessionGraphOptimizationLevel(opts, ORT_ENABLE_ALL));
    check(api->AddSessionConfigEntry(opts, "session.intra_op.allow_spinning",
                                     "0"));
    check(api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &cpu));
    check(api->CreateSession(env, path, opts, &session));
  }
};

struct Tensors {
  Model& model;
  std::vector<const char*> names;
  std::vector<OrtValue*> values;
  explicit Tensors(Model& m) : model(m) {}
  ~Tensors() {
    for (auto* v : values)
      if (v) model.api->ReleaseValue(v);
  }
  void wrap(const Buffer* buffers, size_t n) {
    names.resize(n);
    values.resize(n);
    for (size_t i = 0; i < n; ++i) {
      const auto& b = buffers[i];
      names[i] = b.name;
      model.check(model.api->CreateTensorWithDataAsOrtValue(
          model.cpu, b.data, b.bytes, b.shape, b.rank,
          static_cast<ONNXTensorElementDataType>(b.type), &values[i]));
    }
  }
};
}  // namespace

extern "C" {
const char* ef_error() { return error.c_str(); }
const char* ef_version(Model* m) { return m->base->GetVersionString(); }
const char* ef_info(Model* m) { return m->api->GetBuildInfoString(); }
void ef_close(Model* m) { delete m; }

Model* ef_open(const char* library, const char* path, int threads) {
  try {
    auto m = std::make_unique<Model>();
    m->open(library, path, threads);
    return m.release();
  } catch (const std::exception& e) {
    error = e.what();
    return nullptr;
  }
}

int64_t ef_run(Model* m, const Buffer* feed, size_t ni, const Buffer* fetch,
               size_t no) {
  try {
    Tensors inputs(*m), outputs(*m);
    inputs.wrap(feed, ni);
    outputs.wrap(fetch, no);
    const auto start = std::chrono::steady_clock::now();
    auto* status = m->api->Run(m->session, nullptr, inputs.names.data(),
                               inputs.values.data(), ni, outputs.names.data(),
                               no, outputs.values.data());
    const auto stop = std::chrono::steady_clock::now();
    m->check(status);
    for (size_t i = 0; i < no; ++i) {
      const void* data = nullptr;
      m->check(m->api->GetTensorData(outputs.values[i], &data));
      if (data != fetch[i].data)
        throw std::runtime_error("Output buffer was replaced");
    }
    return std::chrono::duration_cast<std::chrono::nanoseconds>(stop - start)
        .count();
  } catch (const std::exception& e) {
    error = e.what();
    return -1;
  }
}
}
