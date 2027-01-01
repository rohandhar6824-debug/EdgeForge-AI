// Portable accuracy probe for the kernel embedded in portable-w8.patch.
// The caller supplies exactly K input elements, N*K weights and N*(K/block)
// metadata entries. This probe has no ONNX Runtime dependency.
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

#include "w8_generated.h"

QV_EXPORT int qv_avx2() {
#ifdef _MSC_VER
  int regs[4] = {};
  __cpuidex(regs, 0, 0);
  if (regs[0] < 7) return 0;
  __cpuidex(regs, 1, 0);
  if ((regs[2] & (3 << 27)) != (3 << 27) || (_xgetbv(0) & 6) != 6) return 0;
  __cpuidex(regs, 7, 0);
  return (regs[1] >> 5) & 1;
#elif defined(_WIN32)
  unsigned a = 0, b = 0, c = 0, d = 0;
  if (__get_cpuid_max(0, nullptr) < 7) return 0;
  __cpuid_count(1, 0, a, b, c, d);
  if ((c & (3u << 27)) != (3u << 27)) return 0;
  unsigned lo, hi;
  __asm__ volatile ("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
  if ((lo & 6u) != 6u) return 0;
  __cpuid_count(7, 0, a, b, c, d);
  return (b >> 5) & 1;
#else
  return __builtin_cpu_supports("avx2") ? 1 : 0;
#endif
}

QV_EXPORT int qv_run(const float* x, const uint8_t* weights, const float* scales,
                     const uint8_t* offsets, const float* bias, float* y,
                     size_t k, size_t n, size_t block) {
  if (!x || !weights || !scales || !y || !n || !k || n % 4 || k > SIZE_MAX / n ||
      block < 16 || block > 256 || (block & (block - 1)) || k % block) return 1;
  if (!qv_avx2()) return 2;
  const size_t count = k / block;
  for (size_t c = 0; c < n; c += 4) {
    W8GemvFour(x, weights + c*k, scales + c*count, offsets ? offsets + c*count : nullptr,
               bias ? bias + c : nullptr, y + c, k, block);
  }
  return 0;
}
