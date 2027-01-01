// Compile-only x64 Windows ABI check of the extracted tile code.
// The real MLAS function body is part of the ONNX Runtime build.
#include <stdint.h>
#include <stddef.h>
#include <immintrin.h>
#define MLAS_SGEMM_STRIDEN 128
#define MLAS_SGEMM_STRIDEK 128
extern void MlasSgemmKernelLoop(const float*,const float*,float*,size_t,size_t,size_t,size_t,size_t,float,bool);
#include "extracted.h"
