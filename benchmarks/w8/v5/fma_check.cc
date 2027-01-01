// Validation only. Link to the pinned MLAS x86_64/SgemmKernelFma3.S object.
// The scalar oracle packs weights independently, in the order the MLAS kernel reads.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>
#include <immintrin.h>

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
        if (!r || r > m) throw std::runtime_error("bad FMA3 row count");
        m -= r;
        a += r*lda;
        c += r*ldc;
    }
}

#include "extracted.h"

int main() {
    if (!__builtin_cpu_supports("fma") || !__builtin_cpu_supports("avx2")) return 2;
    std::mt19937 random(34150);
    size_t count = 0, panels = 0, values = 0;
    for (const auto k : {128, 256, 384, 768, 3072}) {
        constexpr int n = 128;
        std::vector<uint8_t> b(n*k);
        std::vector<float> scale(n*k/32);
        for (auto& v : b) v = static_cast<uint8_t>(random());
        for (auto& v : scale) v = (static_cast<int>(random()%1023)-511) * 0.000093f;
        for (const auto m : {16,17,31,63,127,197}) {
            std::vector<float> a(m*k);
            for (auto& v : a) v = (static_cast<int>(random()%4096)-2048) / 2197.0f;
            const int ldc = n+16;
            std::vector<float> actual(m*ldc, -8001.0f), ref(actual);
            MlasW8SgemmSlice(a.data(), b.data(), scale.data(), actual.data(), m, k, ldc);
            for (int start=0; start<k; start+=128) {
                alignas(64) float p[128*128], got[128*128];
                for (int col=0;col<n;col++)
                    for (int i=0;i<128;i++) {
                        const int at=col*k+start+i;
                        p[(col/16)*128*16+16*i+col%16]=(int(b[at])-128)*scale[at/32];
                    }
                MlasW8PackPanel(got,b.data()+start,scale.data()+start/32,k);
                if (std::memcmp(p,got,sizeof(p))) throw std::runtime_error("panel mismatch");
                MlasSgemmKernelLoop(a.data()+start,p,ref.data(),128,m,n,k,ldc,1.0f,start==0);
                ++panels;
            }
            if (std::memcmp(actual.data(),ref.data(),actual.size()*sizeof(float)))
                throw std::runtime_error("FMA3 comparison failed");
            for (int r=0;r<m;r++) {
                for (int c=0;c<ldc;c++) {
                    const float v = actual[r*ldc+c];
                    if ((c>=n && v!=-8001.0f) || !std::isfinite(v))
                        throw std::runtime_error("canary / finiteness check failed");
                }
            }
            count++;
            values+=m*n;
        }
    }
    std::cout << "{\"cases\":" << count << ",\"panels\":" << panels
              << ",\"output_values\":" << values << ",\"kernel\":\"MlasGemmFloatKernelFma3\"}\n";
}
