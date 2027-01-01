"""Build the exact new kernel in isolation and compare against scalar FP32 lanes."""

import argparse
import os
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
START = """#include <immintrin.h>
#include <array>
#include <vector>
#include <random>
#include <cstdint>
#include <cstdio>
#include <cstring>
"""
END = r"""
int main() {
  if (!__builtin_cpu_supports("avx2")) return 2;
  std::mt19937 rng(301);
  std::uniform_real_distribution<float> make_float(-1.f,1.f);
  size_t tests=0;
  for(size_t bs: {16,32,64,128,256}) {
    for(size_t blocks: {1,2,3,9,17}) {
      const size_t k=blocks*bs;
      for(int mask=0;mask<16;++mask) {
        const size_t pad=(mask>>2);
        std::vector<uint8_t> w(4*k+pad),z(4*blocks);
        std::vector<float> x(k+pad),s(4*blocks);
        std::array<float,4> add;
        for(auto& v:w)v=uint8_t(rng());
        for(auto& v:z)v=uint8_t(rng());
        for(auto& v:x)v=make_float(rng);
        for(auto& v:s)v=make_float(rng);
        for(auto& v:add)v=make_float(rng);
        std::array<float,6> out={-77,0,0,0,0,77};
        W8GemvFour(x.data()+pad,w.data()+pad,s.data(),mask&1?z.data():nullptr,
                   mask&2?add.data():nullptr,out.data()+1,k,bs);
        if (out[0]!=-77 || out[5]!=77) return 3;
        for(size_t j=0;j<4;++j){
          float lanes[8]={};
          for(size_t i=0;i<k;++i){
            const size_t meta=j*blocks+i/bs;
            const int delta=int(w[j*k+i+pad])-(mask&1?int(z[meta]):128);
            float d=delta*s[meta];
            lanes[i%8]+=x[pad+i]*d;
          }
          const float ref=((lanes[0]+lanes[1]+lanes[2]+lanes[3])+
                           (lanes[4]+lanes[5]+lanes[6]+lanes[7]))+(mask&2?add[j]:0.f);
          if(std::memcmp(&out[j+1],&ref,sizeof(ref))!=0) return 4;
        }
        ++tests;
      }
    }
  }
  std::printf("PASS %zu cases, %zu bitwise products, output guards intact.\n",tests,4*tests);
}
"""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path, help="Patched ONNX Runtime source root")
    a = p.parse_args()
    code = (a.source / "onnxruntime/contrib_ops/cpu/quantization/matmul_nbits.cc").read_text()
    start = code.index('__attribute__((target("avx2"), optimize("fp-contract=off")))')
    body = code[start : code.index("\n#endif", start)]
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp) / "check.cc"
        exe = Path(tmp) / "check"
        file.write_text(START + body + END)
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O2",
                "-g",
                "-ffp-contract=off",
                "-fno-tree-vectorize",
                "-fsanitize=address,undefined",
                "-fno-sanitize-recover=all",
                "-fno-omit-frame-pointer",
                "-no-pie",
                file,
                "-o",
                exe,
            ],
            check=True,
        )
        subprocess.run([exe], check=True, env=dict(os.environ, ASAN_OPTIONS="detect_leaks=0"))


if __name__ == "__main__":
    main()
