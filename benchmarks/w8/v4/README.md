# Quantivraxis AI · Native W8 panel experiment

Earlier experiment for [ONNX Runtime issue 34150](https://github.com/microsoft/onnxruntime/issues/34150) by Rohan Dhar, with AI assistance. See [V5](../v5/README.md) for the latest candidate and tests. The target PC remains untested.

## Finding

For a 197 × 3072 × 768 product using six threads and accuracy level 0, median time fell from 27.32 ms on the unmodified development build to 21.08 ms with the previous changes and 13.86 ms with the panel change. The new path beat the previous build in seven of eight timed blocks for this case. Dense FP32 took 13.97 ms. Small differences on this shared host may be noise.

All eight multi-row medians improved over the previous native build. Stock W8, previous W8 and the new W8 outputs had identical recorded hashes for all 12 configurations. The patch still trails dense FP32 in several cases. A separate one-row retest showed mixed results. A Windows Intel Core i5-9400F run is required to establish behavior on the machine from the report.

## What changed

The single-row optimization already existed. The new multi-row path converts symmetric block-32 weights directly into the layout consumed by the existing x86 MLAS matrix kernel. It transposes eight columns of bytes before converting them to floats. A worker reuses one 128 × 128 FP32 panel for a slice of output columns, preserving the 128-element reduction steps. Activations stay in FP32.

The two issue matrices would each use 9 MiB for one expanded weight matrix. Each active tile now uses a 64 KiB local FP32 panel. At six simultaneous workers this is 384 KiB of explicit panel storage. These are buffer sizes derived from the source. They exclude other stack frames, allocator state, input, output, packed weights and runtime memory. No process memory reduction was measured.

The new route requires the x64 AVX2 guard and a supported compiler, level 0 or 1, full symmetric 32-element blocks, no bias, no reorder indices, one matrix, 16 or more rows, M below N, K and N divisible by 128, at most 16 MiB expanded and at least one 128-column slice per worker. Existing packed kernels retain priority. Unsupported cases continue to the earlier paths. The narrow guard avoids changing the accumulation order on small or partial tiles. Further work would be needed for other shapes or formats.

## Measurements

Linux AMD EPYC 9V74, shared host with nine logical CPUs available. CPUExecutionProvider, one inter-op thread, spinning disabled, ONNX Runtime 1.33.0 development source at `bdba4a48782f90113e9588cc4894905dac774369`. The original issue used a Windows Intel Core i5-9400F and a 1.31.1 wheel. Avoid comparing exact latencies across those systems or earlier custom operator trials.

Every entry below is a median in milliseconds. The speed ratio compares the previous native build with the new one. Higher than 1 means faster. The final column counts blocks in which the new median beat the previous median.

| M × K × N | Threads | Level | Stock W8 | Previous W8 | New W8 | Dense FP32 | Ratio | Wins |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 197 × 768 × 3072 | 6 | 0 | 14.4532 | 9.6082 | 5.8944 | 5.4530 | 1.63× | 7/8 |
| 197 × 768 × 3072 | 6 | 1 | 18.6408 | 11.7510 | 7.6009 | 7.1535 | 1.55× | 8/8 |
| 197 × 768 × 3072 | 1 | 0 | 27.7660 | 19.9813 | 12.9559 | 13.3946 | 1.54× | 8/8 |
| 197 × 768 × 3072 | 1 | 1 | 35.6252 | 23.5711 | 14.8307 | 14.2742 | 1.59× | 8/8 |
| 197 × 3072 × 768 | 6 | 0 | 27.3199 | 21.0833 | 13.8630 | 13.9728 | 1.52× | 7/8 |
| 197 × 3072 × 768 | 6 | 1 | 14.0581 | 12.3224 | 9.7862 | 7.7164 | 1.26× | 8/8 |
| 197 × 3072 × 768 | 1 | 0 | 29.3114 | 22.4827 | 18.0981 | 15.0175 | 1.24× | 6/8 |
| 197 × 3072 × 768 | 1 | 1 | 40.5305 | 30.4725 | 21.6980 | 18.2066 | 1.40× | 7/8 |
| 1 × 768 × 3072 | 6 | 0 | 18.1348 | 0.3341 | 0.4396 | 0.2356 | 0.76× | 1/8 |
| 1 × 768 × 3072 | 6 | 1 | 14.5024 | 0.3632 | 0.2734 | 0.3266 | 1.33× | 5/8 |
| 1 × 768 × 3072 | 1 | 0 | 13.2117 | 0.2670 | 0.2084 | 0.1543 | 1.28× | 7/8 |
| 1 × 768 × 3072 | 1 | 1 | 18.3677 | 0.2743 | 0.2562 | 0.1984 | 1.07× | 3/8 |

Each variant ran eight interleaved blocks of five warmups and 25 timed calls. The four orders balance position. Each block starts with a new session. Only the native Run call with caller-provided buffers is timed. The dense control uses identical dequantized weights. Stock denotes the unmodified source. The previous build includes the streaming MLAS fallback and portable one-row patch. The new build adds the panel patch. The dense control uses the stock library. Raw nanoseconds, library hashes and final output hashes are in cpu.json. Tests compare warm and last outputs in each block. Shared CPU scheduling and frequency may shift between runs.

### Single-row follow-up

The new panel path never handles one row. At six threads level 0 was slower than the previous build. A second trial reused two sessions with 30 warmups, then alternated their order across 16 blocks of 100 timed runs each. Both builds reproduced the original W8 output hash. The experiment does not isolate the cause of timing variation.

| Level | Previous ms | New ms | Change in median time | Blocks faster |
|---|---:|---:|---:|---:|
| 0 | 0.4133 | 0.4465 | +8.0% | 8/16 |
| 1 | 0.3720 | 0.3239 | -12.9% | 11/16 |

### Additional checks

- All 86 paired cases passed, with 28 observed panel dispatches across 14 eligible cases. Each case checks two outputs, guard values, model identity and routing. Cases include changing weights, bias, explicit zero points, partial blocks, unsupported levels and dimensions just outside the guard.
- The isolated AVX2 check compared 216 panels byte for byte with an independent scalar packer. The actual Linux MLAS FMA3 assembly produced identical output across 30 cases and 288,640 output values with either packer. This exercises a relevant instruction path on AMD. The two paths share the multiplication kernel. AddressSanitizer and UndefinedBehaviorSanitizer covered the C++ harness and packing code. Assembly was uninstrumented and leak detection was disabled because this host did not support it.
- The extracted packer and C API runner cross-compiled to Windows x64 COFF objects with Zig 0.14.1 and the GNU Windows target. The Windows runner cross-build reported annotation macro warnings. No complete Windows build, execution or Intel measurement of this new patch has taken place. Earlier Windows tests used a different adapter.

## Reproduce

### Offline audit

From the extracted folder with Python 3.12, use `python -B audit.py` and `python -B -m unittest test_audit`. No package installation is needed for the offline audit. Use `sha256sum -c SHA256SUMS` on Linux to verify the archive contents. These checks verify consistency of the included data.

### Apply the patch

Use a separate, clean checkout of microsoft/onnxruntime at the pinned revision above. The combined patch applies directly to this revision. For a single candidate build, run `git apply --check /path/to/combined.patch` followed by `git apply /path/to/combined.patch` in the checkout. To construct all three builds, use the scripts below on fresh source. They apply the three incremental patches and leave the checkout modified. Use only one method. The incremental and combined patches were verified to produce identical source for all five files.

### Windows x64

This is a source build for a development machine. Use an x64 Visual Studio 2022 Developer Command Prompt with C++ tools, a Windows SDK, Git, CMake, Python 3.12 and the [ONNX Runtime build prerequisites](https://onnxruntime.ai/docs/build/inferencing.html). Allow disk space and time for three Release builds. Use a short path and a fresh checkout with LF file endings. The build can download dependencies. It does not publish or upload the test results.

From the kit folder with a Python virtual environment activated, use the following commands.

```bat
python -m pip install numpy==2.3.5 onnx==1.24.0
git -c core.autocrlf=false clone --no-checkout https://github.com/microsoft/onnxruntime.git C:\ort-w8
git -C C:\ort-w8 -c core.autocrlf=false checkout --detach bdba4a48782f90113e9588cc4894905dac774369
build-windows.cmd C:\ort-w8
```

Inspect windows-cpu.json, windows-guards.json and windows-repeat.json locally. Verify the exact reported processor and check the audit output before attributing results to the i5-9400F. A build or test failure is inconclusive. The Windows script is provided for verification and has not been executed here.

### Linux x86-64

Use GCC, Git, Ninja, CMake, Python 3.12 and a clean checkout. Install requirements.txt in a Python environment. Configure a CPU-only shared library build in Release mode with the repository's usual dependencies installed. In the measured Linux build, unit tests were enabled and XNNPACK, mimalloc, LTO and the Python wheel build were disabled. Use `bash build-linux.sh /path/to/source /path/to/cmake-build /path/to/new-libraries`. It saves raw measurements under the new library directory. Existing configured source must be clean and unpatched. The scripts use the bundled C API headers and the accompanying ONNX Runtime license.

Run `bash fma_check.sh /path/to/cmake-build` for the separate Linux AMD64 assembly check. For the compile-only Windows checks, run `python extract.py extracted.h`, then `zig c++ -std=c++17 -O3 -ffp-contract=off -target x86_64-windows-gnu -c cross.cc` and `zig c++ -std=c++17 -O2 -Iinclude -target x86_64-windows-gnu -c runner.cc`. Neither object alone is an executable runtime.
