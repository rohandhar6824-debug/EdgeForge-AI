# Quantivraxis AI | W8 CPU patch and verification

Research on [Microsoft ONNX Runtime issue 34150](https://github.com/microsoft/onnxruntime/issues/34150) by Rohan Dhar, with AI assistance. [PR #35164](https://github.com/microsoft/onnxruntime/pull/35164) covers the earlier streaming change. The panel and scheduling updates here are experimental. Hardware validation is incomplete.

## What the evidence supports

On a shared Linux AMD EPYC 9V74, the patched native development build matched the unmodified W8 output hash in each of 24 configurations. It ran faster than the unmodified W8 operator in all 24 median comparisons. It also beat the earlier native build in all 16 multi-row tests and seven of eight single-row tests. One single-row case varied between repeats. Windows Intel Core i5-9400F performance remains unknown.

The direct patches are alternatives. Apply only the one for your source revision.

| Source | File | Verification here |
|---|---|---|
| Development commit bdba4a48782f90113e9588cc4894905dac774369 | combined.patch | Full native shared libraries built and measured on Linux |
| Version 1.31.1 at 6af1a932e2286d5c58166085d24c68783033edee | onnxruntime-1.31.1.patch | Applied cleanly. Compiled the modified implementation and test translation units plus the FMA3 assembly on Linux. No complete release build or Windows execution. |

## Changes

For a single row, the symmetric block-32 path specializes the AVX2 loop and gives the thread pool groups of four output channels to schedule. If the application explicitly disables worker spinning, the code uses the calling thread for at most 4 MiB of packed codes and at most 512 KiB per worker. This is an experimental threshold chosen after observing wake-up overhead. It needs independent measurement. Other eligible one-row geometries retain the general vector routine.

For multiple rows the new code packs symmetric block-32 weights into the layout the MLAS matrix kernel reads. Each active slice uses one 128 × 128 FP32 panel. That is 64 KiB per active worker, or 384 KiB for six. Previously the two issue shapes required a 9 MiB expanded matrix. These sizes cover only the explicit weight buffers. Inputs stay in FP32. Existing packed paths take precedence.

The panel route requires x64 AVX2 and OS vector support, the FP32 fallback at levels 0–3, 16 ≤ M < N, full K and N multiples of 128, one contiguous matrix, no zero-point tensor, bias or reorder input, at most 16 MiB of expanded weights, and enough column slices for all workers. Other shapes may use existing paths. The combined patch includes a general streaming improvement for complete W8 blocks. There is no claim of coverage for every graph or of parity with dense FP32.

## Native results

Median milliseconds on one shared Linux machine with nine logical CPUs available. One inter-op thread, one or six intra-op threads, default runtime spinning. The native C API harness disables telemetry. All comparisons use seed 0, CPUExecutionProvider, identical input and quantized weights, and caller-provided buffers. The FP32 control uses the dequantized weights. Only the native Run call is timed. Each block starts with a new session, five warmups and 25 timed calls. The four orders rotate. Levels 0 and 1 each use eight blocks, levels 2 and 3 each use four. CPU frequency and host contention can vary.

Stock is the unmodified development build. V3 adds the streaming fallback and original one-row route. V4 added panel processing for levels 0 and 1. V5 is the new candidate. The final column compares stock W8 with V5. Very large ratios reflect a slow original W8 fallback on this host. The issue reporter used different hardware, OS and runtime.

| M × K × N | Threads | Level | Stock W8 | V3 | V5 | Dense FP32 | Stock / V5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 197 × 768 × 3072 | 6 | 0 | 21.3125 | 14.9842 | 9.7315 | 8.9639 | 2.19× |
| 197 × 768 × 3072 | 6 | 1 | 16.8686 | 11.0255 | 6.4269 | 5.6166 | 2.62× |
| 197 × 768 × 3072 | 6 | 2 | 13.6238 | 10.0518 | 5.7240 | 4.0676 | 2.38× |
| 197 × 768 × 3072 | 6 | 3 | 21.0432 | 11.8138 | 6.4155 | 6.5484 | 3.28× |
| 197 × 768 × 3072 | 1 | 0 | 29.8606 | 22.3324 | 15.0397 | 13.3289 | 1.99× |
| 197 × 768 × 3072 | 1 | 1 | 28.1912 | 21.6222 | 14.5631 | 12.7774 | 1.94× |
| 197 × 768 × 3072 | 1 | 2 | 26.2091 | 18.9540 | 13.5162 | 11.2790 | 1.94× |
| 197 × 768 × 3072 | 1 | 3 | 30.4278 | 15.9755 | 11.5184 | 12.4907 | 2.64× |
| 197 × 3072 × 768 | 6 | 0 | 19.6136 | 14.1880 | 10.5607 | 8.3031 | 1.86× |
| 197 × 3072 × 768 | 6 | 1 | 15.6348 | 10.3051 | 5.9920 | 5.9158 | 2.61× |
| 197 × 3072 × 768 | 6 | 2 | 16.7439 | 9.9119 | 7.8055 | 7.8194 | 2.15× |
| 197 × 3072 × 768 | 6 | 3 | 26.6510 | 16.4677 | 14.0477 | 12.9816 | 1.90× |
| 197 × 3072 × 768 | 1 | 0 | 29.6337 | 22.7949 | 14.7869 | 15.7909 | 2.00× |
| 197 × 3072 × 768 | 1 | 1 | 28.6295 | 21.0297 | 14.5478 | 14.5541 | 1.97× |
| 197 × 3072 × 768 | 1 | 2 | 32.2372 | 23.6316 | 15.6049 | 13.6269 | 2.07× |
| 197 × 3072 × 768 | 1 | 3 | 25.8243 | 18.4504 | 13.0224 | 12.3384 | 1.98× |
| 1 × 768 × 3072 | 6 | 0 | 15.1041 | 0.1924 | 0.0934 | 0.1375 | 161.76× |
| 1 × 768 × 3072 | 6 | 1 | 13.9236 | 0.1466 | 0.1572 | 0.1521 | 88.56× |
| 1 × 768 × 3072 | 6 | 2 | 12.8480 | 0.1785 | 0.1184 | 0.1413 | 108.54× |
| 1 × 768 × 3072 | 6 | 3 | 12.8633 | 0.1984 | 0.0949 | 0.1490 | 135.58× |
| 1 × 768 × 3072 | 1 | 0 | 15.2328 | 0.2161 | 0.2084 | 0.1603 | 73.11× |
| 1 × 768 × 3072 | 1 | 1 | 14.5621 | 0.2113 | 0.2086 | 0.1689 | 69.81× |
| 1 × 768 × 3072 | 1 | 2 | 15.8663 | 0.2390 | 0.2333 | 0.1596 | 68.01× |
| 1 × 768 × 3072 | 1 | 3 | 16.4743 | 0.2186 | 0.1968 | 0.1432 | 83.70× |

Dense FP32 was faster in 16 of 24 comparisons. The worst V5 median was 1.46 times the corresponding dense median. The largest normalized maximum error versus NumPy for the candidate was 6.9e-07. The raw blocks, per-block final output hashes, build identifiers and timings are in cpu.json. Small timing differences should be treated cautiously.

## Single-row follow-ups

At six threads and level 1, the main run measured V5 at 0.1572 ms versus V3 at 0.1466 ms. A follow-up grouped by level also showed a slowdown. The next trial rotated the levels across 24 rounds, balanced the order of V3, V4 and V5, and ran only one session at a time. Each session had 30 warmups followed by 100 calls. Recorded final outputs matched. The results are sensitive to timing order. The interleaved run does not erase earlier results.

| Level | Grouped V3 ms | Grouped V4 ms | Grouped V5 ms | Interleaved V3 ms | Interleaved V4 ms | Interleaved V5 ms | V5 wins vs V4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.1489 | 0.2659 | 0.1360 | 0.1585 | 0.1383 | 0.1172 | 16/24 |
| 1 | 0.1531 | 0.2189 | 0.2407 | 0.1598 | 0.1509 | 0.1132 | 19/24 |
| 2 | 0.1589 | 0.1364 | 0.1312 | 0.1620 | 0.1390 | 0.1240 | 15/24 |
| 3 | 0.1508 | 0.1401 | 0.1275 | 0.1611 | 0.1515 | 0.1507 | 14/24 |

In the separate spinning-disabled trial, each of two sessions stayed warm. V5 reduced the six-thread level 0 median from 0.3492 to 0.2077 ms and level 1 from 0.2940 to 0.2035 ms. V5 won 16/16 paired blocks at each level. This is the mode used in the earlier regression report. The new small-row shortcut uses the calling thread in this case. The session still has six threads configured. See repeat.json, default-rows.json and interleaved.json.

## Correctness and limits

- The paired guard suite covers 124 configurations with two products each. It passed with both worker settings. It checks dimensions, output guard values, bias, zero points, changes of inputs, partial blocks, alternate levels, scaled error, recorded dispatches and exact equality with V3. The suite observed 56 panel calls and 52 specialized row calls per mode.
- The separate FMA3 harness compared 216 AVX2 panels with scalar packing. Both packers fed the same Linux MLAS FMA3 assembly. The 30 cases produced 288,640 identical output values. AddressSanitizer and UndefinedBehaviorSanitizer covered the C++ test and packer. Assembly is uninstrumented. Leak detection was disabled because this host does not support it.
- A small adapter smoke test using the 1.31.1 Python wheel passed all six shape and thread pairs against levels 0 and 1 on Linux. It used two warmups and three calls. Its times are unsuitable for speed claims. No full 1.31.1 wheel timing result is included. The supplied Python test now disables telemetry events before creating sessions. This revision has not been run against the wheel. The native results above were collected independently.
- The 1.31.1 adapter uses the patched arithmetic and direct FMA3 assembly with its own custom operator scheduling. It cannot validate native dispatch. Its C++ file cross-compiled to a Windows x64 object using the GNU target. Windows linking, MSVC execution and the i5-9400F all remain unverified. The host CPU label in the tool is a basic check only.

## Offline verification

From this directory run these commands with Python 3.12. No dependencies are needed for the audit.

```sh
python -B audit.py
python -B -m unittest test_audit
```

On Linux use `sha256sum -c SHA256SUMS` before building. The audit checks consistency of saved evidence. It cannot certify the original hardware. This folder includes source and data only.

## Direct build

For a single candidate build use a clean checkout of the matching revision and run `git apply --check /path/to/the-selected.patch`, followed by `git apply /path/to/the-selected.patch`. Build the CPU shared library with ONNX Runtime's standard build procedure. Use a separate checkout for a baseline. The development and 1.31.1 patches are mutually exclusive. The incremental patches are for the development comparison scripts only.

To reproduce the four development builds, use a new dedicated checkout at bdba4a48782f90113e9588cc4894905dac774369 with LF line endings. The scripts modify that checkout and retain the changes. Do not pre-apply either combined patch. They do not publish results.

- Linux x64 needs GCC, Git, CMake, Ninja, Python 3.12 and the ONNX Runtime prerequisites. Use requirements.txt in a virtual environment. Configure a CPU-only shared Release build with unit tests enabled, LTO, XNNPACK, mimalloc and Python bindings disabled. Run `bash build-linux.sh /path/to/source /path/to/cmake-build /path/to/new-libraries`. Run `bash fma_check.sh /path/to/cmake-build` for the standalone assembly check.
- Windows x64 needs the Visual Studio 2022 x64 developer shell, C++ build tools, Windows SDK, Git, CMake, Python 3.12, NumPy, ONNX and ONNX Runtime build prerequisites. Use short paths. Run `build-windows.cmd C:\ort-w8` from this kit with a clean checkout. These builds can take substantial time and fetch dependencies. Review the exact CPU name, OS, all 24 rows and guard results before claiming a Windows result.

The build scripts automate the sequence and are provided for reproduction. The measurements used the individual build and test commands. Libraries, models and executables are excluded. Microsoft source and headers retain their accompanying MIT license.

## Shorter Windows arithmetic check

The avx2 folder contains the separate optional 1.31.1 test. It needs an AVX2 and FMA3 CPU, the x64 developer shell, MSVC, ML64 and an SDK with macamd64.inc on the include path. In a fresh Python 3.12 environment install the pinned wheels in avx2/requirements.txt. Run avx2/windows.cmd to compile the local test DLL and write windows-wheel.json. It uses synthetic inputs and does not upload results. The optional Python runtime is third-party software. For strictly offline execution use a machine with the dependencies already installed and networking disabled. On Linux the corresponding build is avx2/build.sh. This adapter is restricted to the supplied fixture and is not a replacement for ONNX Runtime.
