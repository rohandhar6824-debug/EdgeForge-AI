# Quantivraxis AI 3.0 · Direct decoding from 8-bit weights

**Rohan Dhar · Independent CPU inference research · 1 January 2027**

For the tested Qwen3-0.6B export, median level 0 decode latency fell from **457.97 to 103.38 ms per token** compared with Quantivraxis AI 2.0. Both native ONNX Runtime builds produced the same token IDs, full prediction-score hashes and key/value cache hashes across **128 of 128 generation steps** at this setting. One shared AMD EPYC 9V74 Linux host ran the comparison.

[Open the interactive results](Quantivraxis-AI-3.0-Native-CPU.html) · [Reproduce the comparison](REPRODUCE.md) · [Read the new source patch](fused-w8.patch) · [Inspect the data](results/summary.json)

## What changed

The 2.0 CPU fallback expands each 8-bit weight matrix into an FP32 buffer and then invokes matrix multiplication. For a single input row, each expanded weight is needed just once. The new AVX2 routine converts eight bytes at a time, applies each block's zero point and scale, and immediately multiplies by the input values. Four output channels advance together. The code keeps activation values in FP32 and avoids a persistent cache of expanded weights.

The new routine follows the eight-lane accumulation order and final reduction used by the existing x86 AVX single-row transposed-weight kernel. Floating-point contraction is disabled locally to preserve separate rounding. Bias is added at the end. This preserves the tested outputs, with no claim about all possible inputs, compilers or CPUs.

### Which calculations use it?

- The prototype targets GCC on Linux x86-64 with AVX2 available at runtime. It excludes Clang and fast-math builds.
- The existing packed kernel takes priority. The new branch runs in the FP32 fallback for one row, one matrix, 8-bit columnwise weights, complete execution blocks, an output width divisible by four, no group reordering and an accuracy level below 4.
- Larger prompt matrices, output tails, partial blocks, four-bit weights and accuracy level 4 keep their existing routes. The general fallback can still allocate a full FP32 matrix.
- [stream-w8.patch](stream-w8.patch) is the 2.0 baseline from [PR #35164](https://github.com/microsoft/onnxruntime/pull/35164). [fused-w8.patch](fused-w8.patch) adds 3.0 locally in the CPU operator. No public pull request was modified. This prototype keeps the implementation in one source file. A production submission would benefit from the project's MLAS platform dispatch and coverage on more compilers.

## Matched measurements

Each build generated 32 tokens for each of four prompts with two CPU threads. Each step ran independently, with alternating execution order. The first step processes the whole prompt. The other 31 steps per prompt form the decode sample.

| Prompt | 2.0 median ms | 3.0 median ms | Speedup |
|---|---:|---:|---:|
| Round robin | 589.70 | 113.23 | 5.21× |
| River ferry | 372.97 | 100.13 | 3.72× |
| Circular buffer | 409.30 | 102.36 | 4.00× |
| Sundial | 325.14 | 95.66 | 3.40× |
| **All 124 calls** | **457.97** | **103.38** | **4.43×** |

The patch was faster on 124 of 124 level 0 decode pairs. The ratio of the pooled medians was 4.43×. The median of the individual paired ratios was 3.98×. Both statistics are from this run. **The 2.0 baseline was measured again.** Timings from the previous report came from a separate run with different CPU load and scheduling. Combining the ratios across reports would give a misleading estimate.

The four level 0 prompt-processing calls had medians of 1,302.34 and 1,359.11 ms. The new path did not target those calls. At level 4, the decode medians were 32.82 and 32.57 ms. All 128 paired level 4 steps also matched. Precision differences between levels, described in [issue #29849](https://github.com/microsoft/onnxruntime/issues/29849), remain possible.

### Memory

| Fresh four-step generation | 2.0 peak MiB | 3.0 peak MiB |
|---|---:|---:|
| Start from one token | 1,143.25 | 549.55 |
| Start from a 69-token prompt | 1,208.75 | 1,208.54 |

Values are medians of two process high-water marks, including the model and runner. The largest eligible matrix has 1,024 × 151,936 weights. Skipping its FP32 copy avoids a 593.5 MiB temporary allocation during single-row decoding. The measured process peak falls by 593.7 MiB for a one-token start. The initial multi-token prompt still sets a similar peak for both builds.

### How far does this address Microsoft's performance report?

The single-row 1 × 768 × 3,072 test with one thread, block size 32 and the default zero point fell from **5.466 to 0.213 ms**. Plain FP32 multiplication took **0.132 ms** with the same expanded values. The 3.0 path still took roughly **1.62×** as long as plain FP32 in this case. The larger 197-row cases use the previous path, with mixed timing changes. The [interactive results](Quantivraxis-AI-3.0-Native-CPU.html) show all 12 cases.

[Issue #34150](https://github.com/microsoft/onnxruntime/issues/34150) reports results from Windows on an Intel i5-9400F without VNNI. This experiment used a Linux AMD CPU with VNNI, although the new function itself uses AVX2. The Windows case remains unverified. The next engineering priority is to port the routine into MLAS dispatch, verify the arithmetic on the target hardware and test whether small batches can benefit.

## Validation and credits

- [Dispatch evidence](results/memory.json) shows 105 new-kernel calls per level 0 single-token step and zero in the level 4 trace.
- [Operator cases](results/correctness.json) cover 48 eligible and 11 fallback configurations, two products per case, including changing weights, offsets, signed scales and bias.
- [Sanitizer log](results/sanitizers.log) covers 400 isolated kernel cases and 1,600 bitwise products. AddressSanitizer and UndefinedBehaviorSanitizer were enabled. Leak detection was disabled. This is not an upstream full-suite result.
- [Rebuild log](results/rebuild.log) verifies the two rebuilt binaries against the measured binaries. The machine-specific build prefix was removed.
- Developed with OpenAI Codex assistance. Microsoft code and included headers retain the [ONNX Runtime MIT license](include/ONNXRUNTIME-LICENSE.txt).
