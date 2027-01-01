# Reproduce Quantivraxis AI 3.0

## Audit the saved measurements offline

From the extracted directory, use Python 3.12 and the standard library. The archive contains the patches, test driver, raw records and report. It excludes model weights, compiled libraries and virtual environments.

```bash
sha256sum --check --quiet SHA256SUMS
python3.12 -B verify.py
python3.12 -B -m unittest test_records
python3.12 -B report.py /tmp/quantivraxis-3-rebuilt.html
cmp /tmp/quantivraxis-3-rebuilt.html Quantivraxis-AI-3.0-Native-CPU.html
```

The checker verifies record counts, positive timing samples, build and graph pairings, token IDs, full logit and cache digests, expected dispatch counts and the saved summary. The tests deliberately alter stored records to ensure the checker rejects mismatches. These commands audit saved results. A fresh inference run requires the following build.

## Build two libraries

Use a new workbench directory, x86-64 Linux, GCC with C++20 support, an AVX2 CPU, Git, curl, unzip, standard Linux build tools, Python 3.12 with venv, network access and several gigabytes of free storage. The archived GCC version was 14.2. Set fewer build jobs if memory is tight. The full build can take considerable time.

```bash
set -euo pipefail
kit="$PWD"
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
g++ -O2 -std=c++17 -shared -fPIC -Wall -Wextra -Werror -Iinclude runner.cc -ldl -o runner.so
JOBS=4 bash sources.sh workbench
```

The script fetches [ONNX Runtime revision bdba4a4](https://github.com/microsoft/onnxruntime/tree/bdba4a48782f90113e9588cc4894905dac774369) and protoc 33.6. It applies the 2.0 patch and verifies the extracted source files against the pinned ZIP. Both libraries use Release mode. The build script verifies the operator's original Git blob, builds version 2.0, adds the 3.0 patch, checks the new blob, and rebuilds. The same target and build directory keep all unaffected objects in common. The script leaves the dedicated extraction at version 3.0.

The archived experiment reused a CMake tree with mirrored dependencies. It rebuilt both binaries after timing and compared them byte for byte with the originals. [source.json](results/source.json) describes the baseline before 3.0 was applied. [host.json](results/host.json) records the two measured library digests, runner digest, CPU, available instruction sets and graph metadata. Different paths and toolchains may produce different binary hashes across machines. The driver uses the included ORT C API version 32 headers to call the version 1.33 development libraries. It never loads a Python ORT wheel, custom operator or replacement matrix node.

## Prepare the model and measure

```bash
(cd workbench && python "$kit/get_model.py" qwen)
python prepare.py workbench/qwen.onnx workbench/models
bash measure.sh workbench workbench/results
python -B verify.py workbench/results
```

The [Qwen3-0.6B export](https://huggingface.co/onnx-community/Qwen3-0.6B-ONNX/tree/79346d370dfae34801d26993fda9ae2372900fd0) is about 500 MiB. Its pinned file URL and SHA-256 are in `get_model.py`. Model preparation verifies the digest and externalizes the weights once. Setting the level 0 graph's 197 accuracy attributes back to 4 must reconstruct the level 4 graph. The two builds always run the same graph at each precision.

- **Paired decoding.** Each library has its own worker process. Both sessions remain resident. Only one worker runs at a time. Each warms up using two calls. Every measured prompt starts with no past tokens and a new empty cache. Workers independently select greedy tokens and reuse their own outputs. The starting order reverses with each token and prompt. The two-thread CPU sessions use a single inter-op thread with intra-op spinning disabled.
- **Timing.** A steady clock measures the native `OrtApi::Run` call. It excludes model loading, caller-side buffer setup, hashing, token selection and communication. Prefill predicts the first token. The four generation traces each contribute 31 single-token calls. The speedup divides the pooled medians. The median of individual ratios is also reported.
- **Agreement.** At each step the harness checks the selected ID, SHA-256 of all float32 logits including all prompt positions, and SHA-256 of all 56 float32 cache tensors in layer order, key then value. Each precision is checked separately.
- **Memory.** Each observation runs in its own fresh process. One starts from just the first ID of the scheduling prompt and the other uses all 69 IDs. Each generates four tokens. The report takes the median of the two final Linux VmHWM readings per variant and divides KiB by 1,024. The log also records current RSS and the resource module's peak measurement. A separate logged pass counts actual kernel calls, outside the timed and memory runs.
- **Operator timings.** There are three shapes, two thread counts, and two zero-point modes. Each has an independent plain FP32 graph with weights dequantized before loading. Each pass uses eight warmups and twenty recorded calls. The second pass reverses variant, case and graph order. The reference is a NumPy FP32 product. Its maximum absolute difference divided by the largest absolute reference value must be below 0.0001. Output digests must match between builds for each operator.
- **Correctness.** The 59 configurations include block sizes 16 through 512, partial blocks, small output tails, bias, dynamic input weights, explicit and implicit zero points, and level 4 fallback. Output guards and dispatch logs are checked. Level 4 comparisons use the previous runtime as the reference for exact agreement. The small FP32 cases also have a float64 product check.
- **Sanitizers.** The script extracts the exact function from the patched source and tests it in a standalone process with GCC, AddressSanitizer and UndefinedBehaviorSanitizer. It uses a scalar reference with the same lane order, unaligned data, signed scales, explicit and implicit offsets, bias and output guards. Leak checks are disabled.

The HTML viewer is tied to the archived run. Use the new `summary.json` for fresh results. New measurements will vary with hardware, load, runtime settings and compiler. The existing public pull requests are independent of this local experiment.
