# Quantivraxis AI

**Latest W8 CPU results** · [V5 patches and benchmarks](benchmarks/w8/v5/README.md) for [ONNX Runtime #34150](https://github.com/microsoft/onnxruntime/issues/34150) · [Earlier V4 panel experiment](benchmarks/w8/v4/README.md)

The CPU can spend more time unpacking 8-bit weights than it saves by storing them compactly. V5 uses weights as it unpacks them for a single row. For larger supported inputs, it unpacks a small tile at a time and reuses the same workspace.

On Linux with an AMD EPYC 9V74, V5 matched the original 8-bit operator’s output hashes and reduced median time in all 24 tested configurations. Dense FP32 was still faster in 16 of 24. Testing on the reported Windows Intel Core i5-9400F is pending. These are operator benchmarks on a development build.

**Native CPU benchmarks** · [Quantivraxis AI 3.0](benchmarks/w8/v3/README.md) compares two ONNX Runtime builds on Linux. The [reproduction guide](benchmarks/w8/v3/REPRODUCE.md) includes an offline audit and instructions for running the experiment.

**Windows x64** · [Run the W8 tests](benchmarks/w8/windows/README.md) for [ONNX Runtime #34150](https://github.com/microsoft/onnxruntime/issues/34150). The test records the actual processor and compares the output with the stock CPU operator at both precision levels.

## Cache replay experiments

**Why can retrying the last token still give a different answer?**

A CPU inference experiment by Rohan Dhar, developed with ChatGPT and Codex assistance. Experimental release candidate v1.5.0-rc.1.

[Small demo](demo.py) · [Measured results](results15.json) · [Timing data](latency.csv) · [C++ operators](native/README.md) · [Previous experiments](V1.4.md)

A language model saves earlier calculations in its key/value (KV) cache. Two sessions can have the same token IDs and different cached values. Changing the arithmetic for just the next step can leave a disagreement in place.

**On 15 disagreements from four quantized CPU models, retrying only the last step recovered 6 reference tokens. Recomputing the full history recovered all 15.** These are selected cases from one run. This experiment measures numerical agreement with another quantized configuration. It does not evaluate whether a generated answer is true.

## Check the evidence in seconds

Use Python 3.12 from this directory. These commands read saved records without installing dependencies, downloading models or rerunning inference.

```bash
python -S audit15.py
python -S audit.py
python -S upstream/verify.py
```

Open [Quantivraxis-v1.5-Report.html](Quantivraxis-v1.5-Report.html) locally to inspect every disagreement and the per-model timings. The report works offline. Rebuild the tables and report with `python -S audit15.py --out .` and `python -S report15.py`. The previous release checksum manifest was withdrawn after the rebrand because it no longer matched the modified files. Regenerate and publish a fresh SHA-256 manifest for any new release.

## Reproduce the smallest example

The same prompt gives two consecutive examples on SmolLM2-135M. The demo computes every token from the weights. It uses stock CPU operators and only needs one model. No compiled Quantivraxis extension is required for this demo.

Use Linux x86-64 or WSL 2, Python 3.12 and libseccomp.so.2. Setup requires network access. The launcher blocks socket creation and connection during inference. Allow room for the pinned packages, model and locally prepared weights.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -S download.py assets smol --model-only
python offline.py demo.py assets
```

| Token position | Incremental reference | Level 4 | Retry last step | Rebuild full history | Cached verifier |
|---|---:|---:|---:|---:|---:|
| 15 | 827 | 638 | 827 | 827 | 827 |
| 16 | 2221 | 13156 | 13156 | 2221 | 2221 |

The numbers are vocabulary IDs. At step 16 the last-step retry still chose 13156. The verifier reused its own 71 earlier positions and processed one new input to recover 2221. Positions 15 and 16 were selected after the original comparison. The demo forces both checks, so it can exercise the cache even if the automatic threshold never fires.

## What the C++ path changes

The level-0 and level-4 settings refer to the ONNX Runtime MatMulNBits accuracy level. Quantized weights remain in place. The [native extension](native/parts.cc) splits each activation block into a rounded part and a residual, runs the existing matrix multiplication on the packed parts, then sums their outputs. The rewrite targets the specific bias-free operations in the pinned models. It can increase computation. The [earlier study](V1.4.md) reports costs for prompt processing and decoding separately.

| New sample | Decisions | Level 4 differences | Quantivraxis C++ differences | Cached replies matching the reference |
|---|---:|---:|---:|---:|
| Qwen3-0.6B | 192 | 3 | 0 | 6 of 6 |
| SmolLM2-135M | 192 | 8 | 0 | 6 of 6 |
| SmolLM2-360M | 192 | 4 | 0 | 6 of 6 |
| Qwen2.5-0.5B | 192 | 0 | 0 | 6 of 6 |
| **Total** | **768** | **15** | **0** | **24 of 24** |

The first comparison feeds each method the same earlier level-0 tokens. Each maintains its own state. The fresh replies then run without reference answers. All 24 stopped at the 32-token cap. None required an automatic check. A previous longer run did find a native mismatch. Six short prompts and correlated token decisions cannot establish general equivalence.

### What the verifier does

During greedy generation, a gap of 0.001 or less between the two leading native scores triggers a level-0 check. Each request starts with its own state. A verifier never uses a native cache. It can still miss differences when the leading scores are far apart.

| Mode | Work at a check |
|---|---|
| `guarded` | Process the prompt, then replay each new token incrementally. |
| `bulk` | Recompute the entire prefix in one call each time. |
| `cached` | Recompute the first prefix, then process the unchecked suffix in one call using the verifier's saved state. |

Changing how inputs are grouped can affect floating-point scores. In the two longer control prompts, Qwen3 replaced 323 with 8266 at step 127 and Qwen2.5 retained 11 at step 115. Each reply triggered just one check. Five alternative cache boundaries per control changed some score gaps while preserving the final token. The controls are excluded from the new sample.

### How much time did reuse save?

Four checks were deliberately scheduled per new prompt and model, at decisions 8, 16, 24 and 32. The timer covered the verifier call only, including the first check in each sequence. Methods shared one warmed level-0 session per model, kept separate states and alternated order. Both used the same reference histories and matched the reference on 96 of 96 checks.

| Method | Total verifier time | Input tokens processed |
|---|---:|---:|
| Full replay | 69.43 s | 6,760 |
| Cached replay | 38.30 s | 1,978 |

The cached method took **44.8% less total verifier time** in this forced workload. It was faster in 90 of the 96 pairs. There was one timed pair per position. Results depend on the machine and system load. These measurements exclude model loading, tokenization and ordinary generation. **No end-to-end speedup was established.** A reply with at most one check gets no reuse benefit.

## Build and test the extension

After setup, use a C++17 compiler. The default binary selects AVX2 where supported. The separate scalar build is exercised by the tests.

```bash
python -S build.py
python -S build.py --scalar
python offline.py -m unittest -q
python offline.py reply.py assets "Explain a queue in two sentences." --model smol --mode cached --tokens 48 --json
```

The default CLI mode is `native`. Other modes are `cached`, `guarded`, `bulk`, `level0`, `level4` and `residual`. The prompt and requested output together must fit 2,048 tokens. The output cap is 512.

## Repeat the complete v1.5 study

The [prompts and schedules](scenarios.py) are fixed. Download the four pinned exports and templates into a local directory with several GB available. Use a fresh output path for each run. The two longer controls reuse the shipped level-0 histories in [records](records). See [v1.4](V1.4.md) to regenerate them. To audit an independent run, preserve any differences before investigating them.

```bash
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -S download.py assets --model-only
mkdir local-v15
for k in smol s360 q25 qwen
do
  python offline.py validate15.py assets local-v15 "$k"
  python offline.py live15.py assets local-v15 "$k"
done
for k in smol s360 q25 qwen
do
  python offline.py benchmark15.py assets local-v15 "$k"
done
for k in smol s360 q25 qwen
do
  python offline.py retry15.py assets local-v15 "$k"
done
python offline.py audit15.py --observations local-v15 --assets assets --out local-v15
```

The recorded panel and live runs used concurrent workers. Timing runs were separate and serial. Hardware was an AMD EPYC 9V74 running Linux x86-64 with ONNX Runtime 1.32.0 CPU, two intra-op threads and one inter-op thread. The verification scripts target these recorded settings. The forced schedule requires all 32 positions, and an early stop on another machine can make that schedule unavailable. The saved traces contain token IDs, gaps and fingerprints in place of full logits and cache tensors.

## Context and credits

The [standalone cache experiment](upstream/README.md) investigates a question related to [ONNX Runtime issue 29849](https://github.com/microsoft/onnxruntime/issues/29849) with its own prompts and exports. This is an independent experiment. It neither establishes a root cause for the upstream report nor provides an accepted runtime fix.

Model binaries, downloaded datasets and built shared libraries are excluded. [Pinned sources](sources.py) and [chat templates](chat.py) identify external assets. The unchanged ONNX Runtime headers retain the [Microsoft MIT notice](native/ONNXRUNTIME-LICENSE.txt). No project-wide license has been selected.
