# When a longer replay loses the reference token

EdgeForge AI · Rohan Dhar · CPU experiments prepared with AI assistance

Recomputing recent inputs at higher activation precision can change the next token even when the earlier token IDs are fixed. **Recomputing more inputs can undo a correction.** On this CPU, the same 59-token SmolLM2-135M prompt and 22 generated inputs gave the following choices at decision 23. Each partial replay starts from a level-4 cache and recomputes the indicated suffix at level 0.

| ONNX Runtime | Level 0 | Level 4 | Last 14 inputs | Last 15 | Last 17 | Prompt and all 22 inputs |
|---|---:|---:|---:|---:|---:|---:|
| 1.27.0 | 34657 | 5345 | 34657 | 5345 | 34657 | 34657 |
| 1.32.0 | 34657 | 5345 | 5345 | 5345 | 5345 | 34657 |

These are vocabulary IDs. See [window.csv](window.csv) for every tested width and score difference. At 1.27.0, widths 2–14 and 17–19 returned 34657. At 1.32.0 none of the 22 partial replays returned it. Both resets did. Batched and one-at-a-time suffix calls gave the same winners on all 44 tests. A separate one-thread implementation also agreed. This test was selected after inspection of the initial disagreements. It was repeated in clean Python environments on the same machine.

**Practical rule.** When output must match a reference, build its key/value cache from the start. Compare full token sequences under the same input schedule. Avoid assuming that a wider retry always improves agreement.

## The larger experiment

The study used SmolLM2-135M, SmolLM2-360M and Qwen3-0.6B, two ONNX Runtime versions and four prompts per model. Six runs repeated previously examined prompts. The 18 additional runs used three new prompts per model and version. Each version used the same model bytes and exact prompt IDs.

| Runs | Cases | Shared-history decisions | Disagreements | Retry recovered | Level 4 exact replies | Verified exact replies |
|---|---:|---:|---:|---:|---:|---:|
| Pilot | 6 | 832 | 15 | 14/15 | 1/6 | 6/6 |
| Additional | 18 | 1,152 | 36 | 10/36 | 2/18 | 18/18 |
| Combined | 24 | 1,984 | 51 | 24/51 | 3/24 | 24/24 |

Recomputing the whole prefix from an empty state returned the reference token in 51 of 51 observed disagreements. In separate free generation, the verifier made 523 calls and corrected 51 draft decisions. Its median ratio of elapsed time to direct level 0 was 1.34×. It was faster in 8 of the 24 runs. See [runs.csv](runs.csv) for individual timings.

The unit of comparison matters. A disagreement in a shared history is one decision. Complete replies can diverge after one different token. The decision counts are correlated across positions, prompts and runtime versions. These measurements test numerical agreement with a quantized level-0 reference. No inference about correctness of the text or population error rates follows from this sample.

## Check the supplied measurements

Run from this folder on Python 3.12. The first three commands only use the standard library. The last compiles a temporary C++17 program using g++.

```bash
python3.12 -S ../upstream/verify.py
python3.12 -S audit.py --out ../audit-copy
python3.12 -S audit_window.py --out ../audit-copy/window.csv
python3.12 -S scalar_check.py
```

Compare the regenerated CSV and JSON files to those here. The audit checks settings, exact prompt digests, token sequences, every recorded disagreement, eligibility, stop conditions, block rollback and earlier pilot evidence. It cannot recreate the model scores from hashes. For that, run inference.

## Rerun the experiments

Linux x86-64 with Python 3.12, venv, pip, Bash, g++ and libseccomp.so.2 is the tested environment. Setup requires access to PyPI and, for the larger runs, Hugging Face. The script creates separate environments for ONNX Runtime 1.27.0 and 1.32.0, with NumPy 2.3.5 and ONNX 1.24.0. During inference the launcher blocks socket creation and connection. It downloads models only for the chosen scope and checks each file's SHA-256 before use. Weights remain subject to their original terms.

Choose one scope and a new output directory. Relative destinations are resolved from this script’s directory. Prefer an absolute path outside the repository for local runs. Allow a few GB of free disk and ample free RAM for the full run. Run one job at a time, particularly for Qwen3.

```bash
# Operator control, unit tests and scalar comparison. No model download.
bash reproduce.sh quick "$HOME/edgeforge-quick"

# The control plus the 22-width study and alternate implementation. About 173 MiB of weights.
bash reproduce.sh focus "$HOME/edgeforge-focus"

# All experiments serially. About 1 GiB of weights. CPU time can exceed half an hour.
bash reproduce.sh full "$HOME/edgeforge-full"
```

The comparison writes comparison.json and reports changed token choices separately from different floating-point scores. Different CPU kernels may produce different results. If an early consistency check stops the script, retain the log and any raw files. Partial runs use a .partial suffix and are excluded from the audit. Repeat with a fresh output path. To finish a partially recorded model, pass experiment.py the same model key, pinned weights and a new output path, followed by `--resume-from PATH_TO_PARTIAL`. It checks the runtime and ordered prompt prefix before continuing and validates the complete record before publishing the local JSON file. See [the replication form](REPLICATION.md) for what to report.

## Data and implementation

| File | Purpose |
|---|---|
| [prompts.json](prompts.json) | Exact prompt IDs including chat formatting, prompt text and hashes. The SmolLM2 exports share one set. The three new texts use each family’s pilot wrapper. |
| [get_model.py](../upstream/get_model.py) | Model revisions, file locations and SHA-256. The adjacent baseline code comes from [EdgeForge v1.5.0-rc.1](https://github.com/rohandhar6824-debug/EdgeForge-AI/tree/v1.5.0-rc.1/upstream). |
| [experiment.py](experiment.py) | Paired CPU sessions, shared-history probes and free generation. The input weights stay fixed while the MatMulNBits activation setting varies. |
| [runs.csv](runs.csv) | Per-reply positions, disagreement counts, first difference, wall-clock seconds and number of verifier calls. Empty difference cells indicate identical sequences. |
| [events.csv](events.csv) | One row per disagreement. Positions are one-based. Empty probes were ineligible. |
| [results](results) | Model and runtime metadata, token arrays, raw probe winners, score differences, logit digests, proposal blocks and timings. Suffixes 127 and 132 denote runtime versions. |
| [summary.json](summary.json) | Separate pilot, new, combined and model/runtime counts plus a check against the original pilot scores. |
| [window.py](window.py) and [standalone.py](standalone.py) | Two implementations of the width sweep. The standalone version checks a fixed prefix and uses the live state at each boundary. |
| [witness.py](witness.py) and [scalar_check.cc](scalar_check.cc) | Two-column operator control and scalar reconstruction. Eight of 120 rows reversed ranking. All eight used level 4 with a large value in the same block. |
| [compare.py](compare.py) | Compare a second run to the supplied records, ignoring elapsed time. For example, use `python3.12 -S compare.py focus "$HOME/edgeforge-focus/results"`. |

## Interpreting the records

The **panel** function feeds both sessions the reference history. The candidate array stores a level-4 decision for each of those histories. Every probe discards its new state. The delta field is the score of the reference ID minus the score of the candidate ID. A third ID could win, so use the recorded argmax.

- **retry** processes the current input at level 0 with the level-4 history. **swap** does the reverse.
- **keys** and **values** replace the named portion of every layer with level-0 state, retain the other part from level 4 and run the current input at level 0.
- **last4**, **last16** and **last64** rebuild the last w input tokens at level 0. Eligibility starts at decision w, when the window includes the final prompt token. **full** starts from an empty state and processes the entire prefix in one batch.

The **level0**, **level4** and **block4** arrays come from separate generation runs that start from the prompt. In block4, level 4 proposes up to four tokens, and level 0 verifies them in a batch using its own history. At the first mismatch, the algorithm emits the verifier choice, drops the remaining proposals and trims both caches. The block log includes verified IDs after a rejection for inspection. Only the first used entries count. The algorithm adapts [speculative decoding](https://proceedings.mlr.press/v202/leviathan23a.html). Floating-point scores can depend on batch shape, so exact equivalence requires checking each deployment.

Times measure warm generation, including cache bookkeeping and excluding model setup. Each mode ran once per case in rotating order. Some CPU jobs overlapped. The environment reported Linux x86-64 and AMD EPYC 9V74. The Qwen3-1.27.0 sundial case ran after a workspace restart using the same CPU model and library versions. Its three preceding cases were recovered from the checkpoint. Performance comparisons need isolated repeated measurements.

## Scope of the claim

[Microsoft issue 29849](https://github.com/microsoft/onnxruntime/issues/29849) reports two specific examples. This work uses other prompts and exports. It does not test Phi-3.5 or explain the reported first-token Qwen3 difference. This study demonstrates a comparison hazard and evaluates a verifier on the listed inputs. A specific ONNX Runtime defect, a universal speedup and independent validation remain unestablished.
