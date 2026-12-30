# Replication record

Use one copy of this form per host. A conflicting result is useful. Keep the first complete log even if a repeat changes it. Do not include private prompts, usernames, hostnames, credentials or weights.

## Before measuring

- Record the code revision or archive digest, model checksum, operating system, architecture, CPU model and enabled instruction sets.
- Record Python, NumPy, ONNX, ONNX Runtime, execution provider, session thread counts, graph optimizations and any changes to the scripts.
- Choose the scope and document any deviations in advance. Keep the captured token IDs unchanged. Use a fresh results directory for every run.
- For a second implementation, start from the definitions below and keep the saved winners hidden until the measurements are complete. The provided standalone implementation is a cross-check from the same project.

## Primary check

Use the pinned SmolLM2-135M export and the queue prompt from prompts.json. Evaluate each runtime separately. Use level 0 greedy generation for 22 output tokens. Give both sessions those token IDs in order, starting with an empty cache on each side. Keep the input for the next call separate from the stored state.

At decision 23, record each session’s winner. For every integer width w from 1 through 22, start with the level-4 state after the prompt and the first 22 − w generated inputs. Feed the final w generated inputs at level 0, first in one call and then one token at a time from the same starting state. Discard both resulting caches. Finally run all prompt and generated inputs from an empty state at level 0 in one call.

| Measurement | 1.27.0 | 1.32.0 |
|---|---|---|
| First change in the 22-token reference prefix, if any | | |
| Incremental level-0 winner | | |
| Level-4 winner under the same token history | | |
| Batched widths giving the level-0 winner | | |
| Serial widths giving the level-0 winner | | |
| Full reset winner | | |
| Any recovered width followed by a lost width | | |
| Any subsequent recovery | | |
| One-thread versus two-thread differences | | |

Mark a changed prefix or missing disagreement explicitly. That is a different trajectory. If comparing identical inputs, run an additional *forced-prefix* diagnostic and label it separately. A width sweep has a loss of recovery if a shorter width returns the reference ID and a longer one fails under the same conditions. Record every width, even when the pattern differs.

## Further checks

- Report ranking changes in the 120 operator cases. Attach the score pairs and the outlier location for each change.
- For full runs, attach the two tables of cases and interventions, comparison.json and the model/runtime details. For each mismatch, report the one-based position, the two IDs and whether the prefixes already differed.
- Separate the original six pilots from the 18 additional runs. Do not count shared prefixes as independent samples.
- For performance, use one job at a time on an idle host. Warm each mode, rotate order and record multiple paired repeats. Report successful and failed comparisons, tokens emitted, peak memory, median and spread. Keep any timing study separate from the single measurements supplied here.

## Scope

Record the name or pseudonym of the replicator, date and any connection to the project, then state what was reproduced and what differed. Repeating the archived checks verifies the records. A fresh model run tests the observation. An external replication requires a separate investigator.

Testing [the original Microsoft examples](https://github.com/microsoft/onnxruntime/issues/29849) also requires the exact export files, model and external-data SHA-256 checksums, input IDs after templating, CPU details, decoding parameters, handling of past states and generation version. Record level 0 through 4 winners for Qwen3 at zero-based index 0 and Phi-3.5 at index 65 before evaluating any proposed fix. The present packet uses different cases.
