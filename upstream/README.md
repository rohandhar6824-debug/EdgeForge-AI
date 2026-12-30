# Cache replay for ONNX Runtime issue 29849

Rohan Dhar · Reproducibility package · Prepared with ChatGPT and Codex assistance

The diagnostic separates the arithmetic that produced the stored key/value (KV) tensors from the arithmetic used at the next decoding step. It loads two CPU sessions from the same verified ONNX model and changes only MatMulNBits accuracy_level. It leaves the original output projection intact. It requires no custom operators or tokenizer.

## Reproduce

Use Linux x86-64, Python 3.12 and libseccomp.so.2. The first command reads the saved evidence without downloading a model. The installation and download commands require network access.

```bash
python -S verify.py
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.3.5 onnx==1.24.0 onnxruntime==1.32.0
python -S get_model.py qwen
python offline.py kv_replay.py qwen.onnx > local-qwen.json
```

Use a second virtual environment for the 1.27.0 run and reuse the file. For the smaller models, use smol or s360 for both the download key and filename stem. get_model.py pins all three ONNX Community exports by repository revision and SHA-256. Downloaded weights remain subject to the original terms. Only the saved JSON evidence and scripts are shipped.

## Read the results

Qwen3 uses the scheduling prompt in qwen.json with a 32-token limit. The two SmolLM2 models share the story prompt in prompt.json with a 192-token limit. Positions are one-based. Greedy level 0 supplies the same token history to each session, which updates its own cache. The candidate array contains local decisions under those common histories. After a disagreement it is not a free-running reply.

At each disagreement, the script retries the same current input with the two histories crossed. It discards the new states from these extra calls. The row denotes the accuracy level that produced the previous cache. The column denotes the level used for the current token. Delta is the logit for the reference token minus the logit for the candidate. The winner is stored independently and could be a third token.

### Qwen3-0.6B · ONNX Runtime 1.32.0 · generated token 28

| Cache | Current level 0 | Current level 4 |
|---|---|---|
| Level 0 | 279 (+0.017477) | 8580 (−0.019876) |
| Level 4 | 8580 (−0.093977) | 8580 (−0.016493) |

The 69 input tokens and 27 generated tokens through the prior step were identical. The cache held 95 positions and the current call consumed one token. Retrying the last step at level 0 with the level-4 cache still returned 8580. A verifier targeting exact agreement with the incremental reference may need a separate history. The same Qwen3 prompt had zero mismatches in the first 32 positions on 1.27.0 here.

| Model | 1.27.0 differences | 1.32.0 differences |
|---|---|---|
| SmolLM2-135M | 52, 96, 124 | 72, 88, 96 |
| SmolLM2-360M | 3, 128, 167, 168 | 3, 44, 81, 168 |
| Qwen3-0.6B | None in 32 | 28 |

The samples were chosen to investigate discrepancies, so they cannot estimate failure rates. These runs use different prompts and exports from the original issue. This observation does not identify a faulty kernel or establish a release regression. A different CPU may give different rankings. verify.py checks the shipped data and is deliberately independent of runtime version-specific output assertions in the live script.

See [the issue discussion](https://github.com/microsoft/onnxruntime/issues/29849) for context.
