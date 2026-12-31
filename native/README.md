# Quantivraxis CPU extension

Compile from the project root with Python 3.12, Linux and a C++17 compiler.

```bash
python -S build.py
python -S build.py --scalar
```

The shared object registers two float32 CPU operators in domain ai.quantivraxis, version 1. The loader uses the ONNX Runtime API table supplied by the running process. This avoids linking a second copy of the runtime. Version 1.32.0 is pinned. The release includes source code only.

## PackParts

The input must have two or three positive dimensions and a complete final dimension of 32- or 128-value blocks. For each block x, compute s = max(abs(x)) / 127. Use one when the calculated step is zero. The first part is h = round(x / s) × s with ties to even. The second is x − h. The operation stacks both parts along dimension zero. An input shaped [1, L, K] becomes [2, L, K].

On x86-64 with AVX2 the extension uses eight-lane float32 operations. The default binary checks CPU support at runtime. The second build exercises the scalar path independently. Both builds disable fast math and fused multiply-add contraction. The input contract assumes finite values under default rounding. This code was exercised on the pinned models and Linux x86-64.

## SumParts

The first dimension must be even. The operation adds the two equally sized halves and restores the original leading dimension. A single output allocation replaces the separate split and add operations. This rewrite is appropriate for the audited bias-free matrix multiplications. A fused bias or nonlinear activation would change the algebra.

## Lifetime and validation

The shared library owns the operator domain. Each instance holds an immutable function pointer and block size. The kernels allocate no temporary tensors. The implementation rejects ranks, block sizes, incomplete feature blocks or sizes outside the supported range. The tests run the default and scalar paths against a NumPy implementation and check the complete quantized path against the previous graph on a controlled example.

## Third-party files

The three headers are unchanged from [ONNX Runtime v1.32.0](https://github.com/microsoft/onnxruntime/tree/v1.32.0/include/onnxruntime/core/session). Their Git blob IDs were checked against the upstream repository. See ONNXRUNTIME-LICENSE.txt for the original MIT notice.

| Header | Git blob |
|---|---|
| onnxruntime_c_api.h | dd778fd3e4f3e9bdd005ca2ed9d388ca28372a4c |
| onnxruntime_ep_c_api.h | a6efd52362e5479928fd0116e7146e32fe4ce776 |
| onnxruntime_error_code.h | 732fcd7a82eaa0208c7c97aa5f2fb2b0c694456f |
