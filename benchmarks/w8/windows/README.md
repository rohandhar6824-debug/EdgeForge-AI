# Quantivraxis AI · Windows x64 experiment

The [source patch](portable-w8.patch) adds an MSVC x64 build path for the single-row W8 kernel and uses ONNX Runtime's CPU feature detection. Apply it **in place of** the Linux-only 3.0 patch, after the 2.0 baseline. This is research code. The [3.0 Linux results](../v3/README.md) are separate.

## Isolated arithmetic check

On Windows x64, with Visual Studio 2022 C++ build tools, an AVX2 processor and Python 3.12, run from this folder.

```powershell
py -3.12 -B probe.py windows-kernel.json
```

The probe extracts the kernel from the patch, builds a temporary DLL with MSVC, checks CPU support, then compares 1,600 float results with a scalar reference in 400 cases. It checks the output guards. It records the processor name and the operating system. It does not build all of ONNX Runtime, time model inference or establish a result on a different processor.

The machine requested in [ONNX Runtime issue #34150](https://github.com/microsoft/onnxruntime/issues/34150) is a Windows Intel Core i5-9400F without VNNI. A generic hosted Windows runner may have a different CPU.

## Run all six ONNX Runtime comparisons

Use Windows x64, Python 3.12 with the Python launcher and Visual Studio C++ x64 build tools. Keep this directory alongside the [v3 headers](../v3/include/). Run from PowerShell in this directory.

```powershell
.\run-windows.cmd
```

The script creates a temporary Python environment, installs the pinned wheels, runs the rejection tests and the arithmetic check, then builds a local CPU custom operator DLL. It writes `windows-kernel.json` and `windows-ort.json` here. Nothing is uploaded. The two files include the processor name. On Linux, install the same requirements in a virtual environment and run `python -B benchmark.py linux-ort.json` with GCC available.

The benchmark loads the DLL into the stock 1.31.1 wheel. It uses the C interface from the adjacent headers and requests API 31. This makes the arithmetic testable on Windows without building the whole runtime. A successful run verifies the adapter. A separate native build is needed to validate dispatch in the patched runtime.

- For M = 1, the DLL calls the same four-output AVX2 kernel as the patch, with no expanded matrix.
- For M = 197, a custom operator unpacks consecutive blocks with AVX2 and hands a temporary 9 MiB matrix to ONNX Runtime Gemm. The dynamic input dependency prevents constant folding. This is a separate implementation of the streaming idea in the 2.0 patch. No permanent FP32 weight cache is required.
- The graph adapter accepts only a single static symmetric W8 node, FP32 activations and scales, 32-value blocks, levels 0 or 1, output width divisible by four and up to 16 MiB of expanded weights. Unsupported graphs are rejected. It keeps the input model unchanged. Use only with trusted test models.

The seed, generation order, shapes, 30 warmups and 200 timed calls follow [the issue](https://github.com/microsoft/onnxruntime/issues/34150). Sessions use one inter-op thread and either one or six intra-op threads. Test order reverses between thread counts. The FP32 comparison uses the same dequantized weights as W8. The original issue timed the pre-quantization matrix. Each level has its own stock session. Both transformations must yield the same graph, so one candidate session serves both comparisons. Times include the Python session call and output allocation. Startup is reported separately.

The test requires exact output bytes against both stock W8 levels and normalized maximum error at most 0.00001 against NumPy. Inspect all six rows, both speed ratios and the CPU name. The OS and processor flag compares labels only. A hosted VM may have fewer than six hardware threads. A passed test confirms correctness on those inputs. It sets no minimum speed threshold.
