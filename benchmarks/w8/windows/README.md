# Quantivraxis AI · Windows x64 experiment

The [source patch](portable-w8.patch) adds an MSVC x64 build path for the single-row W8 kernel and uses ONNX Runtime's CPU feature detection. Apply it **in place of** the Linux-only 3.0 patch, after the 2.0 baseline. This is research code. The [3.0 Linux results](../v3/README.md) are separate.

## Isolated arithmetic check

On Windows x64, with Visual Studio 2022 C++ build tools, an AVX2 processor and Python 3.12, run from this folder.

```powershell
py -3.12 -B probe.py windows-kernel.json
```

The probe extracts the kernel from the patch, builds a temporary DLL with MSVC, checks CPU support, then compares 1,600 float results with a scalar reference in 400 cases. It checks the output guards. It records the processor name and the operating system. It does not build all of ONNX Runtime, time model inference or establish a result on a different processor.

The machine requested in [ONNX Runtime issue #34150](https://github.com/microsoft/onnxruntime/issues/34150) is a Windows Intel Core i5-9400F without VNNI. A generic hosted Windows runner may have a different CPU.
