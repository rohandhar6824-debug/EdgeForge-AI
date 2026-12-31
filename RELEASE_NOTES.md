# Quantivraxis AI v1.5.0-rc.1

Experimental CPU inference release for Python 3.12 and Linux x86-64.

## What changed

- Added an optional verifier that saves its own level-0 cache and processes only newly added tokens when a second check is needed.
- Added a two-step SmolLM2-135M demo that runs without compiling the C++ extension.
- Added six prompts, four model exports, 24 new replies, 96 paired timing observations, and a follow-up on every new level-4 disagreement.
- Included an offline report, a standard-library audit and automated tests for cache reuse, request isolation, corrupted evidence and interrupted verification.

## Findings

Of 15 level-4 disagreements, 9 remained after a last-step retry. Rebuilding the entire prefix recovered all 15 reference tokens. The C++ path agreed on all 768 new decisions. The longer v1.4 sample included a native disagreement.

Cached replay used 44.8% less total verification time than full replay when forced to check every eight decisions. None of the new short replies automatically triggered verification. No improvement in overall generation time was established.

## Start here

Run `python -S audit15.py` from the source directory to review the saved records. See the [README](README.md) for the small live demo, platform requirements and caveats. This project is independent of ONNX Runtime.
