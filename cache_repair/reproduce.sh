#!/usr/bin/env bash
# Run from Linux or WSL 2. The output path must be new. No system packages are changed.
set -euo pipefail
cd -- "$(dirname -- "$0")"
mode="${1:-quick}"
case "$mode" in quick|focus|full) ;; *) echo 'Use quick, focus or full.' >&2; exit 2;; esac
dest="${2:-./new-run}"
if [ -e "$dest" ]; then echo "Choose an unused output directory: $dest" >&2; exit 2; fi
mkdir -p "$dest"
dest=$(realpath "$dest")
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MALLOC_ARENA_MAX=2 MALLOC_MMAP_THRESHOLD_=1048576
base=$(realpath ../upstream)
mkdir -p "$dest/models" "$dest/results"
python3.12 -S scalar_check.py results/witness-{127,132}.json
if [[ "$mode" != quick ]]; then
    (cd "$dest/models"; python3.12 -S "$base/get_model.py" smol)
fi
if [[ "$mode" == full ]]; then
    for key in s360 qwen; do
        (cd "$dest/models"; python3.12 -S "$base/get_model.py" "$key")
    done
fi
for suffix in 127 132; do
    version="1.${suffix:1}.0"
    envdir="$dest/ort-$suffix"
    python3.12 -m venv "$envdir"
    py="$envdir/bin/python"
    "$py" -m pip install --disable-pip-version-check --only-binary=:all: "numpy==2.3.5" "onnx==1.24.0" "onnxruntime==$version"
    "$py" "$base/offline.py" -m unittest -v
    "$py" "$base/offline.py" witness.py > "$dest/results/witness-$suffix.json"
    if [[ "$mode" != quick ]]; then
        "$py" "$base/offline.py" standalone.py "$dest/models/smol.onnx" > "$dest/results/serialcheck-$suffix.json"
        "$py" "$base/offline.py" window.py "$dest/models/smol.onnx" "$dest/results/window-$suffix.json"
    fi
    if [[ "$mode" == full ]]; then
        for key in smol qwen s360; do
            "$py" "$base/offline.py" experiment.py "$key" "$dest/models/$key.onnx" "$dest/results/$key-$suffix.json"
        done
    fi
done
python3.12 -S scalar_check.py "$dest"/results/witness-*.json
if [[ "$mode" != quick ]]; then
    python3.12 -S audit_window.py --results "$dest/results" --out "$dest/window.csv"
fi
if [[ "$mode" == full ]]; then
    python3.12 -S audit.py --results "$dest/results" --out "$dest/summary"
fi
python3.12 -S compare.py "$mode" "$dest/results" | tee "$dest/comparison.json"
