#!/usr/bin/env bash
# Run from the extracted kit. Provide a new working directory.
set -euo pipefail
kit=$(cd "$(dirname "$0")" && pwd)
mkdir "${1:?new workspace}"
cd "$1"
rev=bdba4a48782f90113e9588cc4894905dac774369
curl -fL --retry 3 "https://codeload.github.com/microsoft/onnxruntime/zip/$rev" -o ort.zip
unzip -q ort.zip
mv "onnxruntime-$rev" src
git -C src apply --no-index --check --whitespace=error "$kit/stream-w8.patch"
git -C src apply --no-index --whitespace=error "$kit/stream-w8.patch"
python "$kit/check_source.py" ort.zip src >source.json
curl -fL --retry 3 "https://github.com/protocolbuffers/protobuf/releases/download/v33.6/protoc-33.6-linux-x86_64.zip" -o protoc.zip
echo "44c6aeb3f494e4f8e46d283b05e087c47cf6369d  protoc.zip" | sha1sum -c -
unzip -q protoc.zip -d protoc
bash "$kit/configure.sh" "$PWD/src" "$PWD/build" -DONNX_CUSTOM_PROTOC_EXECUTABLE="$PWD/protoc/bin/protoc"
bash "$kit/build_pair.sh" src build lib
