#!/bin/bash
# SPDX-License-Identifier: MIT
# Builds the ollama-tr Linux arm64 archive inside ubuntu:24.04 (glibc 2.39; gcc 14 for the armv9.2 + SME CPU variants):
# Ollama v0.40.19 + patches 0001-0004, llama-server from the llama.cpp-tr r10 tree with the CUDA backend for sm_121 (DGX Spark, GB10),
# the host's CUDA 13.0 toolkit mounted read-only (Ollama's build bundles libcudart + libcublas into lib/ollama/cuda_v13), NCCL off.
# usage (arm64 host with Docker + /usr/local/cuda-13.0): GO_TGZ=<go1.26.x linux-arm64 tarball> ./build_linux_arm64.sh <work dir> <llama.cpp-tr r10 tree> [ollama git url]
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); P=$(cd "$HERE/../patches" && pwd)
W=$(mkdir -p "$1" && cd "$1" && pwd); LT=$(cd "$2" && pwd); SRC=${3:-https://github.com/ollama/ollama}; CUDA=${CUDA_DIR:-/usr/local/cuda-13.0}
OLLAMA_TAG=v0.40.19; OLLAMA_SHA=8ae8acb81afba9c3c67adf08190964eb7d1207ef; LT_TREE=daa0c72c621904da5e63c468a03a506ceda1ff31
[ "$(git -C "$LT" rev-parse HEAD^{tree})" = "$LT_TREE" ] && [ -z "$(git -C "$LT" status --porcelain)" ] || { echo "llama.cpp-tr tree is not r10 ($LT_TREE) or not clean"; exit 1; }
cd "$W"; [ -d ollama ] || git clone -q "$SRC" ollama; cd ollama
git fetch -q --tags "$SRC" 2>/dev/null || true; git checkout -q --detach "$OLLAMA_TAG"; [ "$(git rev-parse HEAD)" = "$OLLAMA_SHA" ] || { echo "ollama $OLLAMA_TAG != $OLLAMA_SHA"; exit 1; }
git reset -q --hard; git clean -qfdx -e build   # keep an earlier build dir of the same tree (incremental)
for f in "$P"/000*.patch; do git apply --index "$f"; echo "applied $(basename "$f")"; done
[ -d "$W/llama.cpp-tr" ] || git clone -q "$LT" "$W/llama.cpp-tr"; [ "$(git -C "$W/llama.cpp-tr" rev-parse HEAD^{tree})" = "$LT_TREE" ]
mkdir -p "$W/go" && tar -C "$W/go" --strip-components=1 -xzf "${GO_TGZ:?set GO_TGZ}"
cp "$HERE/NOTICE" "$HERE/README.txt" "$HERE/LICENSE-TR" "$W/"
docker run --rm ${DOCKER_OPTS:-} -v "$W:/w" -v "$CUDA:/usr/local/cuda:ro" --platform linux/arm64 "${IMAGE:-ubuntu:24.04}" bash -euxo pipefail -c '
  apt-get update -qq && apt-get install -y -qq git cmake build-essential gcc-14 g++-14 ca-certificates > /dev/null
  export PATH=/w/go/bin:/usr/local/cuda/bin:$PATH GOTOOLCHAIN=local GOCACHE=/w/gocache GOPATH=/w/gopath GOFLAGS="-trimpath -buildvcs=false"
  git config --global --add safe.directory "*"
  export OLLAMA_LLAMA_CPP_SOURCE=/w/llama.cpp-tr CC=gcc-14 CXX=g++-14 CUDAHOSTCXX=g++-14
  go version; cd /w/ollama
  cmake -B build -DCMAKE_BUILD_TYPE=Release -DOLLAMA_VERSION=0.40.19-tr-r10 -DOLLAMA_LLAMA_BACKENDS=cuda_v13 -DOLLAMA_MLX_BACKENDS= \
    -DCMAKE_CUDA_ARCHITECTURES=121 -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DGGML_CUDA_NCCL=OFF \
    -DOLLAMA_GO_OUTPUT=/w/ollama/ollama-tr -DCMAKE_C_FLAGS="-ffile-prefix-map=/w=/src" -DCMAKE_CXX_FLAGS="-ffile-prefix-map=/w=/src"
  cmake --build build -j '"${JOBS:-$(nproc)}"'
  N=ollama-tr-linux-arm64; Q=/w/$N; rm -rf $Q; mkdir -p $Q/lib
  cp -a /w/ollama/ollama-tr $Q/; cp -a build/lib/ollama $Q/lib/
  cp LICENSE $Q/LICENSE-ollama; cp /w/llama.cpp-tr/LICENSE $Q/LICENSE-llama.cpp; cp /w/LICENSE-TR /w/NOTICE /w/README.txt $Q/
  $Q/ollama-tr --version || true
  cd /w && tar czf $N.tar.gz $N && sha256sum $N.tar.gz
  chown -R '"$(id -u):$(id -g)"' /w'
