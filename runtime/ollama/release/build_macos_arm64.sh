#!/bin/bash
# SPDX-License-Identifier: MIT
# Builds the ollama-tr macOS arm64 archive: Ollama v0.40.19 + patches 0001-0004 (this folder's ../patches), with its llama-server built
# from the llama.cpp-tr r10 source tree (OLLAMA_LLAMA_CPP_SOURCE; Metal embedded, statically linked). Deployment target macOS 14.0 for every binary (Go/cgo link included),
# as in Ollama's own scripts/build_darwin.sh; the script fails if any Mach-O in the archive needs a newer macOS.
# usage: GO=<go 1.26.x bin dir> ./build_macos_arm64.sh <work dir> <llama.cpp-tr r10 tree (git tree daa0c72c)> [ollama git url or local clone]
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); P=$HERE/../patches
W=$(mkdir -p "$1" && cd "$1" && pwd); LT=$(cd "$2" && pwd); SRC=${3:-https://github.com/ollama/ollama}
OLLAMA_TAG=v0.40.19; OLLAMA_SHA=8ae8acb81afba9c3c67adf08190964eb7d1207ef; LT_TREE=daa0c72c621904da5e63c468a03a506ceda1ff31
VER=0.40.19-tr-r10; N=ollama-tr-macos-arm64
[ "$(git -C "$LT" rev-parse HEAD^{tree})" = "$LT_TREE" ] && [ -z "$(git -C "$LT" status --porcelain)" ] || { echo "llama.cpp-tr tree is not r10 ($LT_TREE) or not clean"; exit 1; }
export PATH=${GO:?set GO to a Go 1.26 bin dir}:$PATH GOTOOLCHAIN=local GOCACHE=$W/gocache GOPATH=${GOPATH:-$W/gopath} GOFLAGS="-trimpath -buildvcs=false"
go version
cd "$W"; [ -d ollama ] || git clone -q "$SRC" ollama; cd ollama
git fetch -q --tags "$SRC" 2>/dev/null || true; git checkout -q --detach "$OLLAMA_TAG"; [ "$(git rev-parse HEAD)" = "$OLLAMA_SHA" ] || { echo "ollama $OLLAMA_TAG != $OLLAMA_SHA"; exit 1; }
git reset -q --hard; git clean -qfdx -e build
for f in "$P"/000*.patch; do git apply --index "$f"; echo "applied $(basename "$f")"; done
export OLLAMA_LLAMA_CPP_SOURCE=$LT MACOSX_DEPLOYMENT_TARGET=14.0
export CGO_CFLAGS="-O3 -mmacosx-version-min=14.0" CGO_CXXFLAGS="-O3 -mmacosx-version-min=14.0" CGO_LDFLAGS="-mmacosx-version-min=14.0"
cmake -B build -DCMAKE_BUILD_TYPE=Release -DOLLAMA_VERSION=$VER -DOLLAMA_MLX_BACKENDS= -DCMAKE_OSX_DEPLOYMENT_TARGET=14.0 -DOLLAMA_GO_OUTPUT="$W/ollama/ollama-tr"
cmake --build build -j
# archive: ollama-tr + lib/ollama/llama-server (+ licences)
Q=$W/$N; rm -rf "$Q"; mkdir -p "$Q/lib/ollama"
cp -a "$W/ollama/ollama-tr" "$Q/"
cp -a build/lib/ollama/. "$Q/lib/ollama/"   # Ollama's installed payload: llama-server, llama-quantize, llama.cpp + vendor licences
cp LICENSE "$Q/LICENSE-ollama"; cp "$LT/LICENSE" "$Q/LICENSE-llama.cpp"; cp "$HERE/LICENSE-TR" "$Q/LICENSE-TR"; cp "$HERE/NOTICE" "$HERE/README.txt" "$Q/"
codesign -s - -f "$Q/ollama-tr" "$Q/lib/ollama/llama-server" "$Q/lib/ollama/llama-quantize"
# every Mach-O must run on macOS 14.0
for f in "$Q/ollama-tr" "$Q"/lib/ollama/*; do
  file "$f" | grep -q Mach-O || continue
  m=$(otool -l "$f" | awk '/LC_BUILD_VERSION/{b=1} b&&/minos/{print $2; exit}'); echo "minos $m $(basename "$f")"
  [ -n "$m" ] || { echo "$f has no LC_BUILD_VERSION minos"; exit 1; }
  [ "$(printf '%s\n14.0\n' "$m" | sort -V | tail -1)" = 14.0 ] || { echo "$f needs macOS $m (> 14.0)"; exit 1; }
done
"$Q/ollama-tr" --version || true
(cd "$W" && COPYFILE_DISABLE=1 tar czf "$N.tar.gz" "$N" && shasum -a 256 "$N.tar.gz")
