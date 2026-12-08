#!/bin/bash
# SPDX-License-Identifier: MIT
# One-line setup for Qwen4-35B-A3B (TR Quantisation, TR2.53-G) on an Apple silicon Mac with 16 GB or more:
#   curl -fsSL https://raw.githubusercontent.com/ternii-ai/tritq-vllm/main/mac/qwen4-35b.sh | bash
# Downloads the ready-built llama.cpp-tr and the model (30.9 GB, of which 14 GB is the n-gram embedding table that is read from the
# SSD a few rows per token) into ~/qwen4-35b-tr, checks every file's SHA-256, then starts a local chat server and opens it in your
# browser. Run the same line again to restart; finished downloads are kept, interrupted ones resume. Nothing is installed system-wide and
# nothing is sent anywhere: the model runs on this Mac only.
# On a Mac with less than 32 GB the experts stay on the SSD behind an expert cache; with 32 GB or more the model runs fully in memory.
# Options (environment variables): TR_DIR (install folder), TR_PORT (default 8080), TR_CACHE_MIB (expert cache below 32 GB, default 8400),
# TR_CTX (context window, default 4096), TR_THINK=1 (let the model think before answering; slower), TR_NO_START=1 (download only),
# TR_NGRAM=0 (turn off n-gram drafting, which is on by default: it speeds up answers that repeat text from the prompt, such as code edits).
# TR_SSD=1 (32 GB and up: use the expert cache anyway, keeping the experts on the SSD; uses about 13 GB instead of about 17 GB, and decodes slower).
# TR_OLLAMA=1 (macOS 14 or later: serve the model with ollama-tr, an unofficial build of Ollama that runs the
# TR models, instead of llama-server: the Ollama API on port 11435 (or TR_PORT), beside any normal Ollama install, which it does not touch;
# same drafting and expert-cache settings; no web page is opened).
# There is no MTP draft head for this model: in our tests Qwen4's MTP layer cost more time than it saved.
set -euo pipefail
{ # the whole script is one block, so a cut-off download of this file runs nothing

DIR=${TR_DIR:-$HOME/qwen4-35b-tr}
PORT=${TR_PORT:-8080}
CACHE=${TR_CACHE_MIB:-8400}
CTX=${TR_CTX:-4096}
REL=llama.cpp-tr-b11721-r12
BIN_URL=https://github.com/ternii-ai/tritq-vllm/releases/download/$REL/llama.cpp-tr-macos-arm64.tar.gz
BIN_SHA=986e2e268196bac46a0580d8f6997077b60edfaa6fa6b8105d9035b08f1dd102
HF=https://huggingface.co/Ternii/Qwen4-35B-A3B-TR2.53-G-GGUF/resolve/main
MODEL=Qwen4-35B-A3B-TR2.53-G
# name  size  sha256
FILES="
Qwen4-35B-A3B-TR2.53-G.gguf 30940458464 7be0ecdb01f4913036dcc44e976613205988dfaf7ea47f5a98d7b6c8b999eab9
"

OT_REL=ollama-tr-0.40.19-r10.1
OT_URL=https://github.com/ternii-ai/tritq-vllm/releases/download/$OT_REL/ollama-tr-macos-arm64.tar.gz
OT_SHA=ea9b8cb583aeb8d8ec806616c7060c91bb392acf2015c0f19f6a751d01b71569

say() { printf '\033[1m%s\033[0m\n' "$*"; }
die() { printf '\033[31mError: %s\033[0m\n' "$*" >&2; exit 1; }

# ---- checks ----
[ "$(uname -s)" = Darwin ] || die "this script is for macOS."
[ "$(uname -m)" = arm64 ] || die "this needs an Apple silicon Mac (M1 or later)."
OSV=$(sw_vers -productVersion); OSMAJ=${OSV%%.*}; OSMIN=$(echo "$OSV" | cut -d. -f2)
{ [ "$OSMAJ" -gt 13 ] || { [ "$OSMAJ" -eq 13 ] && [ "${OSMIN:-0}" -ge 3 ]; }; } || die "macOS 13.3 or later is needed (this Mac: $OSV)."
RAM_GB=$(( $(sysctl -n hw.memsize) / 1073741824 ))
[ "$RAM_GB" -ge 16 ] || die "this model needs a Mac with at least 16 GB of memory (this Mac: $RAM_GB GB)."
if [ -n "${TR_OLLAMA:-}" ]; then
  [ "$OSMAJ" -ge 14 ] || die "TR_OLLAMA=1 needs macOS 14 or later (this Mac: $OSV)."
fi
mkdir -p "$DIR/model"
NEED=0
while read -r n s h; do
  [ -n "$n" ] || continue
  [ -f "$DIR/model/$n.ok" ] && continue
  have=$(stat -f %z "$DIR/model/$n.part" 2>/dev/null || echo 0); NEED=$(( NEED + s - have ))
done <<< "$FILES"
FREE=$(( $(df -k "$DIR" | awk 'NR==2 {print $4}') * 1024 ))
[ "$FREE" -gt $(( NEED + 2000000000 )) ] || die "not enough free disk space: need about $(( (NEED + 2000000000) / 1000000000 )) GB in $DIR, have $(( FREE / 1000000000 )) GB."

sha_ok() { [ "$(shasum -a 256 "$1" | awk '{print $1}')" = "$2" ]; }

# ---- ollama-tr (TR_OLLAMA=1) ----
if [ -n "${TR_OLLAMA:-}" ] && [ ! -f "$DIR/$OT_REL.ok" ]; then
  say "Downloading ollama-tr ($OT_REL), an unofficial build of Ollama that runs the TR models..."
  curl -fL --retry 5 --retry-delay 5 -o "$DIR/ollama-tr.tar.gz" "$OT_URL"
  sha_ok "$DIR/ollama-tr.tar.gz" "$OT_SHA" || die "ollama-tr download failed its checksum; run the line again."
  rm -rf "$DIR/ollama-tr-macos-arm64"; tar xzf "$DIR/ollama-tr.tar.gz" -C "$DIR"; rm -f "$DIR/ollama-tr.tar.gz"
  xattr -dr com.apple.quarantine "$DIR/ollama-tr-macos-arm64" 2>/dev/null || true
  rm -f "$DIR"/ollama-tr-*.ok; touch "$DIR/$OT_REL.ok"
fi

# ---- llama.cpp-tr ----
if [ -z "${TR_OLLAMA:-}" ] && [ ! -f "$DIR/$REL.ok" ]; then
  say "Downloading llama.cpp-tr ($REL)..."
  curl -fL --retry 5 --retry-delay 5 -o "$DIR/llama.cpp-tr.tar.gz" "$BIN_URL"
  sha_ok "$DIR/llama.cpp-tr.tar.gz" "$BIN_SHA" || die "llama.cpp-tr download failed its checksum; run the line again."
  rm -rf "$DIR/llama.cpp-tr-macos-arm64"; tar xzf "$DIR/llama.cpp-tr.tar.gz" -C "$DIR"; rm -f "$DIR/llama.cpp-tr.tar.gz"
  xattr -dr com.apple.quarantine "$DIR/llama.cpp-tr-macos-arm64" 2>/dev/null || true
  rm -f "$DIR"/llama.cpp-tr-*.ok; touch "$DIR/$REL.ok"
fi

# ---- model ----
i=0; T=$(echo "$FILES" | grep -c .)
while read -r n s h; do
  [ -n "$n" ] || continue; i=$((i + 1))
  f="$DIR/model/$n"
  [ -f "$f.ok" ] && [ -f "$f" ] && continue
  say "Downloading model file $i of $T: $n ($(( s / 1000000000 )) GB)..."
  [ "$(stat -f %z "$f.part" 2>/dev/null || echo 0)" -gt "$s" ] && rm -f "$f.part"
  if [ "$(stat -f %z "$f.part" 2>/dev/null || echo 0)" != "$s" ]; then
    until curl -fL --retry 10 --retry-delay 10 -C - -o "$f.part" "$HF/$n?download=true"; do
      say "Download interrupted; retrying in 20 s (Ctrl-C to stop; running the line again resumes)."; sleep 20
    done
  fi
  [ "$(stat -f %z "$f.part")" = "$s" ] || { rm -f "$f.part"; die "$n has the wrong size; run the line again."; }
  printf 'Checking %s...\n' "$n"
  sha_ok "$f.part" "$h" || { rm -f "$f.part"; die "$n failed its checksum and was removed; run the line again."; }
  mv "$f.part" "$f"; touch "$f.ok"
done <<< "$FILES"

[ -n "${TR_NO_START:-}" ] && { say "Download complete: $DIR"; exit 0; }

# ---- start under ollama-tr (TR_OLLAMA=1) ----
# ollama-tr serves the Ollama API (port 11435 unless TR_PORT is set) beside any normal Ollama install; its models live in
# $DIR/ollama-models, where the downloaded files are hard-linked as Ollama's blobs (no second copy on disk; OLLAMA_NOPRUNE=1 stops
# Ollama from removing those links at start-up before the model is created). OLLAMA_NO_CLOUD=1: no calls to ollama.com.
ollama_start() {   # ollama_start <model name> <Modelfile text> <env...>
  local NAME=$1 MFT=$2; shift 2
  local OPORT=${TR_PORT:-11435} OT="$DIR/ollama-tr-macos-arm64/ollama-tr" OM="$DIR/ollama-models"
  if lsof -nP -iTCP:"$OPORT" -sTCP:LISTEN > /dev/null 2>&1; then die "port $OPORT is in use (ollama-tr already running?). Stop it, or set TR_PORT."; fi
  mkdir -p "$OM/blobs"
  while read -r n s h; do [ -n "$n" ] && ln -f "$DIR/model/$n" "$OM/blobs/sha256-$h"; done <<< "$FILES"
  printf '%s\n' "$MFT" > "$DIR/model/Modelfile"
  local OENV=(OLLAMA_HOST="127.0.0.1:$OPORT" OLLAMA_MODELS="$OM" OLLAMA_NOPRUNE=1 OLLAMA_NO_CLOUD=1); [ "${TR_NGRAM:-1}" != 0 ] && OENV+=(OLLAMA_TR_SPEC_TYPE=ngram-mod)
  env "$@" "${OENV[@]}" "$OT" serve > "$DIR/ollama.log" 2>&1 &
  SP=$!
  caffeinate -ims -w $SP &
  trap 'kill $SP 2>/dev/null; wait $SP 2>/dev/null; echo; say "Stopped."; exit 0' TERM INT
  until curl -s -m 2 "http://127.0.0.1:$OPORT/api/version" | grep -q version; do
    kill -0 $SP 2>/dev/null || { tail -20 "$DIR/ollama.log"; die "ollama-tr stopped while starting (log: $DIR/ollama.log)."; }
    sleep 1
  done
  (cd "$DIR/model" && env "${OENV[@]}" "$OT" create "$NAME" -f Modelfile > "$DIR/ollama-create.log" 2>&1) || { tail -5 "$DIR/ollama-create.log"; die "ollama-tr could not create $NAME (log: $DIR/ollama-create.log)."; }
  say "Ready: Ollama API at http://127.0.0.1:$OPORT, model $NAME (log: $DIR/ollama.log). Press Ctrl-C here to stop."
  say "Chat in another terminal:  OLLAMA_HOST=127.0.0.1:$OPORT \"$OT\" run $NAME --think=false"
  say "Apps that talk to Ollama (e.g. Open WebUI): use http://127.0.0.1:$OPORT and the model $NAME."
  wait $SP; exit 0
}

# ---- start ----
if [ -z "${TR_OLLAMA:-}" ] && lsof -nP -iTCP:"$PORT" -sTCP:LISTEN > /dev/null 2>&1; then die "port $PORT is in use (another server running?). Stop it, or set TR_PORT."; fi
RS=(--reasoning off); [ -n "${TR_THINK:-}" ] && RS=()
# n-gram drafting: guesses the next tokens from text already in the conversation and has the model check them in one batch
# (it changes outputs slightly; it helps answers that repeat the prompt, such as code edits, and does nothing for new text)
NG=(); [ "${TR_NGRAM:-1}" != 0 ] && NG=(--spec-type ngram-mod)
if [ "$RAM_GB" -lt 32 ] || [ "${TR_SSD:-0}" = 1 ]; then
  # below 32 GB the model does not fit the GPU's default memory budget, so the experts stay on the SSD behind a cache (TR_SSD=1 forces this)
  MOE=(LLAMA_MOE_SSD=1 LLAMA_MOE_CACHE_MIB="$CACHE" LLAMA_MOE_CACHE_MAX_BATCH=512 LLAMA_MOE_ASYNC=1 GGML_SCHED_COPY_CB_FIRST=1)
  say "Starting the model with the experts on the SSD ($RAM_GB GB Mac${TR_SSD:+, TR_SSD=$TR_SSD}). Close other large apps first: it uses about 13 GB."
else
  MOE=()
  say "Starting the model fully in memory ($RAM_GB GB Mac)."
fi
if [ -n "${TR_OLLAMA:-}" ]; then
  ollama_start olm-qwen4-35b-a3b-tr2.53-g "FROM ./$MODEL.gguf
PARAMETER num_ctx $CTX" ${MOE[@]+"${MOE[@]}"}
fi
say "The first answer takes a little longer while macOS reads the model from the SSD. Press Ctrl-C here to stop."
cd "$DIR/llama.cpp-tr-macos-arm64"
env ${MOE[@]+"${MOE[@]}"} \
  ./llama-server -m "$DIR/model/$MODEL.gguf" -c "$CTX" -fa on --jinja -np 1 ${RS[@]+"${RS[@]}"} ${NG[@]+"${NG[@]}"} \
  --host 127.0.0.1 --port "$PORT" > "$DIR/server.log" 2>&1 &
SP=$!
# keep the Mac and its GPU awake while the server runs (without this the GPU clocks down and decode is much slower)
caffeinate -ims -w $SP &
trap 'kill $SP 2>/dev/null; wait $SP 2>/dev/null; echo; say "Stopped."; exit 0' TERM
# Ctrl-C already reaches the server (same process group); a second signal makes it abort mid-cleanup, so signal it only if it is still running after 20 s
trap 'for i in $(seq 40); do kill -0 $SP 2>/dev/null || break; sleep 0.5; done; kill -0 $SP 2>/dev/null && kill $SP 2>/dev/null || true; wait $SP 2>/dev/null || true; echo; say "Stopped."; exit 0' INT
until curl -s -m 2 "http://127.0.0.1:$PORT/health" | grep -q '"ok"'; do
  kill -0 $SP 2>/dev/null || { tail -20 "$DIR/server.log"; die "the server stopped while loading (log: $DIR/server.log)."; }
  sleep 2
done
say "Ready: http://127.0.0.1:$PORT (log: $DIR/server.log)"
open "http://127.0.0.1:$PORT" 2>/dev/null || true
wait $SP
}
