#!/bin/bash
# SPDX-License-Identifier: MIT
# One-line setup for Qwen3.8-Flash-Next (TR Quantisation) on an Apple silicon Mac with 16 GB or more:
#   curl -fsSL https://raw.githubusercontent.com/ternii-ai/tritq-vllm/main/mac/qwen38-16gb.sh | bash
# Downloads the ready-built llama.cpp-tr and the model (about 75 GB, 90 GB once unpacked) into ~/qwen38-tr, checks every file's SHA-256,
# then starts a local chat server and opens it in your browser. Run the same line again to restart; finished downloads are kept,
# interrupted ones resume. Nothing is installed system-wide and nothing is sent anywhere: the model runs on this Mac only.
# How it runs depends on this Mac's memory: below 48 GB the experts stay on the SSD behind a cache of about 6,600 MiB (smaller for
# contexts above 32k) and 8 of the 10 routed experts are used per token; 48-63 GB: 22,000 MiB cache, all 10 experts;
# 64-127 GB: 35,000 MiB cache, all 10 experts;
# 128 GB and up: the whole model in memory, all 10 experts.
# Options (environment variables): TR_DIR (install folder), TR_PORT (default 8080), TR_CACHE_MIB (expert cache; forces the SSD mode),
# TR_CTX (context window, default 32768; up to 262144), TR_THINK=1 (let the model think before answering; slower), TR_NO_START=1 (download only),
# TR_NGRAM=0 (turn off n-gram drafting, which is on by default: it speeds up answers that repeat text from the prompt, such as code edits),
# TR_MTP=0 (128 GB Macs only: turn off MTP drafting and skip its 2.7 GB download; on by default there: a small multi-token-prediction head
# drafts the next token), TR_FAST=0 (128 GB Macs only: turn off the host speed-ups, on by default there; same answers either way).
# TR_PACKED=0 (download the 90 GB of plain GGUF files instead of the 75 GB packed download; the files end up the same either way).
# TR_OLLAMA=1 (serve the model with ollama-tr, an unofficial build of Ollama that runs the TR models, instead of llama-server: the Ollama
# API on port 11435 (or TR_PORT), beside any normal Ollama install; same drafting and expert-cache settings; no web page is opened).
set -euo pipefail
{ # the whole script is one block, so a cut-off download of this file runs nothing

DIR=${TR_DIR:-$HOME/qwen38-tr}
PORT=${TR_PORT:-8080}
CTX=${TR_CTX:-32768}
REL=llama.cpp-tr-b11721-r11
BIN_URL=https://github.com/ternii-ai/tritq-vllm/releases/download/$REL/llama.cpp-tr-macos-arm64.tar.gz
BIN_SHA=7295afcde38c16e6467b25cdcbd155b6579db1d058d3602012231bdcccee689f
HF=https://huggingface.co/Ternii/Qwen3.8-Flash-Next-TR2.31-G-GGUF/resolve/main
MODEL=Qwen3.8-Flash-Next-TR2.31-G
# name  size  sha256
FILES="
Qwen3.8-Flash-Next-TR2.31-G-00001-of-00008.gguf 2276151520 c05ce4861f626550581bc45d587a7f23b3e4d1124d3a3466081e6e756938f124
Qwen3.8-Flash-Next-TR2.31-G-00002-of-00008.gguf 35200169152 3a542dae48de68e443f2830cd081148a8298498bce178d614f33ae216e4a9022
Qwen3.8-Flash-Next-TR2.31-G-00003-of-00008.gguf 9712996704 f2b7e7dbed9990754ad980f6d63a948e2a29b5d5f902e0ca257c2762c833a8c5
Qwen3.8-Flash-Next-TR2.31-G-00004-of-00008.gguf 9724274016 55ccb38251247de3ba3e59a514ff65147928b32cb422dacd56504c196f0d55e8
Qwen3.8-Flash-Next-TR2.31-G-00005-of-00008.gguf 9719729728 82ed8c32ca773b3e0da3304193a6dca15836435bf48d456bfccc679119906eb7
Qwen3.8-Flash-Next-TR2.31-G-00006-of-00008.gguf 9665151104 5e33924c0f22e192dc1168bb96e25878517cda244b78117e3f1542cd25a73c91
Qwen3.8-Flash-Next-TR2.31-G-00007-of-00008.gguf 9687572416 29236756f165e5159f2443b5ecab2af1d5fc7292babb19626135da2b1615a740
Qwen3.8-Flash-Next-TR2.31-G-00008-of-00008.gguf 3791556448 84a0cdc9a06010aedacd2801c1183e65ac128e85d10e09623ef31f577e0290bf
Qwen3.8-Flash-Next-TR2.31-G.trpw 120680652 79cc1c8258622362688196b1832bd352339d4c3b51e152126888a23aaa866ddf
"
# MTP drafting (128 GB and up, whole model in memory): Qwen's own multi-token-prediction layer (Q4_K_M) with this model's embedding and
# output head, as a separate file. Not used with the experts on the SSD (below 128 GB): there each check reads extra experts and it is slower.
MTP=""
if [ "$(( $(sysctl -n hw.memsize) / 1073741824 ))" -ge 128 ] && [ -z "${TR_CACHE_MIB:-}" ] && [ "${TR_MTP:-1}" != 0 ]; then
  MTP=$MODEL-MTP-Q4_K_M.gguf
  FILES="$FILES$MTP 2701776192 d37fb5f2086f7dce3ebf17faffd17feb08846c0acc7f030660fc105b8ab07d94
"
fi

# Smaller download: the eight GGUF files are also published packed, losslessly (75 GB instead of 90 GB). A small tool, tr-expand
# (checked by its SHA-256 like every other download), turns each packed file back into the same GGUF on this Mac, checks the result
# against the SHA-256 in the list above, and deletes the packed file. If any step fails, that file is downloaded as the plain GGUF
# instead. Shard 2 first and shard 1 last: at most the finished model + 1.9 GB on disk while unpacking.
PK_TOOL=tr-expand-macos-arm64
PK_TOOL_SHA=bea628183c8f3afb80e1264dd2b884d6414213b3dc154e6822bf0a6162e705af
# GGUF name  packed size  packed sha256  (the packed file is packed/<GGUF name>.trpack)
PACKED="
Qwen3.8-Flash-Next-TR2.31-G-00002-of-00008.gguf 30000377288 376aeca85ca8bff16b73be9a54ffefe22c06faede086e9266fb3733bcc9082f8
Qwen3.8-Flash-Next-TR2.31-G-00003-of-00008.gguf 8013213335 26e1f8457beccc82c0ef8b090c7ec4b289a945e273867b856865b4271c6911c1
Qwen3.8-Flash-Next-TR2.31-G-00004-of-00008.gguf 8016338021 52768dfbf46b1b191ac90905db550456762b738a34638cb24f934269f9d39212
Qwen3.8-Flash-Next-TR2.31-G-00005-of-00008.gguf 8012082102 4a1bab15303a83f81eff264e320b4d17e450e037c740f14d15a21756b3e4ccb9
Qwen3.8-Flash-Next-TR2.31-G-00006-of-00008.gguf 7950833517 db99e21bf4e44d52143dccc08f542b659b6a4c8040aa3062aaebd3494b4a4402
Qwen3.8-Flash-Next-TR2.31-G-00007-of-00008.gguf 7965125263 0af7c3d5f9a95af3b7dc4ebfc06c700654e51d711993f946d10ea127b9265bb9
Qwen3.8-Flash-Next-TR2.31-G-00008-of-00008.gguf 3266179268 40e70c3404f3c3fe4bf1c75d8936fb1eb609d779e10304d5c5a5f3e2682606de
Qwen3.8-Flash-Next-TR2.31-G-00001-of-00008.gguf 1858697200 5fe0e9d2dad240103232efa3e17041424b6e57cf9e52bede970394d40772696a
"
[ "${TR_PACKED:-1}" = 0 ] && PACKED=""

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
if [ -n "${TR_OLLAMA:-}" ]; then [ "$OSMAJ" -ge 14 ] || die "TR_OLLAMA=1 needs macOS 14 or later (this Mac: $OSV)."; fi
mkdir -p "$DIR/model"
rm -f "$DIR"/model/*.tr-expand-tmp   # an unpack that was cut off starts again from the beginning
fsize() { stat -f %z "$1" 2>/dev/null || echo 0; }
in_packed() { [ -n "$PACKED" ] && echo "$PACKED" | awk -v n="$1" '$1 == n {f = 1} END {exit !f}'; }
# disk space: the files still to fetch, in the order they are fetched (a packed file and its GGUF are both on disk while it is unpacked)
NEED=0; RUN=0; PK_TODO=0
use() { [ $(( RUN + $1 )) -gt "$NEED" ] && NEED=$(( RUN + $1 )); RUN=$(( RUN + $2 )); return 0; }
while read -r n ps ph; do
  [ -n "$n" ] || continue; [ -f "$DIR/model/$n.ok" ] && { rm -f "$DIR/model/$n.trpack.part"; continue; }
  [ "$(fsize "$DIR/model/$n.part")" -gt 0 ] && continue   # a plain download of this file was started earlier: it is finished as plain
  s=$(echo "$FILES" | awk -v n="$n" '$1 == n {print $2}'); use $(( ps - $(fsize "$DIR/model/$n.trpack.part") + s )) "$s"; PK_TODO=$(( PK_TODO + 1 ))
done <<< "$PACKED"
while read -r n s h; do
  [ -n "$n" ] || continue
  [ -f "$DIR/model/$n.ok" ] && continue
  in_packed "$n" && [ "$(fsize "$DIR/model/$n.part")" = 0 ] && continue
  have=$(fsize "$DIR/model/$n.part"); use $(( s - have )) $(( s - have ))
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

# ---- tr-expand (only for the packed download) ----
PKT=""
if [ "$PK_TODO" -gt 0 ]; then
  t="$DIR/tr-expand"
  { [ -f "$t" ] && sha_ok "$t" "$PK_TOOL_SHA"; } || curl -fsL --retry 3 --retry-delay 5 -o "$t" "$HF/packed/$PK_TOOL?download=true" || true
  if [ -f "$t" ] && sha_ok "$t" "$PK_TOOL_SHA" && chmod +x "$t" && "$t" --selftest > /dev/null 2>&1; then PKT=$t
  else rm -f "$t"; say "Note: the packed download is not available; downloading the plain model files (about 90 GB) instead."; fi
fi

# ---- model, packed (shards that are fetched as plain GGUFs follow below) ----
if [ -n "$PKT" ]; then
  while read -r n ps ph; do
    [ -n "$n" ] || continue; f="$DIR/model/$n"; p="$f.trpack.part"
    [ -f "$f.ok" ] && [ -f "$f" ] && continue
    [ "$(fsize "$f.part")" -gt 0 ] && continue
    read -r s h <<< "$(echo "$FILES" | awk -v n="$n" '$1 == n {print $2, $3}')"
    say "Downloading model file $n, packed ($(( (ps + 500000000) / 1000000000 )) GB; $(( (s + 500000000) / 1000000000 )) GB unpacked)..."
    [ "$(fsize "$p")" -gt "$ps" ] && rm -f "$p"
    while [ "$(fsize "$p")" != "$ps" ]; do
      rc=0; curl -fL --retry 10 --retry-delay 10 -C - -o "$p" "$HF/packed/$n.trpack?download=true" || rc=$?
      [ "$rc" = 0 ] && break
      [ "$rc" = 22 ] && break   # the server answered with an error (e.g. not found): use the plain file instead
      say "Download interrupted; retrying in 20 s (Ctrl-C to stop; running the line again resumes)."; sleep 20
    done
    # tr-expand writes $f only after the unpacked bytes match the SHA-256 above
    if [ "$(fsize "$p")" = "$ps" ] && printf 'Unpacking and checking %s...\n' "$n" && "$PKT" "$p" "$f" --size "$s" --sha256 "$h" --in-size "$ps" --in-sha256 "$ph" > /dev/null; then
      rm -f "$p"; touch "$f.ok"
    else
      rm -f "$p"; say "That did not work; downloading $n as the plain GGUF instead."
    fi
  done <<< "$PACKED"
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
# Ollama from removing those links at start-up before the model is created).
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
# (measured: about 2x on code edits with the whole model in memory, +19 % on a 16 GB MacBook Air, no change on new text)
# MTP drafting (see above) predicts the next token with a small extra layer; both kinds of drafts are checked by the full model
SPEC=""; [ "${TR_NGRAM:-1}" != 0 ] && SPEC=ngram-mod; [ -n "$MTP" ] && SPEC=${SPEC:+$SPEC,}draft-mtp
NG=(); [ -n "$SPEC" ] && NG=(--spec-type "$SPEC"); [ -n "$MTP" ] && NG+=(-md "$DIR/model/$MTP" --spec-draft-n-max 1)
# memory plan (measured on Apple silicon; wired memory in brackets): <48 GB 6,600 MiB cache at 32k, 8 experts (13.4 GB);
# 48-63 GB 22,000 MiB, 10 experts (32 GB); 64-127 GB 35,000 MiB, 10 experts (46 GB); 128 GB+ whole model in memory, 10 experts
# prefill in batches of 2,048 tokens on 48 GB and up (measured: long prompts read +23-36 % faster in memory, +14-74 % in the cache modes);
# below 48 GB too (measured on a 16 GB MacBook Air: +69 % at 3k tokens, +75 % at 9-23k, same answers as batches of 512), with the
# expert cache made smaller as the context grows, so that every layer stays on the GPU (otherwise llama.cpp moves one to the CPU,
# which changes answers and slows decoding); above a 128k context batches stay at 512
PF=(-ub 2048 -b 2048); PE=(GGML_METAL_TQD_MM=1); MB=2048
if [ "$RAM_GB" -ge 128 ] && [ -z "${TR_CACHE_MIB:-}" ]; then
  MODE=(-fit off)
  # host speed-ups (128 GB and up): greedy token picked straight from the logits, the CPU polls the GPU instead of sleeping (at most
  # 40 ms), and an unchanged command buffer is reused without the full re-check; same answers, timing only (measured on an M5 Max:
  # about 1.03x with the drafting above, 1.14x without it). Not with the SSD cache: on a 16 GB MacBook Air they made it slower.
  [ "${TR_FAST:-1}" != 0 ] && XP=(LLAMA_SAMPLER_FAST_GREEDY=1 GGML_METAL_SYNC_SPIN=1 GGML_METAL_TRUST_SCHED=1)
  say "Starting the model fully in memory ($RAM_GB GB Mac, all 10 experts${MTP:+, MTP drafting}). Loading reads about 90 GB from the SSD the first time."
else
  if [ "$RAM_GB" -ge 64 ]; then CACHE=35000; XP=(LLAMA_MOE_EXPERTS=0)
  elif [ "$RAM_GB" -ge 48 ]; then CACHE=22000; XP=(LLAMA_MOE_EXPERTS=0)
  else
    # below 48 GB also: segmented LRU for the expert cache and, for prompt batches of 1,024 tokens or more, the next layer's experts
    # read from the SSD while the GPU runs this one (same answers; measured on a 16 GB MacBook Air: decode +3 %, 2,048-token prompts
    # read about 1.5x faster); for prompt batches of 64 to 1,023 tokens, the experts the predictor expects in the next layer are read
    # ahead the same way (same answers; measured on a 16 GB MacBook Air: 512-token prompts about 1.2x, 1,024-token prompts about 1.4x faster)
    XP=(LLAMA_MOE_SLRU=0.7 LLAMA_MOE_PF_ALL=1024 LLAMA_MOE_PF_PRED=64)
    # and the experts a token needs are read without waiting for the read-ahead still in flight (same answers; measured on a 16 GB
    # MacBook Air: decode +2.7 %, 4/4 paired runs)
    XP+=(LLAMA_MOE_SSD_OVERLAP=1)
    # 16 GB plan (MiB): GPU memory = 3,059 model + cache + context + prefill buffers, kept within 10,987 (llama.cpp's own fit target)
    if   [ "$CTX" -le 4096 ];   then CACHE=6700
    elif [ "$CTX" -le 32768 ];  then CACHE=6600
    elif [ "$CTX" -le 65536 ];  then CACHE=5950
    elif [ "$CTX" -le 131072 ]; then CACHE=4750
    else CACHE=3400; PF=(-ub 512 -b 512); PE=(); MB=512; fi
  fi
  CACHE=${TR_CACHE_MIB:-$CACHE}   # the expert cache must take a whole prefill batch (MB)
  MODE=(); XP+=(LLAMA_MOE_SSD=1 LLAMA_MOE_CACHE_MIB="$CACHE" LLAMA_MOE_CACHE_MAX_BATCH=$MB LLAMA_MOE_ASYNC=1)
  if [ "$RAM_GB" -ge 48 ]; then say "Starting the model ($RAM_GB GB Mac): experts on the SSD behind a $CACHE MiB cache, all 10 experts."
  else say "Starting the model. Close other large apps first: on a 16 GB Mac it uses about 13 GB."; fi
fi
if [ -n "${TR_OLLAMA:-}" ]; then
  # the host speed-ups (128 GB and up) are not used under ollama-tr: they have not been checked there. Below 128 GB the
  # learned expert predictor is passed by path (Ollama keeps the model in its own store, where the .trpw is not found).
  [ "$RAM_GB" -ge 128 ] && [ -z "${TR_CACHE_MIB:-}" ] && XP=()
  [ -n "${MODE[*]:-}" ] || XP+=(LLAMA_MOE_PRED_W="$DIR/model/$MODEL.trpw")
  MFT="FROM ./$MODEL-0000*-of-00008.gguf"; [ -n "$MTP" ] && MFT="$MFT
DRAFT ./$MTP
PARAMETER draft_num_predict 1"
  MFT="$MFT
PARAMETER num_ctx $CTX
PARAMETER num_batch $MB"
  ollama_start olm-qwen3.8-flash-next-tr2.31-g "$MFT" ${XP[@]+"${XP[@]}"} ${PE[@]+"${PE[@]}"} GGML_SCHED_COPY_CB_FIRST=1 GGML_METAL_OPT_GDNPREP=1 GGML_METAL_OPT_NGATED=1 GGML_TQ_NO_REPACK=1
fi
say "The first answer takes a little longer while macOS reads the model from the SSD. Press Ctrl-C here to stop."
cd "$DIR/llama.cpp-tr-macos-arm64"
env ${XP[@]+"${XP[@]}"} ${PE[@]+"${PE[@]}"} GGML_SCHED_COPY_CB_FIRST=1 GGML_METAL_OPT_GDNPREP=1 GGML_METAL_OPT_NGATED=1 GGML_TQ_NO_REPACK=1 \
  ./llama-server -m "$DIR/model/$MODEL-00001-of-00008.gguf" -c "$CTX" -fa on --jinja -np 1 --cache-ram 0 ${MODE[@]+"${MODE[@]}"} ${RS[@]+"${RS[@]}"} ${NG[@]+"${NG[@]}"} ${PF[@]+"${PF[@]}"} \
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
