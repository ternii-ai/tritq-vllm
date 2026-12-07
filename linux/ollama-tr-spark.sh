#!/bin/bash
# SPDX-License-Identifier: MIT
# One-line setup of ollama-tr (an unofficial build of Ollama that runs the TR Quantisation models; not made or supported by Ollama)
# with a TR model on a DGX Spark or another Linux arm64 machine with an NVIDIA GPU and the CUDA 13 driver:
#   curl -fsSL https://raw.githubusercontent.com/ternii-ai/tritq-vllm/main/linux/ollama-tr-spark.sh | TR_MODEL=35b bash
# TR_MODEL: 35b (Qwen3.6-35B-A3B TR2.25-G, 17.6 GB with its MTP head; default), gk (Qwen3.6-35B-A3B TR2.27-GK, 16.6 GB),
#   180b (Qwen3.8-Flash-Next TR2.31-G, 92.5 GB on disk with its MTP head, a 78 GB download; needs about 100 GB of memory: DGX Spark),
#   qwen4 (Qwen4-35B-A3B TR2.53-G, 30.9 GB, of which 14 GB is the n-gram embedding table; no MTP head).
# Downloads ollama-tr and the model into ~/ollama-tr (or TR_DIR), checks every file's SHA-256, starts ollama-tr serve (the Ollama API on
# port 11435, or TR_PORT, beside any normal Ollama install), creates the model and prints how to chat with it. Run the same line again to
# restart; finished downloads are kept. Nothing is installed system-wide and nothing is sent anywhere (ollama-tr runs with
# OLLAMA_NO_CLOUD=1 and keeps its own files in ~/.ollama-tr and this folder; a normal Ollama install is not touched).
# Options: TR_DIR, TR_PORT, TR_CTX (context window; default 4096 for the 35B models, 32768 for the 180B), TR_NGRAM=0 (no n-gram drafting),
# TR_MTP=0 (no MTP drafting; skips the head's download), TR_NO_START=1 (download only), TR_PACKED=0 (180b: download the 90 GB of plain
# GGUF files instead of the 75 GB packed download; the files end up the same either way).
set -euo pipefail
{
DIR=${TR_DIR:-$HOME/ollama-tr}
PORT=${TR_PORT:-11435}
WHICH=${TR_MODEL:-35b}
OT_REL=ollama-tr-0.40.19-r12
OT_URL=https://github.com/ternii-ai/tritq-vllm/releases/download/$OT_REL/ollama-tr-linux-arm64.tar.gz
OT_SHA=95c4983dc0e226345f59071c3a57938f932afb15f17b8bd0bb8b4ed9df443ca4
case "$WHICH" in
35b) HF=https://huggingface.co/Ternii/Qwen3.6-35B-A3B-TR2.25-G-GGUF/resolve/main; NAME=olm-qwen3.6-35b-a3b-tr2.25-g; CTX=${TR_CTX:-4096}; NB=""
  FROM="./Qwen3.6-35B-A3B-TR2.25-G.gguf"
  FILES="Qwen3.6-35B-A3B-TR2.25-G.gguf 16485874016 47ed879b4109e65d2a387e6547a316b4ea33c5487a1ef33ed18330f257099a1e
"
  MTP=Qwen3.6-35B-A3B-TR2.25-G-MTP-Q4_K_M.gguf; MTP_LINE="$MTP 1090053952 5286c8d763ba162121d3c0d7b9cd890117e7ae76fcc05d3690f08730f393d058";;
gk) HF=https://huggingface.co/Ternii/Qwen3.6-35B-A3B-TR2.27-GK-GGUF/resolve/main; NAME=olm-qwen3.6-35b-a3b-tr2.27-gk; CTX=${TR_CTX:-4096}; NB=""
  FROM="./Qwen3.6-35B-A3B-TR2.27-GK.gguf"
  FILES="Qwen3.6-35B-A3B-TR2.27-GK.gguf 16636672352 1db958b374143b52f275a3d4c7eaaab299774a05acd7230442148abb6d61a4e6
"
  MTP=""; MTP_LINE="";;
180b) HF=https://huggingface.co/Ternii/Qwen3.8-Flash-Next-TR2.31-G-GGUF/resolve/main; NAME=olm-qwen3.8-flash-next-tr2.31-g; CTX=${TR_CTX:-32768}; NB=1024
  FROM="./Qwen3.8-Flash-Next-TR2.31-G-0000*-of-00008.gguf"
  FILES="Qwen3.8-Flash-Next-TR2.31-G-00001-of-00008.gguf 2276151520 c05ce4861f626550581bc45d587a7f23b3e4d1124d3a3466081e6e756938f124
Qwen3.8-Flash-Next-TR2.31-G-00002-of-00008.gguf 35200169152 3a542dae48de68e443f2830cd081148a8298498bce178d614f33ae216e4a9022
Qwen3.8-Flash-Next-TR2.31-G-00003-of-00008.gguf 9712996704 f2b7e7dbed9990754ad980f6d63a948e2a29b5d5f902e0ca257c2762c833a8c5
Qwen3.8-Flash-Next-TR2.31-G-00004-of-00008.gguf 9724274016 55ccb38251247de3ba3e59a514ff65147928b32cb422dacd56504c196f0d55e8
Qwen3.8-Flash-Next-TR2.31-G-00005-of-00008.gguf 9719729728 82ed8c32ca773b3e0da3304193a6dca15836435bf48d456bfccc679119906eb7
Qwen3.8-Flash-Next-TR2.31-G-00006-of-00008.gguf 9665151104 5e33924c0f22e192dc1168bb96e25878517cda244b78117e3f1542cd25a73c91
Qwen3.8-Flash-Next-TR2.31-G-00007-of-00008.gguf 9687572416 29236756f165e5159f2443b5ecab2af1d5fc7292babb19626135da2b1615a740
Qwen3.8-Flash-Next-TR2.31-G-00008-of-00008.gguf 3791556448 84a0cdc9a06010aedacd2801c1183e65ac128e85d10e09623ef31f577e0290bf
"
  MTP=Qwen3.8-Flash-Next-TR2.31-G-MTP-Q4_K_M.gguf; MTP_LINE="$MTP 2701776192 d37fb5f2086f7dce3ebf17faffd17feb08846c0acc7f030660fc105b8ab07d94";;
qwen4) HF=https://huggingface.co/Ternii/Qwen4-35B-A3B-TR2.53-G-GGUF/resolve/main; NAME=olm-qwen4-35b-a3b-tr2.53-g; CTX=${TR_CTX:-4096}; NB=""
  FROM="./Qwen4-35B-A3B-TR2.53-G.gguf"
  FILES="Qwen4-35B-A3B-TR2.53-G.gguf 30940458464 7be0ecdb01f4913036dcc44e976613205988dfaf7ea47f5a98d7b6c8b999eab9
"
  MTP=""; MTP_LINE="";;
*) printf 'TR_MODEL must be 35b, gk, 180b or qwen4\n' >&2; exit 1;;
esac
[ "${TR_MTP:-1}" = 0 ] && MTP=""
# Smaller download (180b): the eight GGUF files are also published packed, losslessly (75 GB instead of 90 GB). A small tool, tr-expand
# (checked by its SHA-256 like every other download), turns each packed file back into the same GGUF on this machine, checks the result
# against the SHA-256 in the list above, and deletes the packed file. If any step fails, that file is downloaded as the plain GGUF
# instead. Shard 2 first and shard 1 last: at most the finished model + 1.9 GB on disk while unpacking.
PK_TOOL=tr-expand-linux-arm64
PK_TOOL_SHA=44372e7ff415c9479f2f88a6348fbcacc2c90b0b71201d9fb688fb9653161f0a
PACKED=""   # GGUF name  packed size  packed sha256  (the packed file is packed/<GGUF name>.trpack)
[ "$WHICH" = 180b ] && [ "${TR_PACKED:-1}" != 0 ] && PACKED="
Qwen3.8-Flash-Next-TR2.31-G-00002-of-00008.gguf 30000377288 376aeca85ca8bff16b73be9a54ffefe22c06faede086e9266fb3733bcc9082f8
Qwen3.8-Flash-Next-TR2.31-G-00003-of-00008.gguf 8013213335 26e1f8457beccc82c0ef8b090c7ec4b289a945e273867b856865b4271c6911c1
Qwen3.8-Flash-Next-TR2.31-G-00004-of-00008.gguf 8016338021 52768dfbf46b1b191ac90905db550456762b738a34638cb24f934269f9d39212
Qwen3.8-Flash-Next-TR2.31-G-00005-of-00008.gguf 8012082102 4a1bab15303a83f81eff264e320b4d17e450e037c740f14d15a21756b3e4ccb9
Qwen3.8-Flash-Next-TR2.31-G-00006-of-00008.gguf 7950833517 db99e21bf4e44d52143dccc08f542b659b6a4c8040aa3062aaebd3494b4a4402
Qwen3.8-Flash-Next-TR2.31-G-00007-of-00008.gguf 7965125263 0af7c3d5f9a95af3b7dc4ebfc06c700654e51d711993f946d10ea127b9265bb9
Qwen3.8-Flash-Next-TR2.31-G-00008-of-00008.gguf 3266179268 40e70c3404f3c3fe4bf1c75d8936fb1eb609d779e10304d5c5a5f3e2682606de
Qwen3.8-Flash-Next-TR2.31-G-00001-of-00008.gguf 1858697200 5fe0e9d2dad240103232efa3e17041424b6e57cf9e52bede970394d40772696a
"
[ -n "$MTP" ] && FILES="$FILES$MTP_LINE
"

say() { printf '\033[1m%s\033[0m\n' "$*"; }
die() { printf '\033[31mError: %s\033[0m\n' "$*" >&2; exit 1; }

# ---- checks ----
[ "$(uname -s)" = Linux ] && [ "$(uname -m)" = aarch64 ] || die "this script is for Linux on arm64 (e.g. a DGX Spark)."
command -v nvidia-smi > /dev/null || say "Note: no NVIDIA driver found (nvidia-smi); the model will run on the CPU only, slowly."
for c in curl sha256sum tar; do command -v $c > /dev/null || die "$c is needed."; done
MEM_GB=$(( $(awk '/MemTotal/ {print $2}' /proc/meminfo) / 1048576 ))
[ "$WHICH" != 180b ] || [ "$MEM_GB" -ge 110 ] || die "the 180B needs a machine with about 128 GB of memory (this one: $MEM_GB GB)."
mkdir -p "$DIR/model"
rm -f "$DIR"/model/*.tr-expand-tmp   # an unpack that was cut off starts again from the beginning
fsize() { stat -c %s "$1" 2>/dev/null || echo 0; }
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
  [ -n "$n" ] || continue; [ -f "$DIR/model/$n.ok" ] && continue
  in_packed "$n" && [ "$(fsize "$DIR/model/$n.part")" = 0 ] && continue
  have=$(fsize "$DIR/model/$n.part"); use $(( s - have )) $(( s - have ))
done <<< "$FILES"
FREE=$(( $(df -k "$DIR" | awk 'NR==2 {print $4}') * 1024 ))
[ "$FREE" -gt $(( NEED + 3000000000 )) ] || die "not enough free disk space: need about $(( (NEED + 3000000000) / 1000000000 )) GB in $DIR."
sha_ok() { [ "$(sha256sum "$1" | awk '{print $1}')" = "$2" ]; }

# ---- ollama-tr ----
if [ ! -f "$DIR/$OT_REL.ok" ]; then
  say "Downloading ollama-tr ($OT_REL)..."
  curl -fL --retry 5 --retry-delay 5 -o "$DIR/ollama-tr.tar.gz" "$OT_URL"
  sha_ok "$DIR/ollama-tr.tar.gz" "$OT_SHA" || die "ollama-tr download failed its checksum; run the line again."
  rm -rf "$DIR/ollama-tr-linux-arm64"; tar xzf "$DIR/ollama-tr.tar.gz" -C "$DIR"; rm -f "$DIR/ollama-tr.tar.gz"
  rm -f "$DIR"/ollama-tr-*.ok; touch "$DIR/$OT_REL.ok"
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
  [ -n "$n" ] || continue; i=$((i + 1)); f="$DIR/model/$n"
  [ -f "$f.ok" ] && [ -f "$f" ] && continue
  say "Downloading model file $i of $T: $n ($(( s / 1000000000 )) GB)..."
  [ "$(stat -c %s "$f.part" 2>/dev/null || echo 0)" -gt "$s" ] && rm -f "$f.part"
  if [ "$(stat -c %s "$f.part" 2>/dev/null || echo 0)" != "$s" ]; then
    until curl -fL --retry 10 --retry-delay 10 -C - -o "$f.part" "$HF/$n?download=true"; do
      say "Download interrupted; retrying in 20 s (Ctrl-C to stop; running the line again resumes)."; sleep 20
    done
  fi
  [ "$(stat -c %s "$f.part")" = "$s" ] || { rm -f "$f.part"; die "$n has the wrong size; run the line again."; }
  printf 'Checking %s...\n' "$n"
  sha_ok "$f.part" "$h" || { rm -f "$f.part"; die "$n failed its checksum and was removed; run the line again."; }
  mv "$f.part" "$f"; touch "$f.ok"
done <<< "$FILES"
[ -n "${TR_NO_START:-}" ] && { say "Download complete: $DIR"; exit 0; }

# ---- start ----
# n-gram drafting (code edits and answers that repeat the prompt) and MTP drafting (a small head drafts the next token), both checked
# by the full model. Measured with the r9-based ollama-tr on a DGX Spark (16 prompts, 4 passes; the CUDA path is unchanged in r10):
# 35B 87.0 -> 104.6 tok/s, 180B 36.6 -> 48.9 tok/s in total tokens over total time; code edits about 2x (35B) and 3.4x (180B).
OM="$DIR/ollama-models"; OT="$DIR/ollama-tr-linux-arm64/ollama-tr"; mkdir -p "$OM/blobs"
while read -r n s h; do [ -n "$n" ] && ln -f "$DIR/model/$n" "$OM/blobs/sha256-$h"; done <<< "$FILES"   # Ollama's blobs = the downloaded files
{ echo "FROM $FROM"; [ -n "$MTP" ] && printf 'DRAFT ./%s\nPARAMETER draft_num_predict 1\n' "$MTP"; echo "PARAMETER num_ctx $CTX"
  [ -n "$NB" ] && echo "PARAMETER num_batch $NB"; } > "$DIR/model/Modelfile"
if (exec 3<>/dev/tcp/127.0.0.1/"$PORT") 2>/dev/null; then die "port $PORT is in use (ollama-tr already running?). Stop it, or set TR_PORT."; fi
OENV=(OLLAMA_HOST="127.0.0.1:$PORT" OLLAMA_MODELS="$OM" OLLAMA_NOPRUNE=1 OLLAMA_NO_CLOUD=1); [ "${TR_NGRAM:-1}" != 0 ] && OENV+=(OLLAMA_TR_SPEC_TYPE=ngram-mod)
env "${OENV[@]}" "$OT" serve > "$DIR/ollama.log" 2>&1 &
SP=$!
trap 'kill $SP 2>/dev/null; wait $SP 2>/dev/null; echo; say "Stopped."; exit 0' TERM INT
until curl -s -m 2 "http://127.0.0.1:$PORT/api/version" | grep -q version; do
  kill -0 $SP 2>/dev/null || { tail -20 "$DIR/ollama.log"; die "ollama-tr stopped while starting (log: $DIR/ollama.log)."; }
  sleep 1
done
(cd "$DIR/model" && env "${OENV[@]}" "$OT" create "$NAME" -f Modelfile > "$DIR/ollama-create.log" 2>&1) || { tail -5 "$DIR/ollama-create.log"; die "could not create $NAME (log: $DIR/ollama-create.log)."; }
say "Ready: Ollama API at http://127.0.0.1:$PORT, model $NAME (log: $DIR/ollama.log). Press Ctrl-C here to stop."
say "Chat in another terminal:  OLLAMA_HOST=127.0.0.1:$PORT \"$OT\" run $NAME --think=false"
say "Apps that talk to Ollama (e.g. Open WebUI): use http://127.0.0.1:$PORT and the model $NAME."
wait $SP
}
