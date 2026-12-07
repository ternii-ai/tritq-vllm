# ollama-tr: the TR models in Ollama

**ollama-tr is an unofficial build of [Ollama](https://github.com/ollama/ollama). It is not made, endorsed or supported by Ollama.**

Stock Ollama cannot load the TR Quantisation GGUF files, because its llama.cpp has no TQ9_128 / TQ27_128 / TQ81_128 types. ollama-tr
is Ollama v0.40.19 with four small patches, built on our llama.cpp-tr (Linux: r12; macOS: r10). It speaks the same API, so apps that work with Ollama
(Open WebUI and others) also work with it.

## Install

```bash
# Mac (Apple silicon, macOS 14 or later; tested on a 128 GB Mac and a 16 GB MacBook Air): the 35B one-line installer in Ollama mode
curl -fsSL https://raw.githubusercontent.com/ternii-ai/tritq-vllm/main/mac/qwen36-35b.sh | TR_OLLAMA=1 bash
# Mac, 180B (Apple silicon, macOS 14 or later, 16 GB or more; tested on a 16 GB MacBook Air and a 128 GB Mac): the 180B one-line installer in Ollama mode
curl -fsSL https://raw.githubusercontent.com/ternii-ai/tritq-vllm/main/mac/qwen38-16gb.sh | TR_OLLAMA=1 bash
# Mac, Qwen4-35B-A3B TR2.53-G (Apple silicon, macOS 14 or later, 16 GB or more)
curl -fsSL https://raw.githubusercontent.com/ternii-ai/tritq-vllm/main/mac/qwen4-35b.sh | TR_OLLAMA=1 bash
# DGX Spark (Linux arm64 + CUDA): TR_MODEL=35b, gk, 180b or qwen4
curl -fsSL https://raw.githubusercontent.com/ternii-ai/tritq-vllm/main/linux/ollama-tr-spark.sh | TR_MODEL=35b bash
```

Each one does the following:

- downloads ollama-tr and the model, and checks every file's SHA-256;
- starts `ollama-tr serve` and creates the model with the same drafting settings as the llama-server installers;
- prints how to chat, for example:

```bash
OLLAMA_HOST=127.0.0.1:11435 ~/qwen36-35b-tr/ollama-tr-macos-arm64/ollama-tr run olm-qwen3.6-35b-a3b-tr2.25-g --think=false
```

On Macs below 24 GB (35B) and below 48 GB (180B), Ollama mode uses the same expert-cache settings as the llama-server installer: the whole model
runs on the GPU with the experts read from the SSD behind a cache. Checked on a 16 GB MacBook Air:

- **35B:** 41/41 layers on the GPU, the same answers as the llama-server installer (28/28), and decode level with it
  (×1.00 over 4 paired runs). It uses more memory: Ollama loads the model without mmap, and it added up to about 0.5 GB of swap
  in 3 of 4 runs, where the llama-server installer added none.
- **180B:** 49/49 layers on the GPU. It reads long prompts a little slower than the llama-server installer, and it uses about
  1.4 GB of swap that the llama-server installer does not.

**Qwen4-35B-A3B TR2.53-G** (`mac/qwen4-35b.sh`, experts on the SSD below 32 GB; `TR_MODEL=qwen4` on the DGX Spark): ollama-tr gave the same
answers as llama.cpp-tr r12 with the same settings, 16 of 16 greedy prompts in each check: DGX Spark (Linux r12 build) with and without
n-gram drafting; 128 GB M5 Max (macOS r10.1 build) in memory, with n-gram drafting, and with the 16 GB expert-cache settings; and on a 16 GB
MacBook Air the installer in Ollama mode against the llama-server installer (twice each, 36.9-37.1 vs 36.7-36.8 tokens/s, 41/41 layers on the GPU).

On a 128 GB Mac the 180B Ollama mode gave the same answers as the llama-server installer (28/28) and decoded about 2 % slower
(the host speed-ups are not used under ollama-tr). The 48–63 GB and 64–127 GB settings were checked by running them on that
128 GB Mac (same answers, decode within about 2 %);
they have not been run on a real 48 or 64 GB Mac, where less free memory is left for the rest of the system.

To set it up by hand:

1. Download `ollama-tr-linux-arm64.tar.gz` from the
   [r12 release](https://github.com/ternii-ai/tritq-vllm/releases/tag/ollama-tr-0.40.19-r12), or
   `ollama-tr-macos-arm64.tar.gz` from the [r10.1 release](https://github.com/ternii-ai/tritq-vllm/releases/tag/ollama-tr-0.40.19-r10.1).
2. Put a Modelfile from `modelfiles/` next to the model files from Hugging Face. For the 180B on a Mac below 128 GB, or the 35B
   below 24 GB, start `ollama-tr serve` with the expert-cache environment (for the 180B also the predictor path) that `mac/qwen38-16gb.sh` or `mac/qwen36-35b.sh` sets
   (its `TR_OLLAMA` path); without it the model does not fit.
3. Run `OLLAMA_NO_CLOUD=1 ollama-tr serve`, then `ollama-tr create <name> -f <Modelfile>`.

## Beside a normal Ollama

- **Its own address:** ollama-tr listens on port **11435** (Ollama uses 11434).
- **Its own folder:** it keeps everything in **~/.ollama-tr**: models, key, CLI history, settings and caches. Ollama uses ~/.ollama,
  which ollama-tr does not read or write.
- **Overrides:** `OLLAMA_MODELS` moves the models. `OLLAMA_HOST` sets the address, and when it has no port, ollama-tr still uses
  11435. If you export `OLLAMA_HOST` or `OLLAMA_MODELS` for stock Ollama, unset them for ollama-tr; the installers set both.
- **No ollama.com calls:** with `OLLAMA_NO_CLOUD=1` (the installers set it), ollama-tr makes no connections to ollama.com. You can
  still pull a model from there yourself. Without it, it fetches Ollama's model recommendations at start-up.
- **Library models:** see "Known limits".

## Settings

| Setting | Where | What it does |
|---|---|---|
| `OLLAMA_TR_SPEC_TYPE=ngram-mod` | environment of `ollama-tr serve` | n-gram drafting: code edits and answers that repeat the prompt get faster. Only ollama-tr has it. |
| `DRAFT <...>-MTP-Q4_K_M.gguf` + `PARAMETER draft_num_predict 1` | Modelfile | MTP drafting with the model's own small head (Ollama's default would be 4 draft tokens). Macs with 24 GB or more: the Q8_0 head with 2 drafts. |
| `PARAMETER num_batch 1024` (180B on the DGX Spark) | Modelfile | prompts are read in bigger batches. Ollama picks 512 at its default 262k context; without MTP this setting brought prompt speed back by about 10 %. With MTP drafting on, the gain was cancelled by MTP's own prompt cost (852 vs 855 tok/s). |
| `OLLAMA_NO_CLOUD=1` | environment of `ollama-tr serve` | no calls to ollama.com |

## Answers and speed (measured)

- **Same replies as our llama-server.** We checked against the published llama.cpp-tr r10 server, run with exactly the llama-server
  settings ollama-tr chose. Greedy, 16 prompts per setting:
  - Mac M5 Max, this release: 32/32 identical (35B, and 35B + MTP + n-gram).
  - DGX Spark: 80/80 identical (35B, 35B + MTP + n-gram, GK, 180B, 180B + MTP + n-gram) on the build before patch 0004, which only
    moves file paths.
  - DGX Spark, this release, in a shorter re-check: 31/32. The one difference is the 180B + MTP document-summary prompt. Its wording
    also changes between runs of the unchanged r10 reference server.
- **Linux build r12 (DGX Spark): faster prompt reading, same replies.** `ollama-tr-0.40.19-r12` is built on llama.cpp-tr r12, whose CUDA
  expert mat-mat reads each expert's weights once per 48 prompt tokens instead of 8. Replies against r10.1, greedy, the same 5 settings
  × 16 prompts: 79 of 80 identical; the 80th, the 180B + MTP document prompt, also gave r12's wording in one of two more r10.1 runs.
  Prompt reading through the Ollama API (2,767-token prompt, no drafting, median of 6 per build, r10.1 and r12 interleaved):

| Model | num_batch | r10.1 | r12 |
|---|---|---|---|
| Qwen3.6-35B-A3B TR2.25-G | 512 (Ollama's default; the Spark installer) | 2,156 tok/s | 2,838 tok/s (x1.32) |
| Qwen3.6-35B-A3B TR2.27-GK | 512 | 2,164 tok/s | 2,876 tok/s (x1.33) |
| Qwen3.8-Flash-Next (180B) TR2.31-G | 1024 (the Spark installer) | 896 tok/s | 1,116 tok/s (x1.25) |
| Qwen3.8-Flash-Next (180B) TR2.31-G | 2048 (the Modelfile without MTP) | 922 tok/s | 1,196 tok/s (x1.30) |

- **Drafting speed-up on a DGX Spark** (16 prompts, 4 passes, total tokens over total time). This was measured on the r9-based
  ollama-tr build; r10 changes nothing on this path on CUDA, and it was not re-timed on r10.

| Model | Ollama defaults | ollama-tr with n-gram + MTP | Code edits |
|---|---|---|---|
| Qwen3.6-35B-A3B TR2.25-G | 87.0 tok/s | 104.6 tok/s (x1.20) | x2.1 |
| Qwen3.8-Flash-Next TR2.31-G | 36.6 tok/s | 48.9 tok/s (x1.34) | x3.4 |

- With the same settings, ollama-tr decoded within 2 % of our llama-server.
- MTP drafting changes the wording of most 180B replies. The published model card reports accuracy level with MTP drafting on.

## Known limits

- **Platforms:** built for macOS arm64 (macOS 14+) and Linux arm64. Tested on an M5 Max Mac (128 GB), a 16 GB MacBook Air and a DGX Spark. The 180B settings for 48–127 GB Macs ran only on the 128 GB Mac (see Install). No Windows or x86 build.
- **Ollama's own library models are not the target.**
  - ollama-tr's llama.cpp (b11721 + the TR patches) is older than the one in Ollama v0.40.19 (b12734).
  - It also skips Ollama's in-memory fixes for older library files.
  - So some library models may not load, or may behave differently.
  - In our check on a DGX Spark:
    - qwen3:0.6b and llama3.2:1b from ollama.com loaded and answered.
    - Qwen3-0.6B from hf.co loaded, but ignored `think: false`; its first 64 tokens were reasoning.
    - gemma3:270m (ollama.com and hf.co) loaded but gave an empty reply.
  - Keep a normal Ollama for library models: ollama-tr runs beside it.
- **Quantization label:** `ollama show` reports the TR name (e.g. TR2.25-G) only for models created with ollama-tr from files whose name
  contains it. Otherwise it shows "TR".
- **Not used under ollama-tr:** the r10 decode loop and host speed-ups (`TR_FAST`), which have not been checked there, and the r11
  expert-cache read overlap (`LLAMA_MOE_SSD_OVERLAP`): the macOS build is on r10, so it ignores that setting.

## Build

`release/build_macos_arm64.sh` and `release/build_linux_arm64.sh` build the archives with `OLLAMA_LLAMA_CPP_SOURCE`. The inputs are:

- Ollama v0.40.19 (8ae8acb81afba9c3c67adf08190964eb7d1207ef) + `patches/0001-0004`;
- the llama.cpp-tr tree made by `runtime/llama.cpp/apply.sh`: r12 (2989c3e8) for Linux, r10 (daa0c72c) for macOS.

The Mac build targets macOS 14.0 for every binary and checks it.

| Patch | Files | What it does |
|---|---|---|
| 0001 | `fs/gguf` | the three TR tensor types and their file types |
| 0002 | `llm/llama_server.go` | `OLLAMA_TR_SPEC_TYPE`, passed to llama-server as `--spec-type`, alone or ahead of Ollama's own `draft-mtp` |
| 0003 | `server/create.go`, `envconfig` | the TR name as the quantization label; port 11435 and ~/.ollama-tr/models as defaults |
| 0004 | every `~/.ollama` path | moved to `~/.ollama-tr`: key, history, settings, caches, backups |

Ollama is MIT licensed (Copyright (c) Ollama). The patches are MIT (Copyright 2026 Wai Chung). "Ollama" is a trademark of its owner.
