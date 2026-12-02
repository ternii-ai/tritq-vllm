ollama-tr: an unofficial build of Ollama that runs the TR Quantisation GGUF models
(e.g. huggingface.co/Ternii/Qwen3.6-35B-A3B-TR2.25-G-GGUF). Not made or supported by Ollama.

  macOS arm64 (Apple silicon, macOS 14.0+): Metal.
  Linux arm64 (glibc 2.39+, e.g. Ubuntu 24.04, DGX OS): CUDA for the DGX Spark (GB10, sm_121; CUDA runtime included),
    CPU code picked at run time (armv8.0 ... armv9.2). Tested on the DGX Spark only.

It runs beside a normal Ollama without touching it: its own port (11435) and its own folder (~/.ollama-tr: models, key,
history, settings, caches). Ollama apps and tools work with it when pointed at http://127.0.0.1:11435.
Set OLLAMA_NO_CLOUD=1 on "ollama-tr serve" (the installers do) and it does not contact ollama.com unless you pull a model from there.

Quick start
  OLLAMA_NO_CLOUD=1 OLLAMA_TR_SPEC_TYPE=ngram-mod ./ollama-tr serve &
  OLLAMA_HOST=127.0.0.1:11435 ./ollama-tr create qwen36-tr -f Modelfile   # Modelfiles: runtime/ollama/modelfiles in github.com/ternii-ai/tritq-vllm
  OLLAMA_HOST=127.0.0.1:11435 ./ollama-tr run qwen36-tr --think=false

OLLAMA_TR_SPEC_TYPE=ngram-mod turns on n-gram drafting: code edits and answers that repeat the prompt get faster.
The one-line installers (Mac 35B and 180B with TR_OLLAMA=1, macOS 14+, 16 GB or more; linux/ollama-tr-spark.sh) download this,
create the model and print the chat command.

macOS: if the archive was downloaded with a web browser, remove the quarantine flag first:
  xattr -dr com.apple.quarantine ollama-tr-macos-arm64

Known limits: Ollama's own library models are only partly supported (see runtime/ollama/README.md); no Windows or x86 build.
