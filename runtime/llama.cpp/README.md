# llama.cpp with dense trit types (Mac / Metal, NVIDIA CUDA, Arm and x86 CPUs)

Patch series against **ggml-org/llama.cpp `ff5a23376725e5a889fa0bfb987b7541dc304da0`** (2026-10-18). Upstream LICENSE (MIT) unchanged;
our patches are MIT. The GGUF files of the TR models use tensor types that upstream llama.cpp does not have: they load only with these
patches.

| patch | what | default |
|---|---|---|
| `0001` ggml: TQ9_128 / TQ27_128 / TQ81_128 (CPU) | block types for 2 / 3 / 4-trit codes, one fp16 key per 128 weights (3.375 / 5.000 / 6.625 bits per weight), CPU reference, GGUF ids 44-46, gguf-py | always |
| `0002` ggml-metal: dense trit kernels | mat-vec, MUL_MAT_ID, GET_ROWS; native mat-mat tile | tile opt-in `GGML_METAL_TQD_MM=1` |
| `0003` ggml-metal: decode fusions for Qwen3.8-Flash-Next | GDN input prep folded into the GDN kernel; norm x gate in one dispatch | off; `GGML_METAL_OPT_GDNPREP=1 GGML_METAL_OPT_NGATED=1` |
| `0004` llama: SSD-backed MoE expert cache | experts stay in the GGUF file; a fixed cache of slots in GPU-visible memory; misses read from the SSD; output not bit-identical to the normal path: on Metal the cache splits the graph at each MoE layer, which changes which operations are fused, so values differ by float rounding (35B: greedy text the same on 5 test prompts, top-8 log-probabilities up to 0.79 apart over 32 tokens, as much as switching Metal's fusion off in the normal path; with `GGML_METAL_FUSION_DISABLE=1` on both, bit-identical); 16 GB-mode accuracy GSM8K 94.0 / HumanEval 92.1 / MBPP 87.6 vs normal path 95.0 / 92.7 / 87.2, no significant difference (exact McNemar); answer wording differs from the normal path on about a quarter of items, while correctness changes on a few | off; `LLAMA_MOE_SSD=1` |
| `0005` ggml-cpu: repacked kernels for the dense trit types | aarch64 CPU only: the TQ weights (including MoE experts) are repacked at load into a 4-row layout and run on NEON dotprod mat-vec / mat-mat kernels, with i8mm and SME2 mat-mat paths where the CPU has them; numerically equivalent to the 0001 CPU reference (float-level differences, not byte-identical); the repacked weights take more memory than the file (TQ9 +22 %, TQ27 +2.5 %, TQ81 +23 %) | on for aarch64; opt-out `GGML_TQ_NO_REPACK=1`, experts only `GGML_TQ_NO_MOE_REPACK=1`, per type `GGML_TQ_REPACK_MASK`, `GGML_TQ_NO_I8MM=1`, `GGML_TQ_NO_SME=1`, `GGML_TQ_SME_THREADS=n` (default 1) |
| `0006` ggml-cpu: repack 2-D weights with rows not a multiple of 4 | 0005 refused such tensors and left them on the 0001 scalar reference; they are now repacked with the last group of 4 padded with zero rows and only the real rows written back (MoE 3-D weights still need a multiple of 4). Matters for vocabularies like Qwen3's 151,669 tokens (e.g. Ternary Bonsai 1.7B re-packed with [`tools/`](tools/)), whose output layer runs on every generated token: there, decode ×2.7 on a Neoverse-N1-class CPU path; tensors with rows % 4 == 0 unchanged | on with 0005 |
| `0007` llama: 16 GB Mac defaults for the expert cache | only with `LLAMA_MOE_SSD=1`: (a) Qwen3.8-Flash-Next (qwen4exp) uses **8 routed experts per token** instead of the model's 10 (measured accuracy-neutral on the TR2.31-G file: GSM8K / HumanEval / MBPP / IFEval, no significant difference; not measured on the TR3-G file); (b) the experts of the next layer are predicted and read from the SSD while the GPU runs, with a GPU keep-busy filler so the GPU does not clock down while it waits; (c) a learned predictor `<model>.trpw` next to the first shard is loaded automatically and used for that read-ahead only (output unchanged; a missing or bad file falls back to the router with a warning); (d) the expert cache gives back the extra attention memory of windows above 4,096 tokens. MacBook Air M5 16 GB, Qwen3.8-Flash-Next TR2.31-G: about 12 tokens/s vs 3.6 for TR3-G on 0001-0006 | on with `LLAMA_MOE_SSD=1`; `LLAMA_MOE_EXPERTS=N` (1, 2, 4, 5, 6, 8, 9, 10; `0` = the model's own), `LLAMA_MOE_PRED=0` (no read-ahead), `LLAMA_MOE_PRED_K` (default 6), `LLAMA_MOE_PRED_W=<file>` (empty = no learned predictor), `GGML_METAL_MOE_SPIN=0` (no filler), `LLAMA_MOE_CACHE_REF_CTX` (default 4096, 0 = off); `--override-kv qwen4exp.expert_used_count=int:N` always wins |
| `0008` ggml-metal: multi-token mat-vec | mat-vec for 2-8 token rows (speculative-decoding verify passes, several users at once): each weight word is decoded once for all rows. Output is bit-identical to the stock mat-vec (test-backend-ops; answers identical to r3 on the 35B and Qwen3.8-Flash-Next); the mat-mat threshold is unchanged. M5 Max, llama-batched-bench, no drafting: total decode +8 to +24 % with 2-8 users, level with 1 user. With 1 user and n-gram drafting: level (mean -0.9 % over 5 alternating pairs on the 35B, within the run-to-run spread; at 1 user only ~0.4 % of the dense mat-vec calls carry 2-8 rows, so the kernel cannot cost more than a fraction of a percent there) | on; `GGML_METAL_TQD_EXT=0` turns it off |
| `0009` ggml-cuda: dense trit kernels | dequantisation (bit-identical to the CPU reference), mat-vec for 1-8 columns for MUL_MAT and MUL_MAT_ID (expert ids read on the device, so CUDA graphs keep working), GET_ROWS, and fp16 / bf16 / fp32 conversion for the cuBLAS path above 8 columns. Built and tested on a DGX Spark (GB10, sm_121, CUDA 13.0) only | always in CUDA builds |
| `0010` ggml-cpu: AVX2 dot product (x86) | the TQ x Q8_0 dot product with AVX2 instead of the 0001 scalar code; bitwise identical to it with the same compiler flags (checked by `tools/tq_exact/` in the patched tree). No repacked kernels on x86 | x86 with AVX2 |
| `0011` ggml-cuda: multi-token paths | `GGML_CUDA_TQ_MT`: grouped MoE mat-vec for 2-8 tokens without host syncs, exact against single-token decode on MoE layers (dense layers above 8 columns stay on cuBLAS unless `GGML_CUDA_TQ_MT_DENSE=1`). `GGML_CUDA_TQ_MM`: tensor-core mat-mat for prompts and long verify passes. **MM is value-changing**: outputs differ from `GGML_CUDA_TQ_MM=0`. DGX Spark, llama-bench pp2048, MM off -> on: 35B 1,387 -> 1,924, Qwen3.8-Flash-Next 607 -> 806 tok/s; decode level. Accuracy, MM on vs off (llama.cpp server, greedy, n-gram drafting): 35B GSM8K 90.83 vs 90.60, HumanEval+ 91.46 vs 92.68, MBPP+ 91.53 vs 91.27; Qwen3.8-Flash-Next GSM8K 92.80 vs 93.25; no significant difference (all p ≥ 0.33) | both on; `GGML_CUDA_TQ_MT=0`, `GGML_CUDA_TQ_MM=0` |
| `0012` ggml-cuda: mat-mat v4 | `GGML_CUDA_TQ_MM_V2`: a second tensor-core mat-mat kernel for the dense (non-MoE) layers, used when `GGML_CUDA_TQ_MM` is on. **Value-changing**: outputs differ from `GGML_CUDA_TQ_MM_V2=0` (0011's mat-mat). DGX Spark, llama-bench: prompt processing about 3 % faster than 0011's mat-mat on both models (pp512 / pp2048 ×1.03 on the 35B, ×1.025 on Qwen3.8-Flash-Next), decode level. Accuracy, 0012 vs 0011 mat-mat (llama.cpp server, greedy, n-gram drafting): 35B GSM8K 90.37 vs 90.83, HumanEval+ 92.07 vs 91.46, MBPP+ 91.27 vs 91.53; Qwen3.8-Flash-Next GSM8K 92.80 vs 92.80; no significant difference (all p ≥ 0.24) | on; `GGML_CUDA_TQ_MM_V2=0` gives 0011's mat-mat |
| `0013` ggml-cuda: streamed mat-vec v4 | `GGML_CUDA_TQ_MMV`: a persistent decode mat-vec that loads the next rows while it decodes the current ones; same arithmetic in the same order as 0009's mat-vec, so **outputs are bit-identical** to `GGML_CUDA_TQ_MMV=1` (test-backend-ops, direct output comparison on 13 shapes, 35B perplexity per chunk, greedy text on both models). Used for dense mat-vec with 1 column (all three types) and 2 columns (TQ27 / TQ81); experts and 3-8 columns stay on 0009's kernel. DGX Spark, llama-bench tg128, r5 -> r6: 35B TR2.25-G 85.5 -> 91.7 tok/s (×1.07), 35B TR2.27-GK ×1.10, Qwen3.8-Flash-Next ×1.09 | on; `GGML_CUDA_TQ_MMV=1` |
| `0014` ggml-cuda: mat-mat v5 | `GGML_CUDA_TQ_MM_V2=3`: a pipelined int8 tensor-core mat-mat for the dense (non-MoE) layers; bit-identical to the int8 variant `GGML_CUDA_TQ_MM_V2=2` | opt-in |
| `0015` ggml-cuda: one activation scale per 128 | `GGML_CUDA_TQ_MM_V2=4`: 0014's kernel with the activations quantised to int8 with one scale per 128 values (one trit block) instead of one per 32, so each block needs one float step instead of four | made the default by 0016 |
| `0016` ggml-cuda: per-128 mat-mat by default | `GGML_CUDA_TQ_MM_V2` default 1 -> 4. **Value-changing**: outputs differ from `GGML_CUDA_TQ_MM_V2=1` (r5) for prompts and verify passes of 8 or more tokens; single-token decode and the experts are unaffected. DGX Spark, llama-bench, r5 -> r6 (0013-0016): prompt processing ×1.06 on the 35B (pp512 2,016 -> 2,132, pp2048 1,997 -> 2,120 tok/s), ×1.05 on Qwen3.8-Flash-Next (pp2048 826 -> 864). Accuracy, per-128 vs r5 (llama.cpp server, greedy, n-gram drafting): 35B GSM8K 90.83 vs 90.37, HumanEval+ 92.07 vs 92.07, MBPP+ 91.01 vs 91.27; Qwen3.8-Flash-Next GSM8K 92.87 vs 92.80 (n = 1,319); no significant difference (all p ≥ 0.42) | on; `GGML_CUDA_TQ_MM_V2=1` gives r5's mat-mat |
| `0017` llama: expert cache clamps the micro-batch | with `LLAMA_MOE_SSD=1`, a `-ub` larger than the cache takes (e.g. Ollama's 1024 or 2048) used to abort the server at start; it is now lowered to the limit with a warning, and the output is byte-identical to the same request at `-ub` = the limit (greedy text and top-8 log-probabilities, 35B, M5 Max). `LLAMA_MOE_CACHE_MAX_BATCH` now defaults to 512 in SSD mode (was 32), so `LLAMA_MOE_SSD=1` alone works at llama-server's default `-ub 512`; an explicit value is used as before. No effect without `LLAMA_MOE_SSD=1` | always |
| `0018` ggml-metal: expert cache, one command buffer per graph in every context | Metal only, async expert cache (`LLAMA_MOE_SSD=1 LLAMA_MOE_ASYNC=1`, the 16 GB mode): only the first context was switched to one command buffer per graph, so a second context in the same process could read the selected experts too early; `llama-bench`, which makes a new context per test, aborted on its tg test after a pp test. Every context is now switched. llama-server and llama-cli use one context: no output change (llama-server, 35B, 16 GB settings: tokens and top-8 log-probabilities bit-identical to 0017) | always |
| `0019` ggml-metal: DeltaNet decode fusions on by default | the two fusions of 0003 (gated-delta-net input preparation; RMS norm × weight × gate) are now on by default on Metal. **Outputs are bit-identical** to r6 (top-8 log-probabilities over 40 greedy steps at 12 / 4,180 / 14,900-token prompts, 35B TR2.25-G and TR2.27-GK, also in the 16 GB expert-cache mode) | on; `GGML_METAL_OPT_GDNPREP=0`, `GGML_METAL_OPT_NGATED=0` |
| `0020` ggml-metal: gated-delta-net state read from the cache | in a one-token decode graph, the gated-delta-net kernel reads each layer's state straight from the cache instead of copying it out first (2 MiB per layer per token). Bit-identical (as 0019) | on; `GGML_METAL_OPT_RSREAD=0` |
| `0021` ggml-metal: conv state in one kernel | the conv-state gather, concat and write-back of each DeltaNet layer run as one kernel. Bit-identical (as 0019) | on; `GGML_METAL_OPT_CONVRS=0` |
| `0022` ggml-metal: pre-encode the next graph | right after a decode graph is committed, the same graph is encoded again (in the same encoder ranges, so the same kernels) for the next token; it is used only if the graph is unchanged. Bit-identical (as 0019; test-backend-ops 474/474 on the trit types and 938/938 on the touched ops). Off with the async expert cache (16 GB mode), the profiler and captures. M5 Max, 35B TR2.25-G, llama-server with n-gram drafting, r6 -> r7 (0019-0022): decode ×1.31 (×1.28-1.33, 4 passes on a shared machine); prompts unchanged. 16 GB MacBook Air (expert-cache mode, only 0019-0021 act): ×1.05 | on; `GGML_METAL_PREENCODE=0` |
| `0023` llama: expert cache, segmented LRU | `LLAMA_MOE_SLRU=f` (0 < f ≤ 0.95): the expert cache keeps a protected share f of its slots for experts that were hit again; new experts enter the other share and are evicted from it first. Only which experts stay cached changes: **outputs are bit-identical** (top-8 log-probabilities over 40 greedy steps on 5 prompts of 12 to 4,180 tokens, Qwen3.8-Flash-Next (180B) TR2.31-G, 16 GB line); unset, the cache makes the same decisions as r7's plain LRU. 16 GB MacBook Air M5, 180B, the installer's 16 GB line with n-gram drafting, 16 prompts, 4 interleaved passes: decode ×1.029 (×1.016-1.039) with f = 0.7, energy per token ×0.97 | off; the 180B installer sets `LLAMA_MOE_SLRU=0.7` below 48 GB |
| `0024` llama: expert cache, prompt read-ahead | `LLAMA_MOE_PF_ALL=N` (tokens): with the asynchronous expert cache, for a micro-batch of at least N tokens the experts of the next layer that are not cached are read from the SSD while the GPU runs the current layer (prompt reading was strictly SSD, then GPU, layer by layer). Needs a cache that holds at least 3 layers' experts. Outputs bit-identical (as 0023, including the 4,180-token prompt). 16 GB MacBook Air M5, 180B, `-ub 2048`, N = 1024: 2,048-token prompts 152 -> 234 tok/s (time ×0.651, ×0.636-0.657, 4 passes × 2), 512-token prompts unchanged (the rule does not fire); N = 256 makes 512-token prompts take ×1.19 as long (it reads every expert) | off; the 180B installer sets `LLAMA_MOE_PF_ALL=1024` below 48 GB |
| `0025` llama: expert cache, read-ahead never evicts an expert in use | a read-ahead of the next layer's experts takes its slots from the head of the LRU list while the GPU may still run the layer just resolved; with 0023's segmented LRU only the unprotected share of the slots is evictable, so a large 0024 read-ahead could reach an expert that layer had just selected and overwrite it while the GPU read it. Found during the r8 gate on an M5 Max (the 4,180-token prompt differed from step 0 with `LLAMA_MOE_SLRU=0.7 LLAMA_MOE_PF_ALL=1024`; each variable alone was exact); never in a release. The read-ahead now stops at such a victim (counted as `# pf_guard` in the `LLAMA_MOE_STATS` file) | always |
| `0026` llama: expert cache, segmented LRU keeps one layer evictable | with 0023 every miss enters the unprotected share and is evicted from its head; if that share is smaller than a layer's experts (`LLAMA_MOE_SLRU` above about 0.83, or a small cache), a large prompt batch could evict its own new experts and the output changed, with or without 0024. The protected share is now capped so that at least one layer's experts (512 for Qwen3.8-Flash-Next) stay unprotected. Found during the r8 gate; never in a release. At the installer's 0.7 / 2,962 slots nothing changes | always with 0023 |
| `0027` llama: expert cache, prompt read-ahead of the predicted experts | `LLAMA_MOE_PF_PRED=N` (tokens, N > 1): with the asynchronous expert cache, for a micro-batch of at least N tokens (and below `LLAMA_MOE_PF_ALL`, which keeps precedence) the graph runs the learned next-layer predictor (`.trpw`) on up to 256 evenly spaced tokens of the batch (`LLAMA_MOE_PF_PRED_MAXT`), and the union of their top-k predicted experts of the next layer (k = `LLAMA_MOE_PF_PRED_K`, default 8) that are not cached is read from the SSD while the GPU runs the current layer. Only which experts are read ahead changes: outputs are bit-identical (as 0023). Prompts between N and about 1,000 tokens used to be read strictly SSD, then GPU, layer by layer (a "1,024-token" prompt is a 1,023-token batch plus the last token, so `LLAMA_MOE_PF_ALL=1024` never fired for it). 16 GB MacBook Air M5, 180B, `-ub 2048`, N = 64 with `LLAMA_MOE_PF_ALL=1024`: 512-token prompts 78 -> 95 tok/s (time ×0.831, ×0.822-0.853), ~1,024-token prompts 117 -> 168 tok/s (×0.696, ×0.683-0.709), 4 passes × 2; 2,048 tokens and up unchanged (`LLAMA_MOE_PF_ALL` reads them); decode unchanged (single-token batches are not affected). Keep N ≥ 64: on n-gram draft batches (N = 2) the extra reads made decode ×0.98 | off; the 180B installer sets `LLAMA_MOE_PF_PRED=64` below 48 GB |
| `0028` ggml-metal: barrier placement | every node of a fused group is checked against the current concurrency set (not only its first and last), and memory ranges that only touch no longer count as overlapping (`GGML_METAL_RANGE_STRICT`). Only where memory barriers go changes; no kernel and no value | on; `GGML_METAL_RANGE_STRICT=0` |
| `0029` ggml-metal: graph reorder across more ops | the concurrency reorder may move nodes across the MoE router's SOFT_MAX / TOP_K / ARGSORT, FLASH_ATTN_EXT, GATED_DELTA_NET and the hyper-connection ops (`GGML_METAL_REORDER_EXT`); every data dependency is kept. Decode barriers per token: 35B 719 -> 662, 180B 1,872 -> 1,787 | on; `GGML_METAL_REORDER_EXT=0` |
| `0030` ggml-metal: epilogues in the one-token mat-vec | up to three element-wise nodes after a one-token TQ / Q8_0 mat-vec (ADD, MUL, SCALE, SILU, SIGMOID) run in the mat-vec's store (`GGML_METAL_MV_EPI`). Each op uses its own kernel's expression, with an opaque value between ops so nothing is contracted or reassociated | on; `GGML_METAL_MV_EPI=0` |
| `0031` ggml-metal: hyper-connection pre in the hc_gate mat-vec | Qwen3.8-Flash-Next: the gated hyper-connection pre runs in the store of the Q8_0 gate mat-vec (`GGML_METAL_MV_HCPRE`, needs 0030); 88 dispatches and barriers less per decode token | on; `GGML_METAL_MV_HCPRE=0` |
| `0032` ggml-metal: MoE tail in one kernel | the MoE weighted reduction and the one or two residual ADDs after it run as one kernel that replays the unfused kernels stage by stage (`GGML_METAL_MOE_TAIL`) | on; `GGML_METAL_MOE_TAIL=0` |
| `0033` ggml-metal: RMS norm with a computed input | the fused RMS norm × weight computes and stores its input (the MoE tail, and on Qwen3.8-Flash-Next the hyper-connection post) instead of loading it (`GGML_METAL_NORM_PRO`: 1 both, 2 the hyper-connection post only, 0 off) | on (1) |
| `0034` ggml-metal: conv state and one-token SSM conv in one kernel | DeltaNet decode layers: the conv-state concat and the 4-tap SSM conv + SiLU in one kernel (`GGML_METAL_CONV_SSM`) | on; `GGML_METAL_CONV_SSM=0` |
| `0035` ggml-metal: fusions 0030-0033 only in small graphs | the MoE tail and norm prologue fuse only in graphs of up to 32 tokens and the epilogues only in one-token graphs (`GGML_METAL_FUSE_MAX_ROWS`, 0 = no limit), so prompt graphs keep r9's kernels and r9's compute buffer (Qwen3.8-Flash-Next 16 GB line: 866 MiB, r9 873); without this a 16 GB MacBook Air moved one layer to the CPU | 32 |
| `0036` ggml-metal: one-token mat-vec hoist | a one-token mat-vec moves up next to the first earlier mat-vec that reads the same input, so both run in one concurrent stage (`GGML_METAL_MV_HOIST`); order only | on; `GGML_METAL_MV_HOIST=0` |
| `0037` ggml-metal: expert mat-vec shape on Max / Ultra GPUs | the one-token TQ MUL_MAT_ID kernel runs 4 rows × 2 simdgroups when the GPU name has "Max" or "Ultra" (stock 8 × 1 elsewhere; `GGML_METAL_TQD_ID_NR0` / `GGML_METAL_TQD_ID_NSG`). Same lane split and order per row | Max / Ultra |
| `0038` ggml: scheduler hooks for a decode loop | user inputs copied without a backend sync, an input taken from a device tensor, and compute queued behind a caller-armed gate; inert unless a caller turns them on | inert |
| `0039` ggml-metal: decode-loop host support | same-context copies as one blit, completed command buffers released on every event, the other of two alternating pre-encoded graphs parked, and a host-opened gate (`GGML_METAL_DECLOOP=1`, set together with `LLAMA_DECLOOP`); `GGML_METAL_EVENT_SPIN=1` polls in event waits | off |
| `0040` llama: one-step-ahead greedy decode loop | `LLAMA_DECLOOP=1`: the GPU picks the next token (argmax) and the next one-token step is queued before the CPU reads anything; the emitted token is always the caller's own sampler's, and a queued step whose input was not that token is discarded (its cells removed, the recurrent state back on the cell it read). Logits bit-identical to the regular path. Not available with the expert cache (`LLAMA_MOE_SSD`), several sequences or rollback snapshots; tested on Metal only | off; the 35B installer sets it at 24 GB and up |
| `0041` llama-bench: decode loop | with `LLAMA_DECLOOP` set, `tg` runs on the loop | with 0040 |
| `0042` common: MTP catch-up queued behind the verify | with `LLAMA_DECLOOP` set, the MTP drafter's catch-up takes its state rows from the target on the GPU, so it is queued before the target batch has finished; same rows, same drafts | with 0040 |
| `0043` server: decode loop for greedy requests | with `LLAMA_DECLOOP` set, greedy requests on a one-slot server without drafting or with n-gram drafting only run on the loop; with an MTP draft model, the drafter's catch-up is queued before waiting for the target. Stops, wrong predictions and drafts discard the queued step, so the output and the memory left for the next request are those of the regular path | with 0040 |
| `0044` common, ggml-metal: host bundle for the 180B in memory | three host-side switches, each timing only: `LLAMA_SAMPLER_FAST_GREEDY=1` (a sampler chain that can only return the first maximum takes it straight from the logits; not with `n_probs`, grammar or penalties), `GGML_METAL_SYNC_SPIN=1` (poll the last command buffer instead of sleeping, at most `GGML_METAL_SYNC_SPIN_US`, default 40,000 µs), `GGML_METAL_TRUST_SCHED=1` (reuse the pre-encoded command buffer of a scheduler-split graph without the whole-graph compare) | off; the 180B installer sets them at 128 GB and up |
| `0045` llama: MoE expert cache, demand reads overlap the read-ahead | `LLAMA_MOE_SSD_OVERLAP=1`: the experts a token needs are read without waiting for the previous layer's read-ahead to finish; cache decisions unchanged | off; the 180B installer sets it below 48 GB |
| `0046` ggml-cuda: expert mat-mat, 6 column tiles per block | `GGML_CUDA_TQ_MM_ID_NT`: 0011's tensor-core mat-mat for the MoE experts (MUL_MAT_ID) now gives each CUDA block 6 tiles of 8 token columns instead of 1, so an expert's weights are read once for every 48 tokens routed to it instead of every 8. Each output column is computed as before, so **outputs are bit-identical** to `GGML_CUDA_TQ_MM_ID_NT=1` (r11): full logits at every prompt position and 16 greedy steps, prompts up to 4k tokens, 35B TR2.25-G and Qwen3.8-Flash-Next (180B) TR2.31-G on a DGX Spark; the one difference seen, at one position of a 4k-token prompt on the 180B, changes from run to run with either setting. DGX Spark, llama-bench pp2048 at `-ub 2048`: 35B 2,169 -> 3,699, 180B 891 -> 1,327 tok/s; decode unchanged | 6; `GGML_CUDA_TQ_MM_ID_NT=1` gives r11's |

## Ready-built binaries

No build needed: the [`llama.cpp-tr-b11721-r12` release](https://github.com/ternii-ai/tritq-vllm/releases/tag/llama.cpp-tr-b11721-r12) has this series
(0001-0046 on `ff5a233`) built for **macOS arm64** (Apple silicon, macOS 13.3+, Metal; CPU code for M1 / M2-M3 / M4+ picked at run time) and
**Linux arm64** (glibc 2.39+, e.g. Ubuntu 24.04 / DGX OS; CPU code for armv8.0 ... armv9.2 + SME picked at run time, plus CUDA for the
DGX Spark, sm_121, which needs the CUDA 13 runtime; without it the CPU is used). There is no x86-64 archive: build from source with `apply.sh`.
Earlier releases: [r11](https://github.com/ternii-ai/tritq-vllm/releases/tag/llama.cpp-tr-b11721-r11) (0001-0045, macOS and Linux arm64),
[r10](https://github.com/ternii-ai/tritq-vllm/releases/tag/llama.cpp-tr-b11721-r10) (0001-0044, macOS and Linux arm64),
[r9](https://github.com/ternii-ai/tritq-vllm/releases/tag/llama.cpp-tr-b11721-r9) (0001-0027, macOS and Linux arm64),
[r8](https://github.com/ternii-ai/tritq-vllm/releases/tag/llama.cpp-tr-b11721-r8) (0001-0026, macOS and Linux arm64),
[r7](https://github.com/ternii-ai/tritq-vllm/releases/tag/llama.cpp-tr-b11721-r7) (0001-0022, macOS and Linux arm64),
[r6](https://github.com/ternii-ai/tritq-vllm/releases/tag/llama.cpp-tr-b11721-r6) (0001-0018, macOS and Linux arm64),
[r5](https://github.com/ternii-ai/tritq-vllm/releases/tag/llama.cpp-tr-b11721-r5) (0001-0012, macOS and Linux arm64),
[r4](https://github.com/ternii-ai/tritq-vllm/releases/tag/llama.cpp-tr-b11721-r4) (0001-0011, macOS and Linux arm64),
[r3](https://github.com/ternii-ai/tritq-vllm/releases/tag/llama.cpp-tr-b11721-r3) (0001-0007, macOS arm64),
[r2](https://github.com/ternii-ai/tritq-vllm/releases/tag/llama.cpp-tr-b11721-r2) (0001-0006, macOS and Linux arm64, CPU only).
Each archive has `llama-server` (with the web UI), `llama-cli`, `llama-completion`, `llama-bench`, `llama-perplexity` and `test-backend-ops`.
The run lines below work with them as they are (`./llama-server` in the unpacked folder instead of `./build/bin/llama-server`).
On macOS, an archive downloaded with a web browser needs `xattr -dr com.apple.quarantine <folder>` once. The archives are made by
[`release/`](release/) (`build_macos_arm64.sh`, `build_linux_arm64.sh`); `--version` shows a local commit made by `apply.sh`, not an upstream one.

## Trained ternary models (`tools/`)

[`tools/ternary_gguf_to_tq9.py`](tools/ternary_gguf_to_tq9.py) re-packs a model that was trained ternary (weights already -1 / 0 / +1 times a
scale, e.g. PrismML's Ternary Bonsai) into TQ9_128, so it runs on the 0005 / 0006 aarch64 CPU kernels. It needs the model's F16 GGUF and a
ternary GGUF of it (Q2_0, TQ1_0 or TQ2_0 tensors mark which weights to re-pack; everything else is copied), and the `gguf-py` of a tree made by
`apply.sh` (Python 3 with numpy and PyYAML; Ubuntu 22.04's `python3-numpy python3-yaml` work). TQ9_128 takes 3.375 bits per weight, so the file is larger than a 2-bit ternary GGUF.

Ternary Bonsai 1.7B, one machine (DGX Spark, 4 Cortex-A725 cores, each build limited to the dotprod + fp16 CPU code a Neoverse-N1 runs;
`llama-bench` tg128 at 4 threads / pp512, two passes; KL divergence vs the F16 file on WikiText-2, 20 × 512 tokens):

| file | build | size | tok/s generate / prompt | KLD |
|---|---|---|---|---|
| `Q2_0_g64` (PrismML) | upstream llama.cpp 9f0e5098a | 0.49 GB | 21.7 / 27.8 | 0.0002 |
| `PQ2_0` (PrismML) | PrismML's llama.cpp fork 6447906bf | 0.46 GB | 27.3 / 35.6 | 0.0010 |
| TQ9_128 from this tool | this series, 0001-0006 | 0.73 GB | 41.8 / 57.2 | 0.0002 |

One CPU type and one model; not measured on a real Neoverse-N1 (the A725 cores run upstream's files 18-46 % faster than published N1 figures,
with the same ranking).

## Build

```bash
./apply.sh llama.cpp-tr && cd llama.cpp-tr
# macOS (Metal is on by default on Apple silicon)
cmake -B build -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF
cmake --build build -j --target llama-server llama-cli llama-bench llama-perplexity test-backend-ops
# Metal gate (needs ~14 GB free, ~2 min): must print "402/402 tests passed" and list tq9_128 / tq27_128 / tq81_128 cases.
# The Metal backend is named MTL0; a run that prints only "Skipping" tested nothing.
./build/bin/test-backend-ops -b MTL0 -o MUL_MAT,MUL_MAT_ID,GET_ROWS -p 'tq(9|27|81)_128'
```

## Run (Mac)

```bash
# 35B, fully in memory (Macs with >= 24 GB; 32 GB comfortable)
./build/bin/llama-server -m Qwen3.6-35B-A3B-TR2.25-G.gguf -c 4096 -fa on --jinja
# 35B on a 16 GB Mac: expert cache of 8,400 MiB (experimental; ~35 tok/s on a MacBook Air M5 16 GB with r3; r4 level with r3 there, same answers). One-line setup instead:
#   curl -fsSL https://raw.githubusercontent.com/ternii-ai/tritq-vllm/main/mac/qwen36-35b.sh | bash
caffeinate -ims env LLAMA_MOE_SSD=1 LLAMA_MOE_CACHE_MIB=8400 LLAMA_MOE_CACHE_MAX_BATCH=512 LLAMA_MOE_ASYNC=1 GGML_SCHED_COPY_CB_FIRST=1 ./build/bin/llama-server -m Qwen3.6-35B-A3B-TR2.25-G.gguf -c 4096 -fa on --jinja -np 1
# Qwen3.8-Flash-Next TR2.31-G on a 16 GB Mac (8 shards + the .trpw predictor in one folder; needs 0007). One-line setup instead:
#   curl -fsSL https://raw.githubusercontent.com/ternii-ai/tritq-vllm/main/mac/qwen38-16gb.sh | bash
caffeinate -ims env LLAMA_MOE_SSD=1 LLAMA_MOE_CACHE_MIB=6750 LLAMA_MOE_CACHE_MAX_BATCH=512 LLAMA_MOE_ASYNC=1 GGML_SCHED_COPY_CB_FIRST=1 \
GGML_METAL_OPT_GDNPREP=1 GGML_METAL_OPT_NGATED=1 GGML_TQ_NO_REPACK=1 \
./build/bin/llama-server -m Qwen3.8-Flash-Next-TR2.31-G-00001-of-00008.gguf -c 4096 -fa on --jinja -np 1 --cache-ram 0 --reasoning off
# Qwen3.8-Flash-Next TR3-G (experimental; 10 shards, point -m at the first). Expert cache 35000 (64 GB and up), 13501 (32-48 GB),
# 6750 (24 GB), 5900 (16 GB); measured by capping memory on a 128 GB M5 Max, not on real smaller Macs. 0003's two fusions are on in every measurement.
LLAMA_MOE_SSD=1 LLAMA_MOE_CACHE_MIB=35000 LLAMA_MOE_CACHE_MAX_BATCH=512 LLAMA_MOE_ASYNC=1 GGML_SCHED_COPY_CB_FIRST=1 \
GGML_METAL_OPT_GDNPREP=1 GGML_METAL_OPT_NGATED=1 GGML_TQ_NO_REPACK=1 \
./build/bin/llama-server -m Qwen3.8-Flash-Next-TR3-G-00001-of-00010.gguf -c 4096 -fa on --jinja -np 1 --cache-ram 0
```

The 35B expert-cache measurements and the Qwen3.8 replay and accuracy runs used patches 0001-0004 (the Qwen3.8 server runs used
the full series with `GGML_TQ_NO_REPACK=1`); 0005 (on by default on aarch64) has not been timed with the expert
cache, so those two command lines turn it off (`GGML_TQ_NO_REPACK=1`), which gives the measured configuration. Speeds,
memory and accuracy for it are on the `Ternii/Qwen3.8-Flash-Next-TR3-G-GGUF` model card.

`--cache-ram 0` turns off llama-server's host-memory prompt cache (default up to 8 GiB). With it on, the Qwen3.8 server's memory grew by
about 235 MiB per request until that cache filled (about 35 requests): up to 8 GiB of ordinary memory on top of the expert cache and
the model's wired memory. With it off, the server's footprint stayed flat. The 35B memory and accuracy figures came from
llama-completion and a replay tool; llama-server was only timed (4 requests), so its prompt cache was never part of the 35B memory
figures. On a tight memory budget, adding `--cache-ram 0` to the 35B lines is the safe choice.

The cache settings above are the measured configurations; they were measured at 4k context only, and single-sequence only (hence `-np 1`; llama-server otherwise defaults to 4 slots). With `LLAMA_MOE_SSD=1` the
micro-batch is capped at `LLAMA_MOE_CACHE_MAX_BATCH` (512 by default since 0017): a larger `-ub` is lowered to it with a warning. Other cache knobs (`LLAMA_MOE_SSD_THREADS`, `LLAMA_MOE_SSD_CHUNK`, `LLAMA_MOE_PRELOAD`,
`LLAMA_MOE_ASYNC_*`, `LLAMA_MOE_STATS=<file>`) are for tuning and diagnostics. `LLAMA_MOE_ASYNC=1` needs `GGML_SCHED_COPY_CB_FIRST=1`
(0004 aborts on ASYNC without it). On the 35B 16 GB line async is measured output-identical to the sync cache path (greedy 8/8, raw
logits) and +30 % sustained decode; it was measured at `-np 1` with sequential requests, 4k context and short prompts only — concurrency,
cancelled requests and long prompts are untested.

Qwen3.6 runs in thinking mode by default with `--jinja`: a short question can spend 1,000+ tokens in `reasoning_content` before
any answer (3 of 4 test requests hit a 1,024-token limit). For a quick test, start the server with `--reasoning off` (at ff5a233 this
replaces the deprecated `--chat-template-kwargs '{"enable_thinking":false}'`), or send `"chat_template_kwargs": {"enable_thinking": false}`
in the request, or raise `max_tokens`. These switches are standard llama.cpp options; we did not run them in our measurements.

## Known limitations

- **0007 changes the expert-cache path for every model that uses it** (`LLAMA_MOE_SSD=1`): the GPU filler runs for the 35B
  too (output unchanged in a 4-prompt check; the read-ahead itself applies to Qwen3.8-Flash-Next only), and the 8-expert default applies to the Qwen3.8-Flash-Next TR3-G file as well, where its
  accuracy has not been measured: set `LLAMA_MOE_EXPERTS=0` to keep 10 experts there. `LLAMA_MOE_PRED=0 GGML_METAL_MOE_SPIN=0
  LLAMA_MOE_EXPERTS=0` gives 0004's behaviour back. Run Macs on 0007 under `caffeinate -ims` (or another power assertion): without it the
  base M5's GPU clocks down and decode is much slower.
- **CUDA (0009, 0011-0016, 0046) has been built and tested on a DGX Spark (GB10, sm_121, CUDA 13.0) only.** There, with n-gram drafting on code
  edits, the 35B is level with Q4_K_M since 0012 (149.9 vs 148.0 tok/s, 6 passes; 139.2 with 0011's mat-mat); on maths, chat and documents it is ahead. `GGML_CUDA_TQ_MM=0
  GGML_CUDA_TQ_MT=0` gives 0009's plain kernels back.
- The fast CPU path (0005) is aarch64 only. x86 gets 0010's AVX2 dot product (exact, not repacked); its speed is not published here.
- `test-backend-ops` does not exercise 0005's repacked path (it never places weights in the CPU repack buffer), so a passing CPU run there does not test it.
- **`LLAMA_MOE_CACHE_MAX_BATCH`** defaulted to 32 in 0004-0016, below llama.cpp's default 512-token micro-batch, and with
  `LLAMA_MOE_SSD=1` any `-ub` above it aborted at context creation. Since 0017 the SSD mode defaults to 512 and lowers a larger `-ub`
  to the limit instead (larger prefill batches still need the knob raised, at the cost of GPU memory). An unparsable value (read as 0)
  still aborts.
- Up to r5 the 0004 patch's commit message said "Output is unchanged versus the fully resident model"; that was not exact: on Metal the
  cache path differs from the fully resident path by float rounding from operation fusion (see the 0004 row above). r6 corrects the
  message; the code is unchanged.
- GGUF type ids 44-46 are used only by this series and may collide with future upstream llama.cpp types.
