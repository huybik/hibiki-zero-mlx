# Tranche translation (VI↔EN)

Read when touching `training/tranche/translate.py` or the `mt` env of `training/tranche/box/envs.sh`,
or translating the tranche on the box.
Back to [CONTEXT.md](../../CONTEXT.md) · [real-vi-tranche](real-vi-tranche.md#pipeline) ·
[Running](#running) · [Speed](#speed) · [Replies](#replies) · [Bake-off](#bake-off)

## Running

`training/tranche/translate.py`, in `/workspace/envs/mt` (`box/envs.sh mt`), translates in vLLM in its own process
using a single model for both directions: **`Qwen4-35B-A3B`** in NVFP4 (Apache-2.0, 2026-12-03;
`RadixArk/Qwen4-35B-A3B-NVFP4`@`7d83fac`) on any GPU, in the same 30.9 GiB of it (`GPU_MEMORY_GIB`, an RTX 5090's
0.97). User, 2026-12-05: "use the new qwen 4 35b instead of qwen 3.8 27b", optimized for the 5090; "use nvfp4 or
fp4 only, on anycard, if memory free we just run something else with mps".
`--direction vi-en` (default) writes `<root>/<source>/text_en/<shard>.parquet` (`id`, `text_en`); `--direction
en-vi` uses the spoken-Vietnamese TTS prompt with the quality gate flipped and writes
`<root>/<source>/text_vi/<shard>.parquet` (`id`, `text_vi`).

- `envs.sh mt` installs vLLM's main-branch wheel @`e83a7cd` (`0.35.0rc1.dev275`; no release has Qwen4, whose MoE
  landed in vllm#71659) with torch 2.14.0+cu132 (the wheel's CUDA), then `vllm download-kernels`: FlashInfer's
  cubins and its jit cache, cu130's under CUDA 13.2 (FlashInfer publishes none for 13.2 and picks it itself).
- On a 5090 it takes the GPU memory voice and the ASR server hold, so translation and voice take turns: stop voice
  and the ASR server, run `translate.py <source> --shards FIRST:` over the pushed shards, `ingest push <source>
  --part text_en` (or `text_vi`), then restart them. A bigger card keeps the rest of its memory for other jobs
  beside it, under MPS like asr and voice ([tranche-box](tranche-box.md#jobs)); `--gpu-memory` sets another share.
  Twelve shards (`GROUP = 12`, `--group`) go into each
  generate call to keep the 5090 batch saturated across shard tails, while the next group is read in parallel.
- The model: the Qwen3.5/3.6-35B-A3B backbone (40 layers: 30 GDN and 10 sparse-attention, whose indexer keeps 2,048
  tokens, all of ours; 256 experts, 8 routed + 1 shared, 3B active) with 4-stream hyper-connections and a 10M-row
  n-gram table (PLE) at layer 2, which vLLM keeps in pinned host memory and reads over UVA. RadixArk's build: routed
  experts NVFP4 W4A4, the rest BF16, the table FP8. By its shard headers the GPU holds 22.1 GiB (experts 16.9,
  attention, GDN, shared experts and hyper-connections 3.4, embeddings and `lm_head` 1.9; MTP's 1.6 and vision's
  0.8 not loaded: `language_model_only`, no speculative decoding) and host RAM 19.1 GiB. vLLM reads its
  `modelopt_mixed` quantization from `config.json`. An open vLLM recipe PR (vllm#71847) served it on one 5090.
  The code `trust_remote_code` runs from it is Qwen's (diffed 2026-12-05: `processing_qwen4.py` the same; the
  tokenizer Qwen's of 12-03, before a logging and training-label change, the same ids for our prompts).
  Pin a new revision only after diffing its `*.py` against Qwen's.
- Defaults, set 2026-12-05 for the 5090 without a card, unmeasured on Qwen4, the same on every card: from the
  35B-A3B that ran there (Index-Translate, 20.9 GiB, 512 seqs at 0.95, [below](#prior-index-translate-35b-a3b-baselines-before-2026-11-28))
  and the 27B's sweep. `gpu_memory_utilization` 30.9 GiB's share, `max_num_seqs=512` (stepping down 384, 320, 256, 192 while
  vLLM finds too few Mamba cache blocks), `max_num_batched_tokens=6144`, `max_model_len=2048` (`1024` if `--window
  1`), `mamba_ssm_cache_dtype=bfloat16` (the config's float32 halved), `kv_cache_dtype=fp8` (vLLM's sparse attention
  refuses NVFP4 KV, the format Qwen trained, on SM12x; vllm#71847 found FP8 KV the roomier on the 5090 anyway: 59,941
  tokens against 56,880; `--kv-cache-dtype nvfp4` on SM89–SM10x cards), `attention_config.indexer_kv_dtype=fp8` (auto is bf16; vLLM's recipes set fp8),
  `dtype=bfloat16`, `trust_remote_code=True` (Qwen4's tokenizer), `language_model_only=True`,
  `async_scheduling=True`, `enable_prefix_caching=False` (a hybrid block spans more tokens than the instruction),
  `OMP/OPENBLAS/MKL_NUM_THREADS=1`, and 14 coarse CUDA graph sizes (`1..512`; on the 27B they cut capture from 10 s
  / 0.96 GiB to 3 s / 0.38 GiB). GPUs without FP4 tensor cores (Hopper) run the experts on vLLM's
  16-bit-activation kernels (Marlin), slower than FP8 there; the FP8 caches need SM89+.
- Prompts go in as token ids from Qwen4's own chat encoder (`apply_chat_template(..., tokenize=True,
  enable_thinking=False)`, one batched call, ~5,700 prompts/s on the Mac), as vLLM's `qwen4` renderer does: it
  tells control tokens from text, so tokenizing the rendered text can give other ids. Qwen4 reads
  `enable_thinking=False` as `reasoning_effort="off"` (the same ids: a system turn "Reasoning effort is set to
  off." and an empty `<think></think>`), and Qwen3.x as its own switch, so `--model nvidia/Qwen3.8-27B-NVFP4-QAD`
  runs the 27B for an A/B on this env (its ids equal the old render-then-tokenize path's).
- Before its first full run: FLEURS dev both ways and the 40k sweep's slices against the 27B
  ([below](#the-40k-runs-sweep-2026-11-30), today's prompts: 79.7 r/s vi→en, 70.0 en→vi, FLEURS chrF 64.98 /
  60.41), EN→VI digits kept (/20; the 27B 3), CJK leaks and window acceptance; then sweep `max_num_seqs` (startup
  logs the cache's blocks), `max_num_batched_tokens` (the Index-Translate 35B ran 16384), the NVFP4 MoE backend
  (FlashInfer CUTLASS led for that 35B) and the n-gram table's host reads, profiling GPU kernels as
  [CONTEXT](../../CONTEXT.md) asks.
- Default prompt packing (`w8_terse`): packs up to `--window 8` consecutive same-doc rows (≤ `--max-window-chars
  2400`, `--window-context-rows 0`, terse prompt showing the reply format as `1|English`, `2|English`, …) into one
  request, and merges packed windows
  plus any leftover singletons into **one** longest-first pre-tokenized `TokensPrompt` greedy pass so mixed
  datasets never drain the GPU twice. `--pack-independent` defaults on for `vivoice` (all docs are singletons)
  and off elsewhere. A window is accepted only when every line parses `1..n` and passes `bad()`; rejected
  windows fall back to single-row translation (with up to `CONTEXT_ROWS = 2` earlier doc rows, per-row
  `max_tokens` tight to `bad()`'s length gate, deduplicated on greedy try 0). Failed singletons from the merged
  pass skip directly to sampled retries with token bans.
- Every engine and packing knob has a CLI flag (`--window`, `--max-window-chars`, `--window-context-rows`,
  `--no-terse-prompt`, `--pack-independent`, `--max-num-seqs`, `--max-model-len`, `--max-num-batched-tokens`,
  `--kv-cache-dtype`, `--mamba-ssm-cache-dtype`, `--no-coarse-cudagraph`, `--model`, `--quantization`,
  `--no-async-scheduling`).

## Speed

### Qwen3.8-27B RTX 5090 sweep (2026-11-28, the packing defaults)

Nine-arm validation on box `62513802` (`vllm==0.34.0`, `torch==2.14.0+cu130`, `flashinfer==0.7.3`,
`nvidia/Qwen3.8-27B-NVFP4-QAD`, alone on GPU). Datasets: FLEURS-vi dev (361), YODAS shard 0000 (4,000 rows,
213 VI chars/row), GigaSpeech 2 Archive 50 (2,000 rows vs Muse), FLEURS-en dev (392), and mixed `en_speech_val`
(300 = 150 Common Voice + 150 consecutive Libriheavy vs Sonnet 5.5). Raw logs and `summary.json` in
`/Volumes/data/hibiki-zero-evals/box-62513802/q38-5090opt-2026-11-28/`:

| Arm | Init | YODAS 4k | Arch 50 2k (chrF / BLEU) | `en_val` 300 (chrF / BLEU) | FLEURS vi · en |
|---|---:|---:|---:|---:|---:|
| Bake-off `K=1` (`seqs=256`, `16k` batched, 51 CGs) | 93.7 s | 31.2 r/s *(2k)* | 73.6 r/s (70.16 / 44.63) | 41.8 r/s *(K=1)* | 64.85/37.77 · 59.23/39.08 |
| `base_w6` (merged `W=6 ctx=1`, `0.95`, `seqs=256`, 51 CGs) | 117.7 s | 41.4 r/s | 107.7 r/s (70.18 / 45.10) | 47.2 r/s (63.42 / 44.20) | 64.37/36.81 · 59.62/39.16 |
| `vram_w6` (`0.97`, `seqs=384`, `batched=6144`, 13 CGs, `len=1536`) | 41.4 s | 47.3 r/s | 125.5 r/s (70.32 / 45.39) | 45.4 r/s (63.34 / 44.06) | 64.46/37.16 · 59.60/39.97 |
| `bf16kv_w6` (`vram_w6` + `kv_cache_dtype=auto`, FlashAttn v2) | 37.4 s | 46.7 r/s | 125.5 r/s (70.18 / 45.28) | 46.7 r/s (63.33 / 44.12) | 64.34/36.98 · 59.48/39.46 |
| `compile_w6` (`vram_w6` + `CompilationMode.VLLM_COMPILE`) | 37.3 s | 47.1 r/s | 125.8 r/s (70.32 / 45.39) | 45.7 r/s (63.34 / 44.06) | 64.46/37.16 · 59.60/39.97 |
| `w8_ctx0` (`vram` + `W=8`, `max_chars=2400`, `ctx=0`, `len=2048`) | 37.3 s | 50.3 r/s | 129.7 r/s (69.89 / 44.70) | 45.7 r/s (63.38 / 44.33) | 64.44/37.05 · 59.46/39.42 |
| **`w8_terse` (default: `w8_ctx0` + terse window prompt)** | **37.3 s** | **51.5 r/s** | **138.0 r/s** (**70.26 / 45.48**) | **46.6 r/s** (63.87 / 44.65) | 64.27/36.83 · 59.56/39.72 |
| `w10_terse_indep` (`W=10`, `3000` chars, `pack_independent=True`) | 37.3 s | 48.9 r/s | 134.1 r/s (70.25 / 45.29) | 25.2 r/s (64.47 / 46.42) | 64.27/36.83 · 59.56/39.72 |

- **`w8_terse` wins end-to-end:** **+65.2%** on YODAS vs `K=1` (`51.5 r/s`, 98.1% GPU, 525 W, 99.0% window accept,
  0 failed rows), **+87.4%** on Arch 50 (`138.0 r/s`, 99.6% accept, highest Arch 50 BLEU `45.48` of all 9 arms),
  and `46.6 r/s` on mixed `en_speech_val` (`63.87 / 44.65`, 100% accept, 0 failed rows) with `37.3 s` init.
  At `51.5 r/s`, YODAS's ~5.2M rows take ~28.0 5090-hours (~185k rows/hr).
- **Rejected arms & hardware limits:**
  - `kv8_w6`: explicit `kv_cache_memory_bytes=8 GiB` failed at startup (smaller than `vram_w6`'s `11.21 GiB`
    available; could not fit 384 Mamba blocks).
  - `compile_w6` / `compile_bf16kv_w6`: vLLM 0.34.0 auto-enables `VLLM_USE_BREAKABLE_CUDAGRAPH=1` on hybrid GDN
    models and overrides `CompilationMode.VLLM_COMPILE (3)` back to `NONE (0)` — identical to `vram_w6`.
  - `w10_terse_indep`: `W=10` crosses a second 832-token hybrid KV block on YODAS and increases window fallback;
    packing singletons into 44 windows on a 300-row slice under-saturated batch size (`25.2 r/s`), so
    `--pack-independent` defaults on only for `vivoice` (where 12-shard groups produce 1,000+ windows).
  - No native MTP (grafted and measured [below](#the-40k-runs-sweep-2026-11-30)): `Qwen3.8-27B-NVFP4-QAD` has 11 `mtp.layers.0.*` keys but omits `mtp.fc.weight`; 0 calibrated
    KV scales (`k_scale=v_scale=q_scale=0`, so `fp8` KV uses dynamic scaling; `bf16` KV is within 1%).

### The 40k run's sweep (2026-11-30)

`/workspace/gen40k/mtbench/` (`bench.py`, one arm a process, `arms.sh`; logs and `out/<arm>.json`): YODAS3 vi 0023's
first 4,000 rows (137 chars a row, the cleaned sources' kept rows 62–130), yodas_en 0100's first 3,000 (134; kept
132), FLEURS dev both ways. Default `w8_terse` 78.1 r/s vi→en, 64.8 r/s en→vi (3 runs each, ±1%); shard 0000's
213-char rows made the 11-28 sweep's 51.5. GPU busy 100% and at its 575 W cap (SM ~2,650 of 3,090 MHz), host CPU ~4%,
no gap between groups. Torch profile of 1,200 rows (`prof.log` in
`/Volumes/data/hibiki-zero-evals/box-62513802/mt-sweep-2026-11-30/`): NVFP4 GEMMs (CUTLASS `GemmUniversal`) 48%, GDN
27% (its recurrent decode 20%), FP8 GEMMs (cuDNN) 8%, attention 3%, FP4 activation quantisation 3%. Classify kernels
by family, not `e4m3` in the name: NVFP4's block scales are `ue4m3` too (a first count called 51% FP8).
- CUTLASS for the 27B's FP8 W8A8 layers (`kernel_config={"linear_backend_per_quant": {"fp8_w8a8":
  "cutlass"}}`, FlashInfer's by default): 80.2 r/s vi→en, 66.3 en→vi (3 runs), FLEURS chrF 64.47 / 60.49 against
  64.59 / 60.23. The key is the quant scheme (`nvfp4_w4a4`, `fp8_w8a8`): `nvfp4` or `fp8` is ignored silently.
  Qwen4's NVFP4 build has no FP8 linear layers, so it is gone.
- NVFP4 W4A4 backends all slower than FlashInfer CUTLASS (78.1): vLLM's CUTLASS 75.3, FlashInfer B12x 75.1, cuDNN
  70.6, B12x 62.5; FlashInfer CuTe-DSL runs out of memory starting at 0.97.
- Wider windows: `W=12` (3,600 chars) 74.4 r/s, `W=16` 69.9; chrF +0.2–0.5. `max_num_seqs=256` 77.4;
  `max_num_batched_tokens` 4096 77.8, 8192 77.1.
- MTP speculative decoding, the base model's `mtp.*` (Qwen/Qwen3.8-27B@37561816, last shard) grafted onto the
  NVFP4 checkpoint (a new index over the checkpoint's shards and the `mtp.*` file; deleted): 1 token 63.1 r/s vi→en (87% accepted; KV cache halved to
  61k tokens, 256 seqs at most), faster only on FLEURS's short batch (62.6 against 44.5); 2+ tokens refuse our
  `logit_bias`/`min_p`. Not taken.
- **Taken: the window prompts show the reply format numbered** (`1|Vietnamese`, `2|Vietnamese`, …), not as
  `n|Vietnamese`, which the model copied into whole windows ("1|n|Có một quý ông…", also `N|`, `h|`):
  `parse_window` kept it as the line's text (1.84% of the 40k run's yodas_en, 0.06–0.39% of the Vietnamese
  sources', [data-40k](data-40k.md#state)). 2026-12-02, each arm without a rule against it (`gen40k/mtbench/
  prompt_arms.sh`, plus yodas_en 0101's first 20,000 rows): today's prompt 433 echoes in 27k rows (2.2%, 1.85%
  en→vi; 8 of 4,000 vi→en), numbered 0, "numbered as in the input" 0 but 98.2% of vi window rows accepted. Numbered:
  window rows accepted 99.6% vi, 99.1% en (99.2, 99.0); 79.7 / 70.0 r/s (80.6 / 70.2); FLEURS chrF 64.98 / 60.41
  (64.64 / 60.73, within reruns' 60.2–60.8). Zero in 27k bounds the rate under ~0.011% (95%); with no rule
  against it an echo passes into the text, as it did before PR #249's rule, which this removes (user, 2026-12-02:
  "if prompt work remove the hard check").
- Translation output length: en/vi characters p1 0.71, p50 1.06 on 40+-char rows, 0.05% under 0.5 (dates and
  fillers said shorter); vi/en p1 0.75. No truncation to catch.

### Prior Index-Translate-35B-A3B baselines (before 2026-11-28)

Recorded in `/Volumes/data/hibiki-zero-evals/box-62513802/translate-5090opt-2026-11-28/` (2026-11-28, RTX 5090,
NVFP4 build) and earlier runs:

- `Index-Translate-35B-A3B-preview-FP4` (512 seqs, bf16 SSM, fp8 KV): `50.5–51.8 r/s` YODAS (`K=1`, `70.3–70.7 r/s`
  at `W=4–8`), `110.0 r/s` Arch 50 (`K=1`, `168.6–189.0 r/s` at `W=4–8`). Rejected: fp8 KV + fp32 SSM (capped at
  256 seqs, `39.7 r/s`), `marlin` (`47.8`), `b12x` (`40.0`), `flashinfer_b12x` (OOM at 512), `mtp_tokens=1`
  (`model_mtp.safetensors` lacks NVFP4 scales).
- Earlier production runs: YODAS pilot (23 shards, 264,665 rows, 5090 at 256 seqs): `44 r/s`, 99.8 min, 10
  failed (9 recovered on rerun, 1 blanked). H100 FP8 35B (GigaSpeech 2, 2026-11-07): `204 r/s` alone (`125 r/s`
  beside ASR at 0.75 GPU, CPU-bound before async scheduling and pre-tokenization).

## Replies

- GigaSpeech 2's transcripts are all capitals: a transcript all in capitals goes in lowercased, because kept,
  the model answers in capitals (Muse did on 5.7% of archive 50's rows), and such rows broke in the TTS 59.8% of
  the time against 21.3% (archives 13–24).
- The first try is greedy with thinking off. A reply is tried again, sampled (temperature 0.7, top-p 0.8,
  top-k 20, a fresh seed each try: the engine's own is fixed), up to six tries in all (`TRIES`; the later ones
  cover a few rows a group, in seconds). The second half of the tries, and every try of a row that failed in an
  earlier run, drop the context rows. A reply is tried again when it is:
  - cut at its `max_tokens`, or empty;
  - holding letters of a script its Vietnamese lacks. The 35B writes some Sino-Vietnamese names in Chinese
    ("King Tran Thai宗" for Trần Thái Tông), so a row's later tries may not emit the token ids its earlier
    replies wrote such letters with (`logit_bias` −100; exact ids, since a letter also hides in multi-letter
    tokens such as 太宗 and 江湖 and in byte pieces, which decode to U+FFFD; the newest 1,000, under vLLM's
    1,024 a request. Its `bad_words` would block single-letter tokens only, and raises past 128);
  - holding brackets its Vietnamese lacks ("[Name]", "[a specific time]");
  - left in Vietnamese: two of 25 frequent Vietnamese words, each with a diacritic. Words that are also name
    syllables stay out: ASCII ones (trong, khi: "Nguyen Phu Trong" is right), and như, lại, từ, which a name
    left with its diacritics holds ("Như Xuân"). Some rows come back as their own Vietnamese, capitalized,
    every try ("Bà Hằng kể lúc đó…"), so the row's later tries may not emit the tokens that reply wrote
    Vietnamese letters with;
  - on a try under such bans, or for a row that failed in an earlier run, holding any Vietnamese letter (after
    NFC) or combining mark, or two different ones of 23 of those words written without diacritics, lowercase and
    whole ("do" and "den" left out: they are English; Thi in a name, I've and co-founder don't count). The
    model dodges a ban with the word's first token and another ending: Chị is 'Ch'+'ị', so "ChỊ Huong", "Bá
    Hàng", "Cà khịa" for đá cầu. Such a reply bans its Vietnamese-letter tokens too. Some dodges stay
    English-looking and pass ("Chia Hoa" for chị Hòa, "Lawyer Thang" for luật sư Thơm; reruns wrote
    "Shuttlecock kicking" for đá cầu but still guessed names: "Chic Huong" for chị Hương). Over all 3.65M local
    GigaSpeech 2 rows the folded words fired on 64 before "den" left and distinct words counted, about half
    correct English ("gambling den … gambling den", "de la Mora"); a Vietnamese letter is in 0.54% (names kept
    with diacritics), so only strict rows are held to it. 13 capital letters (Ẻ, Ỗ, Ũ…) have no token and
    decode as byte pieces, so they reject a reply but are never banned;
  - from a prompt with context rows, longer than 2.5× its Vietnamese's characters plus 20: the model now and
    then translates the context rows too (1 in 2,000 rows of the bake-off; English runs ~1.2× the Vietnamese).
    Without context rows, longer than 4× plus 40: only a reply that runs on.
- Dropping the context costs meaning on some rows: the tight gate rejects a right expansion with context ("nội
  ngoại sản nhi" as "internal medicine, surgery, obstetrics and gynecology, pediatrics", 65 characters against
  62.5), and the context-free tries then write "internal and external, products and children"; 6 of 42 rerun
  rows lost meaning so ("Bác sĩ Bạch Thị | Chính cảnh báo" as "The main warning"). A looser gate (2.5× plus 50)
  would keep both expansions but let short rows' leaks through; at ~1 row in 50,000 it stays.
- The 35B keeps the diacritics of 0.73% of its rows' names ("Đỗ Hoàng Việt"; Muse 0.05%) despite the prompt;
  only a row already retried under bans is rejected for them.
- A row failing every try keeps `text_en` null, is logged with its last reply, and is not voiced (GigaSpeech 2's
  giga/185-325-10 came back "[crowned]" in brackets every try; in the 40k run, lists of names said the same in
  both languages, ~1 row in 10,000). A rerun tries only the null rows, sampled from the first try; a row already written is never translated again,
  as it may be voiced.
- A run stops when more than half the rows of a try over more than 5,000 fail it, or once more than 1% of the
  rows it has tried fail every try (checked after each group, past 5,000); a lock keeps a second run off the
  same folder. Shards are written `GROUP` at a time, once all their rows are done, so a crash loses the group in
  flight.
- Who translated what: Muse Spark 1.3 Contributor through OpenRouter the first tranche and GigaSpeech 2
  archives 13–50, in batches of up to 40 consecutive rows (all 840,520 rows of the first tranche in ~55 min for
  $9.75; it wrote Chinese mid-sentence in 22 of the first 24,681 rows: "the keeper of the江湖 ledger");
  Index-Translate-35B-A3B from archive 51 through the YODAS pilot; `Qwen3.8-27B` from 2026-11-28 through the 40k
  run (2026-12-02); `Qwen4-35B-A3B` from the next run on ([real-vi-tranche](real-vi-tranche.md#pipeline)).

## Bake-off

Bake-off, 2026-11-06, vLLM 0.33 beside the ASR server, greedy, thinking off. FLEURS dev: its 149
sentences against their English. Archive 50: its first 2,000 rows, lowercased, against Muse's
English, both lowercased (Muse's misplaced lines count against every system). chrF/BLEU:

| Model, prompt | FLEURS dev | Archive 50 |
|---|---:|---:|
| Index-Translate-35B-A3B, a row per prompt, short | 65.1 / 37.7 | 70.5 / 42.6 |
| Index-Translate-9B, a row per prompt | 64.7 / 36.8 | 69.1 / 40.4 |
| Index-Translate-9B, a row per prompt, short | 64.8 / 36.7 | 68.7 / 40.1 |
| Index-Translate-9B, the card's prompt (Chinese, no context) | 63.6 / 35.4 | 64.4 / 34.4 |
| Index-Translate-9B, Muse's 40 numbered lines | 63.8 / 36.4 | 66.2 / 41.1 |
| Hy-MT2-30B-A3B, a row per prompt | 63.1 / 35.1 | |
| Hy-MT2-30B-A3B, Muse's 40 numbered lines (39 replies split) | 58.8 / 29.3 | 54.6 / 26.4 |

- "A row per prompt": the fragment instruction (translate exactly, leave an unfinished sentence
  unfinished), the doc's two earlier rows as context, names without diacritics, no brackets.
  Without the last two rules 8.3% of rows kept Vietnamese diacritics on names (Muse 0.05%), and
  a few added `[he]`. In 40-line batches the 9B moved words between neighbouring lines (the 35B in windows
  of 4–8 kept its FLEURS and archive 50 scores: [Speed](#speed)).
- On FLEURS, Gemini 2.5 Flash scored 66.8, Muse 66.6, Gemini 3.1 Flash-Lite 66.3, DeepSeek V3.2
  64.8 and Claude Haiku 4.5 63.6 (OpenRouter, Muse's 40-line prompt).
- Speed on archive 51 (19,707 rows), served over HTTP to a Python client: the 9B 70 rows/s
  (prefix caching on: each sequence's aligned state took ~1,000 tokens of cache and capped the
  batch near 345), 84 rows/s with it off; the 35B 110 rows/s. The GPU sat at 46% and ~300 W while
  the client's 512 threads held a core: in-process generation replaced the server.

### Qwen 3.5 / 3.6 / 3.8 NVFP4 bake-off (2026-11-28, RTX 5090)

Head-to-head on box `62513802` (`vllm==0.34.0`, `bf16` SSM + `fp8` KV, `enable_thinking=False`, greedy attempt 0 + retry loop; raw logs and full sample dumps in `/Volumes/data/hibiki-zero-evals/box-62513802/qwen-bakeoff-2026-11-28/`):

**VI→EN** (`fleurs-vi` dev 149 human refs; Giga Arch 50 2k vs Muse; YODAS 0000 2k):

| Model (NVFP4) | `seqs` | FLEURS-vi | Arch 50 `K=1` | Arch 50 `W=6` (acc) | YODAS 2k |
|---|---:|---:|---:|---:|---:|
| **`Index-Translate-35B-A3B-preview-FP4`** *(Qwen3.5 MT)* | **512** | **64.91** / 37.31 | 69.88 / 41.61 (**111.0 r/s**) | **70.83 / 45.62** (179.2 r/s, 100%) | 49.2 r/s (429 W) |
| `nvidia/Qwen3.6-35B-A3B-NVFP4` | 512 | 64.21 / 36.86 | 68.54 / 42.58 (110.7 r/s) | 68.80 / 44.33 (**200.8 r/s**, 99.7%) | **52.2 r/s** (423 W) |
| `nvidia/Qwen3.8-27B-NVFP4-QAD` *(dense 64L)* | 256 | 64.85 / **37.77** | **70.16 / 44.63** (73.6 r/s) | 70.24 / 45.21 (105.7 r/s, 100%) | 31.2 r/s (555 W) |

**EN→VI** (`fleurs-en` dev 149 human Vietnamese refs; `en_speech` val 300 = 150 CV + 150 consecutive Libriheavy vs Sonnet 5.5):

| Model (NVFP4) | FLEURS-en all / 129 no-digit | Digits kept (/20) | `en_speech K=1` (CV / LH) | `en_speech W=6` (acc) | Speed (`K=1`) | CJK (att0/fin) |
|---|---:|---:|---:|---:|---:|---:|
| `Index-Translate-35B-A3B-preview-FP4` | **61.04**/40.15 · **60.96**/40.24 | 20/20 | **65.43**/44.39 (73.8 / 63.1) | **66.85/48.50** (100%) | 72.9 r/s | 0 / 0 |
| `nvidia/Qwen3.6-35B-A3B-NVFP4` | 59.85/39.28 · 59.89/39.65 | 18/20 | 63.51/44.12 (72.8 / 60.9) | 63.19/44.87 (94.7%) | **73.1 r/s** | 2 / 0 |
| **`nvidia/Qwen3.8-27B-NVFP4-QAD`** | 59.23/39.08 · 60.04/**40.77** | **3/20** | 64.90/**46.39** (72.3 / 62.8) | 65.21/47.78 (100%) | 41.8 r/s | **0 / 0** |

- **Takeaways (both directions unified on `Qwen3.8-27B`; `Qwen4-35B-A3B` replaced it 2026-12-05, not yet in this
  bake-off):**
  - **EN→VI:** `Index-Translate` ignored spoken-TTS digit expansion (`20/20` digits kept vs `3/20` on `Qwen3.8-27B`, explaining `Qwen3.8`'s lower raw-digit FLEURS chrF while leading no-digit BLEU `40.77`) and made English sense errors (*"impounding the Post property"* → *"tạm giữ thuộc tính Post"*, *"a gate that would stay shut"* → *"không chịu đóng lại"*, *"left the works"* → *"rời khỏi công việc"*). `Qwen3.8-27B-NVFP4-QAD` resolved all three with `0` CJK leaks.
  - **VI→EN:** At `K=1` (`seqs=256`) `Qwen3.8-27B` trailed `Index-Translate` in throughput (`31.2` vs `49.2 r/s`), but the `w8_terse` 5090 optimization (`seqs=384`, 13 coarse CGs, `batched=6144`, `W=8 ctx=0` terse, [Speed](#speed)) lifted `Qwen3.8-27B` to **`51.5 r/s` YODAS / `138.0 r/s` Arch 50 (`70.26 / 45.48`)** — surpassing single-row `Index-Translate` while simplifying the stack to one Apache-2.0 model for both directions.
