# Tranche translation (VI→EN)

Read when touching `training/tranche/translate.py` or the `mt` env of `training/tranche/box/envs.sh`,
or translating the tranche on the box.
Back to [CONTEXT.md](../../CONTEXT.md) · [real-vi-tranche](real-vi-tranche.md#pipeline) ·
[Running](#running) · [Speed](#speed) · [Replies](#replies) · [Bake-off](#bake-off)

## Running

`training/tranche/translate.py`, in the env `/workspace/envs/mt` that `box/envs.sh mt` builds (vLLM 0.34.0
and FlashInfer's prebuilt kernels, `flashinfer-jit-cache`: without them the first run compiles its own, an FP8
MoE in about an hour), translates in vLLM in its own process. It reads each segments shard's `id`, `doc` and
`text` from the Hub and translates each row as its own prompt, with up to two earlier rows of its doc as
context. The default `--direction vi-en` runs Index-Translate-35B-A3B and writes
`<root>/<source>/text_en/<shard>.parquet` (`id`, `text_en`); `ingest push <source> --part text_en` uploads it
beside the segments. `--direction en-vi` runs Qwen3.8-27B (`nvidia/Qwen3.8-27B-NVFP4-QAD` under 64 GiB at
`max_num_seqs` 256, `Qwen/Qwen3.8-27B` FP8 from 64 GiB) with a spoken-Vietnamese TTS prompt and the quality
gate flipped, writing `<root>/<source>/text_vi/<shard>.parquet` (`id`, `text_vi`); why: [Bake-off](#bake-off).

- It takes the GPU memory voice and the ASR server hold, so translation and voice take turns: stop voice and
  the ASR server, run `translate.py <source> --shards FIRST:` over the pushed shards, `ingest push <source>
  --part text_en`, then restart them. Eight shards (`GROUP = 8`, `--group`) go into each generate call, and the
  next group is read meanwhile.
- The model by card (`engine` reads the card's memory from NVML: torch's would start CUDA in the main
  process): from 64 GiB the FP8 35B (BF16 weights quantized as they load) at 0.9 of the GPU, `auto` KV and SSM
  cache; under it IndexTeam's own NVFP4 build, `Index-Translate-35B-A3B-preview-FP4`@`111ff5e` (21 GB,
  Blackwell only; the FP8 35B does not fit a 32 GB RTX 5090, and a 48 GB card would keep ~8 GB beside its
  weights), at 0.95 with `mamba_ssm_cache_dtype` bfloat16 and `kv_cache_dtype` fp8. Both run 512 sequences,
  `max_model_len` 2048, 16,384-token prefill steps, async scheduling and `language_model_only`. Prefix caching
  stays off: the ~73-token instruction prefix is shorter than one aligned hybrid block (1,088 tokens), so it
  never hits and cuts concurrency ~3×. Every knob has a flag (`--max-num-seqs`, `--max-model-len`,
  `--max-num-batched-tokens`, `--kv-cache-dtype`, `--mamba-ssm-cache-dtype`, `--moe-backend`, `--mtp-tokens`,
  `--model`, `--quantization`, `--no-async-scheduling`).
- Why bfloat16 SSM state on the 5090: vLLM honors the checkpoint's `mamba_ssm_dtype: "float32"` (61.4 MiB a
  sequence for the 30 linear-attention layers), which capped the Mamba cache blocks at 317–339 and refused 512
  sequences; bfloat16 (31.4 MiB) with fp8 KV halves both page sizes together, keeps the hybrid attention block at
  1,088 tokens (1.49% padding) and holds 117,145 KV tokens at 512 sequences. fp8 KV alone forced a 2,112-token
  block and slowed 256 sequences.
- Each try is one generate call, its prompts sorted longest first and pre-tokenized (the chat template, then
  the batch tokenizer, into `TokensPrompt`), the greedy try deduplicated over identical prompts. Each row's
  `max_tokens` follows `bad()`'s length gate (`row_max_tokens`: 2.2 characters a token plus 16, in steps of 32,
  at most 512), so a runaway reply stops 2–5× sooner without cutting one the gate would accept.
- Opt-in: `--context-rows 1 --max-context-chars 120` (one context row, its last 120 characters), and
  `--window K` (`--window-context-rows 1`), which packs up to K consecutive rows of a doc (at most 1,600
  Vietnamese characters) into one numbered `n|English` prompt, accepted only when every line parses and passes
  `bad()`, else its rows go to single-row translation. The default stays `--window 1` until a full-shard audit
  of YODAS rows finds no words moved between lines ([Speed](#speed) has what each gives).

## Speed

On the RTX 5090 (box 62513802, 2026-11-28; vLLM 0.34.0, torch 2.14.0+cu130, FlashInfer 0.7.3, the NVFP4 build),
alone on the GPU, on FLEURS dev (149 sentences), the first 4,000 rows of YODAS shard 0000 (212.7 Vietnamese
characters, 51.6 output tokens a row; chrF against the Hub's `text_en` of that shard) and the first 2,000
lowercased rows of GigaSpeech 2 archive 50 (80.1 characters, 16.9 tokens; lowercased against Muse's English).
Records in `/Volumes/data/hibiki-zero-evals/box-62513802/translate-5090opt-2026-11-28/`. The first three rows
build on each other; each row below them is the default plus that one setting:

| Setting | YODAS rows/s | Archive 50 rows/s | FLEURS chrF / BLEU | Archive 50 chrF / BLEU | YODAS chrF |
|---|---:|---:|---:|---:|---:|
| before: `max_model_len` 4096, 256 sequences, `auto` KV and SSM | 42.5 | 97.5 | 64.75 / 37.33 | 70.07 / 41.60 | 87.65 |
| `language_model_only`, 2048, async scheduling, per-row `max_tokens`, sorted, deduplicated, pre-tokenized | 43.3 | 102.0 | 64.67 / 37.09 | 70.09 / 41.94 | 87.68 |
| bfloat16 SSM, fp8 KV, 512 sequences (the default) | 50.5 | 110.0 | 64.47 / 36.74 | 70.44 / 42.20 | 87.58 |
| `--moe-backend flashinfer_cutlass` (what vLLM picks itself) | 51.8 | | 64.67 / 36.94 | | 87.52 |
| `--context-rows 1 --max-context-chars 120` | 59.6 | 121.9 | 64.80 / 36.91 | 69.96 / 41.53 | 82.57 |
| `--window 4` (99.7% / 99.8% of windows accepted) | 70.7 | 168.6 | 64.39 / 36.34 | 70.87 / 45.42 | 77.81 |
| `--window 6` (99.4% / 99.8%) | 70.3 | 179.1 | 64.62 / 36.51 | 70.76 / 45.22 | 76.41 |
| `--window 8` (98.9% / 100.0%) | 70.6 | 189.0 | 64.78 / 37.06 | 71.38 / 46.52 | 75.75 |

- Prompt tokens a YODAS row: 241.0 (at most 407) by default, 166.7 with the trimmed context, 99.2, 86.6 and
  82.7 (at most 644) at windows of 4, 6 and 8; Archive 50's 141.9, then 45.3 and 39.7 at 6 and 8. Windows lift
  Archive 50's scores but move YODAS's English furthest from the Hub's (75.75–77.81 chrF against 87.52–87.68
  for the single-row settings), which the audit is to judge. On the 4,000-row slice 633–1,020 windows drain
  partly at the tail; full shard groups should run faster.
- Rejected: fp8 KV with float32 SSM (512 and 384 sequences refused, 256 ran 39.7 rows/s); `--moe-backend`
  `marlin` 47.8 rows/s (492 W), `b12x` 40.0 (the GPU 66.7% busy), `flashinfer_b12x` out of memory by 38 MiB at
  512 sequences (384 untried), `flashinfer_cutedsl` unsupported on sm_120; `--max-num-batched-tokens 32768`
  (Mamba cache blocks 505, refused); `--mtp-tokens 1`, which fails at load: `model_mtp.safetensors` is BF16 and
  in neither the checkpoint's `quantization_config.ignore` nor its index, so vLLM looks for NVFP4 scales it
  lacks. `limit_mm_per_prompt` and `language_model_only` both load 20.95 GiB (the whole model 21.73).
- The NVFP4 build against the FP8 (2026-11-25, before these settings): FLEURS dev chrF 64.5, BLEU 36.4 (the
  FP8's 65.1 in the [bake-off](#bake-off)); GigaSpeech 2 archive 60, 21,810 rows in 225 s (97 rows/s, the GPU
  92% busy), none failed, chrF 90.3 against the FP8's English.
- The YODAS pilot (2026-11-25, 256 sequences, 23 shards, 264,665 rows of 213 Vietnamese characters on average,
  ~3× GigaSpeech 2's): 44 rows/s, 99.8 min, the GPU ~89% busy at ~460 W; 10 rows failed every try, reruns
  translated 9 and the last was blanked by hand ([tranche-yodas](tranche-yodas.md#voice)). At that speed
  YODAS's ~20k h (~5.2M rows) takes ~32.8 5090-hours.
- On the H100 (2026-11-07, the FP8 35B, GigaSpeech 2, ~21,700 rows an archive): 204 rows/s, an archive in
  ~1.8 min, at 0.9 of the GPU, 512 sequences and 16k-token prefill steps; 125 rows/s at 0.75 beside the ASR
  server with 256 (PyTorch's allocator hitting out-of-memory). The GPU sat near 58% and 430 W while vLLM's
  engine loop and the main process each held a core: the engine was CPU-bound (async scheduling and
  pre-tokenized prompts came after). py-spy cannot attach in this container (no ptrace).
- Open, from the plan of 491422c, with their gains (projected unless measured above):
  - windows of 4–8 by default once the audit passes: 70.3–70.7 YODAS rows/s against the default's 50.5–51.8;
  - the 30 linear-attention layers, BF16 in the NVFP4 checkpoint (1.88 GiB, 42% of prefill FLOPs), quantized
    to FP8 W8A8: ~1.15–1.25× and ~0.94 GiB freed (the FP8 build, which quantizes them, scored 65.1 / 37.7 on
    FLEURS dev);
  - multi-token prediction from the shipped MTP head, once it is added to `ignore` or quantized to NVFP4 (1.69
    GB BF16 → ~0.46 GB): 1.3–1.6×, greedy output unchanged;
  - SGLang or TensorRT-LLM on the same checkpoint: 10–30% over vLLM on such batches, by the plan;
  - Index-Translate-9B quantized to NVFP4 with windows of 6: ~180–260 YODAS rows/s, its quality under NVFP4
    unmeasured (the 9B in BF16 64.8 FLEURS dev and 68.7 archive 50, the 35B FP8 65.1 and 70.5);
  - retries deferred to one pass and a streaming engine across groups (the plan put tail drains, runaway rows
    and CPU gaps at 10–20% of the time, before the per-row caps and sorting), and rows that fail `vi_gate`
    skipped where a source is not gated at ingest (GigaSpeech 2's 5.5%).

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
- A row failing every try keeps `text_en` null, is logged with its last reply, and holds its shard back from
  voice (so GigaSpeech 2 archive 185, whose giga/185-325-10 came back "[crowned]" in brackets every try). A
  rerun tries only the null rows, sampled from the first try; a row already written is never translated again,
  as it may be voiced.
- A run stops when more than half the rows of a try over more than 5,000 fail it, or once more than 1% of the
  rows it has tried fail every try (checked after each group, past 5,000); a lock keeps a second run off the
  same folder. Shards are written `GROUP` at a time, once all their rows are done, so a crash loses the group in
  flight.
- Who translated what: Muse Spark 1.3 Contributor through OpenRouter the first tranche and GigaSpeech 2
  archives 13–50, in batches of up to 40 consecutive rows (all 840,520 rows of the first tranche in ~55 min for
  $9.75; it wrote Chinese mid-sentence in 22 of the first 24,681 rows: "the keeper of the江湖 ledger"); the 35B
  everything after ([real-vi-tranche](real-vi-tranche.md#pipeline)).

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

- **Takeaways:**
  - **VI→EN stays on `Index-Translate-35B-A3B-preview-FP4`:** `Qwen3.6-35B-A3B` is +6% faster on YODAS but loses −0.7 to −2.0 chrF across every VI→EN eval; `Qwen3.8-27B` matches quality at −37% speed (dense 27B, 64 layers caps at `seqs=256`).
  - **Local EN→VI defaults to `nvidia/Qwen3.8-27B-NVFP4-QAD`:** `Index-Translate` ignored spoken-TTS digit expansion (`20/20` digits kept vs `3/20` on `Qwen3.8-27B`, which explains `Qwen3.8`'s lower raw-digit FLEURS chrF while leading no-digit BLEU `40.77`) and made English sense errors on side-by-side inspection (*"impounding the Post property"* → *"tạm giữ thuộc tính Post"*, *"a gate that would stay shut"* → *"không chịu đóng lại"*, *"left the works"* → *"rời khỏi công việc"*). `Qwen3.8-27B-NVFP4-QAD` resolved all three accurately from context with `0` CJK leaks at ~42–49 rows/s (~150k rows/hr on a single 5090).
