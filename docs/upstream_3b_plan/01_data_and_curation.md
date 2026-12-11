# Part 1: Unified Data Plan, Curation, and 40k-Hour Pipeline

Date: 2026-12-11 (updated from 2026-12-05) · Back to [README.md](README.md) · Next: [02_sft_recipe.md](02_sft_recipe.md)

This document records the complete data architecture, finished 40k-hour caches, curation tiers
(`curation-40k.parquet`, `curation_anneal.parquet`, and `curation_decay.parquet`), short-turn
additions, and remaining data levers for future iterations. For exact scripts, logs, and SHAs see
[data-40k](../agent-memory/data-40k.md), [curation](../agent-memory/curation.md),
[short-turns](../agent-memory/short-turns.md), and [decay-data](../agent-memory/decay-data.md).

---

## 1. Core routing rules (real speech in → voiced speech out + ~5% repeats)

Symmetric flipping failed in the legacy chain (~80% of EN→VI heard voice-cloned English, driving
18–22/100 OneVoice wrong-language outputs; TTS Vietnamese sources regressed real VI in round 4e).
Every training stage now obeys three invariants:

```text
Direction    Trained translation rows          --pair-cache-dir          --repeat-cache-dir (~5%)
─────────    ────────────────────────          ────────────────          ────────────────────────
VI → EN      Real VI  ──►  TTS EN              TTS VI ──► Real EN        Clean Real EN ──► Real EN
             (giga, pho, vivoice,              (manifest text only:      (en_speech; says EN back
              yodas*, vietspeech)               supplies start_floor)     under VI→EN toggle)

EN → VI      Real EN  ──►  TTS VI              TTS EN ──► Real VI        Clean Real VI ──► Real VI
             (en_speech, yodas_en)             (manifest text only:      (vivoice + yodas, yodas_more,
                                                supplies start_floor)     yodas2; says VI back)
```

1. **Zero TTS sources in translation rows:** Real human speech in matches live microphones; voiced
   speech out keeps targets clean and full-band.
2. **Opposite-direction caches (`--direction both`) serve two roles:**
   - **`--pair-cache-dir`:** supplies aligned source word timestamps for causal `start_floor` from
     update 0. Pair-only folders are read from their manifests alone; their codes are never fetched
     ([cache-streaming](../agent-memory/cache-streaming.md)).
   - **`--repeat-cache-dir` (~5% of each direction's trained source hours):** supplies clean
     **real-recording targets** that say speech in the toggled target language back after the
     shortest `start_floor` lag, teaching the explicit `direction` toggle
     ([upstream-sft](../agent-memory/upstream-sft.md#direction)).
   - **Verified scaling lesson (`upstream_40k` → `upstream_40k_rep`):** when 40k EN→VI hours grew to
     21.7k h while VI repeats stayed on `vivoice` alone (333 h = 1.5%), `fleurs-vi/dev/repeat` fell
     from `51.25 → 34–43`. Adding `yodas`, `yodas_more`, and `yodas2` real Vietnamese targets
     (`REPEAT_40K`, restoring 5.0% VI repeats) recovered `fleurs-vi/dev/repeat` to `59.8` within
     9,000 steps and `67–70` by 81k–171k steps. Always keep both repeat shares near **5%**.
3. **Asymmetric source vs. target quality gates:**
   - **Sources:** allow noisy, reverberant, 16 kHz (`pho`, `vietspeech`), and short 2–5 s real clips.
   - **Targets (TTS targets and real repeat targets):** require clean, full-band speech
     (`HNR ≥ 2.0 dB` Tier 1 / `≥ 4.0 dB` Tier 2, `≥ 1 s` speech, `speaker_sim ≥ 0.25` Tier 1 /
     length-aware bar Tier 2). Apply the **`10.5 kHz` bandwidth cutoff only to real recordings**,
     never to 48 kHz VieNeu/VoxCPM2 TTS outputs (turning it on purged deep/male voices).

---

## 2. Corpus inventory & completed pipeline status (2026-12-11)

All Phase 1 and Phase 2 caches are **built, verified, and manifest-pushed on Hugging Face Hub**
(40k build completed 2026-12-09: **1,936 shards both ways**, 9.76M rows `vi-en`, 9.78M rows `en-vi`;
fresh-state Mimi encoding matching Phase 1).

| Phase & pool | Raw real | Post-clean / Tier 1 kept | Status (2026-12-11) | Role in SFT / GRPO |
|---|---:|---:|---|---|
| **Phase 1 — Existing curated caches (`curation.parquet`)** | | | **Done & on Hub** | |
| Real VI (`giga` 3,863 + `pho` 912 + `vivoice` 459) | 7,248 h | **5,234 h** | Audio-measured (7.23M rows), manifest pushed | `vi-en` trained; `vivoice` → VI repeat (filtered in Tier 2) |
| Real EN (`Libriheavy` 6,597 + `Common Voice` 906) | 10,485 h | **7,503 h** | Audio-measured, manifest pushed | `en-vi` trained; `en_speech` → EN repeat |
| **Phase 2 — New 40k-hour caches (`curation-40k.parquet`)** | | | **Done & on Hub (2026-12-09)** | |
| `yodas` (0000–0079, VI) | ~4,580 h | **~2,919 h** pre-voice | Voiced, cached both ways, manifest pushed | `vi-en` trained; clean real → VI repeat |
| `yodas_more` (VI, past cap → 2 h cap) | 3,197 h | **932 h** pre-voice | Voiced, cached both ways, manifest pushed | `vi-en` trained; clean real → VI repeat |
| `yodas2` (VI: vi100 / vi101 / vi000, pause-cut) | 4,689 h | **4,132 h** pre-voice | Voiced, cached both ways, manifest pushed | `vi-en` trained; clean real → VI repeat |
| `vietspeech` (VI, 16 kHz, 2–8 s single sentences) | 1,121 h | **915 h** pre-voice | Voiced, cached both ways, manifest pushed | `vi-en` trained only (16 kHz, no repeat) |
| `yodas_en` (0000–0334, EN, 20 min cap) | 15,713 h | **15,118 h** pre-voice | Voiced, cached both ways, manifest pushed | `en-vi` trained (primary spontaneous & short EN) |
| **Combined Tier 1 (`curation-40k.parquet`)** | **~47k h** | **34,965 h real-in** | **12,861 h VI→EN + 22,104 h EN→VI** (+5% repeats) | WSD stable (`upstream_40k_rep`) & GRPO (`GRPO_DATA`) |

*Key voicing & cleanup details baked into Phase 2:*
- **Pre-translation cleanup (`clean.py` + `synth.py`):** Spectra-AASIST3 synthetic-voice filter
  (`VI < 3.0`, `EN < −0.53`), eval-overlap check (0 found), zlib loop filter (`> 2.4`), cross-corpus
  duplicate removal, and 2 h/video cap.
- **Translation (`translate.py`):** 10,067,805 rows translated with `Qwen3.8-27B-NVFP4` (echo-free
  numbered prompts); future runs default to `Qwen4-35B-A3B-NVFP4` (PR #262/#265).
- **Voicing (`voice.py`):** Clearest-8 s HNR reference (clearest-6 s from `yodas_en` 0078 on:
  +17.8% faster, −0.009 sim), Qwen3-ASR verification, proper-noun fallback (`CER ≤ 0.10` at normal
  pace recovered **74,372 rows / 143.3 h** of 1,519 h English `en_broken`; Vietnamese uses CER ≤ 0.15
  directly).
- **Streaming manifests:** Every folder has a Hub manifest (`manifest.py build --push`); training
  containers stream shard blocks on demand via `fetch.py` without downloading the whole dataset up
  front.

---

## 3. Three curation tables on the Hub (`curation/*.parquet`)

All row selection happens at training time via `--curation` (`rows.curated_out`); caches are never
rewritten, noisy copies inherit clean row IDs, and validation sets are never curated.

| Table (on `huybik/hibiki-zero-vi-full-sft`) | Used in | Size (real-in / source h) | Gate profile |
|---|---|---:|---|
| **Tier 1 (`curation-40k.parquet`)** | WSD stable (`upstream_40k_rep`) & Anchored GRPO (`GRPO_DATA`) | **34,965 h** (12,861 VI→EN, 22,104 EN→VI; 19.11M rows) | Phase 1: full pre-audio + audio stack (`HNR ≥ 2.0 dB`, `sim ≥ 0.25`, `halves ≥ 0.40`, `real_target bw ≥ 10.5 kHz`, 15 h speaker cap, `target_s ≤ 19.5 s`). Phase 2: `clean`, `broken` (with `CER ≤ 0.10` EN proper-noun fallback), `Vietnamese letters` in `vi-en`. |
| **Tier 2 (`curation_anneal.parquet`)** | Standard WSD decay & **student Stage 1 decay / Stage 3 refit / Stage 4 QAT** | **~5,000 h** (2,500 VI→EN, 2,500 EN→VI) + clean repeats | Adds on top of Tier 1: `synthetic` (drops 56,277 flagged `viVoice` rows — zero synthetic anywhere), `unmeasured`, `anneal transcript` (`CER ≤ 0.10` EN / `≤ 0.15` VI), `anneal two speakers` (`halves ≥ 0.40` on `≥ 6 s` only), **length-aware `anneal voice`** (`sim ≥ 0.45 − 0.02/s` below 8 s), `anneal band` (`10.5 kHz` real targets), `anneal clarity` (`HNR ≥ 4.0 dB`), balanced domain `quota` (`QUOTA_H` + `yodas_en < 5 s` cap `SHORT_QUOTA_H = 250 h`). |
| **Early-Decay (`curation_decay.parquet`)** | `upstream_40k_decay` (starts from step 171,000 plateau) | **12,534 rec h** / **13,057 source h** with repeats (6.68M rows; 5,691 VI→EN + 6,843 EN→VI) | Union of: (1) Tier 2, (2) all rows unseen after batch 171,000 of `upstream_40k_rep` (verified against `plan_digest = 5c25b14d`), and (3) every `< 5 s` recording — **all filtered through Tier 2's quality gates** after the Modal 4×L40S audio scan measured 1,980,217 previously unmeasured rows (`decay-data.md`). |

### Tier 2 domain quotas (`curate.QUOTA_H`)
- **VI→EN (2,500 h):** 1,100 h YODAS (`yodas` + `yodas_more` + `yodas2`) + 525 h GigaSpeech 2
  (65% spontaneous), 300 h PhoAudiobook + 200 h non-synthetic viVoice (20% read/narrated), 375 h
  VietSpeech (15% short single sentences).
- **EN→VI (2,500 h):** 1,250 h `yodas_en` (50% spontaneous, with `< 5 s` capped at 250 h = 10% of
  `en-vi`), 950 h Libriheavy + 300 h Common Voice (50% read/accent-diverse).
- **Important for student QAT & refit:** `curation_anneal.parquet` (5,000 h, balanced 50/50) is the
  default high-precision set for short student decays, frozen-trunk slice refits, and 4-bit QAT
  finishes, while `curation_decay.parquet` (13,057 h) is purpose-built for `upstream_40k_decay` to
  consume the epoch's unseen clean rows during LR decay.

---

## 4. Short-turn (1–5 s) coverage & evaluation ([short-turns](../agent-memory/short-turns.md))

App usage consists largely of 1–5 s single turns followed by silence, whereas default training packs
90% of streams to 30–120 s. Three changes landed in PRs #291–#292:

1. **Length-aware Tier 2 voice bar (`curate.anneal_voice_bar`):** WeSpeaker scores short clips lower
   (`yodas_en` p50 `0.39` at 2–3 s vs. `0.53` over 12 s), so a flat `0.45` dropped 69% of 2–3 s
   English turns. Lowering the bar by `0.02/s` below `8 s` equalizes the keep rate across lengths
   (lifting `< 5 s` share of Tier 2 EN→VI from `3% → 10%`; VI→EN holds `21%`; `curation_decay` holds
   783 h of `< 5 s` `yodas_en`).
2. **`--single-row-share 0.3` (`box.SHORT_TURNS`):** Active in `upstream_40k_decay`, 40k GRPO
   (`GRPO_DATA`), and recommended for student decay / on-policy / QAT stages. Raises single-sentence
   streams (ending in both source and target EOS) from 10% → 30% of streams (~4.9% of rows).
   Validation streams stay at `0.1` so teacher-forced losses remain comparable across runs.
3. **Two dedicated 400-row 1–5 s evaluation sets (`box.EVALS`):**
   - `giga-heldout/short.jsonl` (VI→EN, restricted repo, 400 turns, median 3.8 s, zero text overlap
     with training).
   - `yodas-en/short.jsonl` (EN→VI, public repo, 400 turns from held-out tars `1000–1001`, Qwen3-ASR
     verified, Opus 5.5 references, median 3.1 s).
   - Both run in every validation with standard health gates (max 10% empty, max 2× length ratio).

---

## 5. Deferred data upgrades (for the next teacher generation, not blocking current runs)

| Item | Current state | Recommendation for next generation |
|---|---|---|
| **Noise bank diversity** | OpenSLR 28 (6.7 h, 129 files) for `--room-share 0.5` & noisy encodes | Expand with DNS Challenge / WHAM! / DEMAND + strict held-out split before any future noisy re-encode |
| **English `< 2 s` turns** | YODAS ingest floor `SHORT_S = 2 s` (0% EN under 2 s vs. 4% VI) | Lower `SHORT_S` to `1.0 s` on a small YODAS3 EN slice if short 1–2 s English turns need improvement |
| **`mt_qe` filtering** | Not scored on 40k rows | Run batched COMETKiwi / MetricX-QE before rebuilding Tier 2 if translation precision bottlenecks chrF |
| **`en_speech` broken VI re-voicing** | Mac-voiced `en_speech` kept as-is | Run `voice.py run en_speech` to cut broken VI rate (`7.05% → 2.74%` CV, `2.06% → 0.69%` Libriheavy) |
| **Mimi silence pre-roll** | Fresh-state Mimi across all Phase 1 + Phase 2 caches | Only change if re-encoding all caches together (never mix pre-rolled and fresh-state) |
| **Multi-TTS diversity** | Phase 1 VI→EN uses VoxCPM2; Phase 2 uses VieNeu-TTS v3 Turbo | Monitor `speaker_sim` & cadence on non-VieNeu evals; add a second Apache TTS on a Tier 2 slice if needed |
