# Part 1: Unified Data Plan, Curation, and 40k-Hour Pipeline

Date: 2026-12-05 · Back to [README.md](README.md) · Next: [02_sft_recipe.md](02_sft_recipe.md)

This is the single data plan for training the two-way Vietnamese ↔ English 3B teacher cleanly from
upstream `kyutai/hibiki-zero-3b-pytorch-bf16`. It unifies the 40k-hour quality rules, the finished
curation cut of the existing caches ([curation](../agent-memory/curation.md)), the 40k-hour
generation pipeline ([data-40k](../agent-memory/data-40k.md)), and the 2026-12-05 real-speech-in
and explicit direction-toggle decisions.

---

## 1. Motivation and core routing rules

### Why scaling the legacy recipe failed
Empirical results on the first ~17.5k unique hours (~10.5k real EN in `en_speech`, ~6k real VI in
PhoAudiobook + viVoice + GigaSpeech 2, ~1k real VI in the YODAS3 pilot) showed that blindly adding
hours hits diminishing returns or regresses:

- Adding more GigaSpeech 2 did not move FLEURS in round 4
  ([tranche-yodas](../agent-memory/tranche-yodas.md)).
- The 1k-hour YODAS3 pilot added **+0.05 chrF** (`[-0.30, +0.41]`) on real Vietnamese while
  **hurting EN→VI** (`−1.48` FLEURS-en test, `−1.78` dev).
- In the shipped two-way model, **~80% of EN→VI heard voice-cloned English** and **91% of real EN
  was Libriheavy audiobooks** with no noisy English in training—driving 18/100 OneVoice EN→VI clips
  and the user's own Vietnamese mic clips into the wrong language
  ([two-way](../agent-memory/two-way.md#wrong-language)).

### Core rule: real human speech in → voiced speech out (plus ~5% repeat rows)
Stop symmetric flipping. Every SFT translation row hears **real human speech** and predicts
**clean, voice-matched TTS speech**:

```text
Direction    Trained translation rows          --pair-cache-dir          --repeat-cache-dir (~5%)
─────────    ────────────────────────          ────────────────          ────────────────────────
VI → EN      Real VI  ──►  TTS EN              TTS VI ──► Real EN        Clean Real EN ──► Real EN
             (giga, pho, vivoice,              (text only: supplies      (en_speech, later clean
              yodas*, vietspeech)               source start_floor)       yodas_en; says EN back)

EN → VI      Real EN  ──►  TTS VI              TTS EN ──► Real VI        Clean Real VI ──► Real VI
             (en_speech, yodas_en)             (text only: supplies      (vivoice, later clean
                                                source start_floor)       yodas/yodas2; says VI back)
```

1. **Zero TTS sources in translation rows:** Real speech in matches live microphones; voiced speech
   out keeps targets clean and full-band. (Round 4e regressed real Vietnamese once TTS Vietnamese
   sources grew.)
2. **Opposite-direction caches still get built (`--direction both`)**, for two jobs:
   - **`--pair-cache-dir`:** supplies aligned source word timestamps for causal `start_floor` (a row
     without its pair is dropped). A run reads a pair-only folder (never trained, no repeat rows)
     from its manifest alone and never fetches its codes (`cache-streaming.md`).
   - **`--repeat-cache-dir`:** supplies clean **real-recording targets** for the explicit direction
     toggle's **~5% repeat rows** (speech already in the toggled target language said back after the
     shortest `start_floor` lag), so the toggle—not the input voice alone—decides the output
     language ([03_grpo_and_eval.md](03_grpo_and_eval.md), §4).
3. **Asymmetric source vs. target quality gates:**
   - **Source side (what the model hears):** allow noisy, reverberant, 16 kHz, phone-band, and
     short 2–5 s real recordings (GigaSpeech 2, PhoAudiobook, VietSpeech, YouTube EN/VI).
   - **Target side (what the model generates — TTS targets or real targets for repeat rows):**
     require clean, full-band speech (`HNR ≥ 2.0 dB`, `≥ 1 s` speech, `speaker_sim ≥ 0.25`, no
     buzz/clipping). Apply the **`10.5 kHz` bandwidth cutoff only to real recordings**, never to
     48 kHz VieNeu/VoxCPM2 TTS outputs (where natural roll-off above 10 kHz purged clean deep/male
     voices; see §3).

---

## 2. Corpus inventory, pipeline status, and two-phase rollout

Target budget: **~35–40k total real-speech hours**, balanced as closely as clean open corpora allow
(~22–23k h real EN + ~14k h real VI; do not pad Vietnamese to 20k with synthetic channels,
high-CER livestreams, or mid-phrase fragments like Bud500).

Training rolls out in **two WSD phases** so the 3B starts immediately on the finished Phase 1
curation while Phase 2 finishes voicing and caching:

| Phase & pool | Raw real | Kept real | Status (2026-12-05) | Role in SFT |
|---|---:|---:|---|---|
| **Phase 1 — Existing curated caches (`curation.parquet`)** | | | | **Training now (`upstream-stable`)** |
| Real VI (`giga` 3,863 + `pho` 912 + `vivoice` 459) | 7,248 h | **5,234 h** | Done (`curation.parquet` on Hub) | `vi-en` trained |
| Real EN (`Libriheavy` 6,597 + `Common Voice` 906) | 10,485 h | **7,503 h** | Done (`curation.parquet` on Hub) | `en-vi` trained |
| Repeat rows (`en_speech` 256 h for `vi-en`; `vivoice` 333 h for `en-vi`) | — | **589 h** | Active (~5.0% VI→EN / ~4.5% EN→VI) | Explicit direction toggle |
| **Phase 1 subtotal** | **17,734 h** | **12,737 h real-in** | **13,134 h** (6.26M rows) after pair/repeat | 41% VI→EN / 59% EN→VI |
| **Phase 2 — New 40k-hour pool (spontaneous EN + diverse VI)** | | | | **Extends WSD stable once cached** |
| `yodas` (0023–0079, VI, 60 min cap) | 3,568 h | **2,296 h** | Ingest + cleanup + MT done (955,668 rows) | `vi-en` trained; clean subset → VI repeat |
| `yodas` pilot (0000–0022, VI) | ~1,012 h | **623 h** | Already voiced/cached; re-cleaned by `clean.py` | `vi-en` trained; clean subset → VI repeat |
| `yodas_more` (VI, past cap → 2 h cap in cleanup) | 3,197 h | **932 h** | Ingest + cleanup + MT done (395,704 rows) | `vi-en` trained |
| `yodas2` (VI: vi100 / vi101 / vi000, pause-cut) | 4,689 h | **4,132 h** | Ingest + cleanup + MT done (1,692,851 rows) | `vi-en` trained; clean subset → VI repeat |
| `vietspeech` (VI, 16 kHz, 2–8 s single sentences) | 1,121 h | **915 h** | Ingest + cleanup + MT done (808,457 rows) | `vi-en` trained only (16 kHz) |
| `yodas_en` (0000–0334, EN, 20 min cap) | 15,713 h | **15,118 h** | Ingest + cleanup + MT done (6,215,125 rows) | `en-vi` trained; clean subset → EN repeat |
| **Phase 2 subtotal (pre-voicing / audio curation)** | **~29.3k h** | **24,016 h** | **10,067,805 rows translated; awaits voicing** | 8,898 h VI + 15,118 h EN |
| **Combined Phase 1 + Phase 2 (est. before post-voicing cut)** | **~47k h** | **~36.7k h real-in** | **~14.1k h real VI + ~22.6k h real EN** | **~38.5k h** with ~5% repeat rows |

*Notes on Phase 2 balance & repeat rows:*
- Emilia-YODAS EN is gated (no Hub access); Bud500 is rejected (1.6–3.7 s fragments cut mid-phrase).
- Combined real-in hours sit at ~38% VI→EN / ~62% EN→VI; keep directional exposure near **45–55%**
  during Phase 2 stable and Tier 2 decay via VI upsampling or stream weighting.
- Phase 2's clean human `yodas`/`yodas2` real targets (`bw ≥ 10.5 kHz`, `HNR ≥ 2.0 dB`,
  `halves_sim ≥ 0.40`, non-synthetic, punctuated) also lift the EN→VI repeat-row ceiling past
  Phase 1's 333 h `vivoice` limit.

---

## 3. Existing-data curation (`curation.parquet` — done)

`training/finetune/curate.py` writes per-row, per-direction keep/drop decisions read by `train.py`
and `grpo.py` via `--curation`. No cache is rewritten, noisy copies inherit clean cache ids,
validation rows are never curated, and any threshold changes in ~1–2 minutes via `curate.py gate`.

### Ordered gate stack and audio thresholds
Gates run in this order, each on the rows earlier gates kept:

| Gate | Leaves out | Why |
|---|---|---|
| `no clip` | Tranche rows whose English was never voiced (256 h) | Not in any cache |
| `broken` | Tranche rows failing English TTS ASR check (`en_broken`, 830 h: 816 h GigaSpeech 2) | Not in any cache; must leave before duplicate/speaker |
| `ocr` | Libriheavy rows matching `manifest.OCR_MARK` (172 h) | Dropped by loader; must leave before overlap/speaker |
| `markup` | Libriheavy `[193]` page numbers & OCR `*` glitches (both ways, 105 h) + `_italic_` marks (`vi-en` only, +219 h) | Reader speaks `_italic_` words cleanly into `text_vi`; raw `_` only pollutes `vi-en` target text |
| `transcript` | GigaSpeech 2 rows with ASR CER `> 0.10` (208 h) | `0.10–0.15` band held wrong numbers in 5/20 sampled |
| `long (both)` | Rows where *both* clips exceed `19.5 s` (before overlap) | Leaves both ways without blocking shorter overlapping rows |
| `overlap` | Libriheavy rows sharing a 6-word run with an earlier kept row of the same recording (1,081 h) | Adjacent segments overlap (~24.5% of raw Libriheavy) |
| `noisy target` | `en-vi` only: GigaSpeech 2 (4,456 h) | Noisy YouTube/podcast audio + unpunctuated ALL-CAPS text |
| `narrow band` | `en-vi` only: PhoAudiobook (933 h) | 16 kHz native (~7.7 kHz cutoff) |
| `long` | Per direction: `target_s > 19.5 s` | Keeps ≥2.82 s delay room under `max_frames = 280` (22.32 s) |
| `two speakers` | `vivoice` / `giga` rows whose recording halves score `< 0.40` (WeSpeaker ResNet34-LM) | TTS clones only one speaker for a two-speaker clip |
| `voice` | Clone vs. source recording WeSpeaker cosine `< 0.25` | Catastrophic cloning collapse (strangers p95 0.17) |
| `target band` | Real-recording targets (`real_target`) `< 10.5 kHz` (`bandwidth.py`, Welch −50 dB at 24 kHz) | Catches 8/16 kHz narrow-band real recordings; **never** applied to 48 kHz TTS |
| `target clarity` | Target `HNR < 2.0 dB` (`audio/hnr.py`) or `< 1.0 s` of speech | Noise, roughness, buzz, or clicks over silence |
| `duplicate` | Transcript already spoken by same speaker (GigaSpeech 2: any recording) in an earlier kept row | Repeats and TV boilerplate re-uploads (392 h in GigaSpeech 2) |
| `speaker` | A reader's or channel's rows past its first `15 h` | Prevents single-voice dominance |

### Audit fixes baked into `curation.parquet` (2026-11-29)
1. **Removed `10.5 kHz` cutoff on 48 kHz TTS outputs (+~2,300 h `en-vi`, +~290 h Pho `vi-en`):** on
   1.54M measured `en_speech` rows, VieNeu clips `< 10.5 kHz` actually had *higher* HNR (`6.30` vs.
   `5.89 dB`), 3× fewer `< 2 dB` clips (`0.40%` vs. `1.23%`), and identical `speaker_sim` (`0.551`
   vs. `0.549`), while purging up to >70% of 103 deep/male Libriheavy speakers.
2. **Directional `target_s ≤ 19.5 s` on existing caches** (instead of symmetric `max(en_s, vi_s) > 17 s`),
   recovering >1,000 h of already-voiced rows with ample delay room.
3. **Excluded `en_broken` and `OCR_MARK` before `overlap`/`duplicate`/`speaker`** so dead rows
   never steal duplicate ties or burn audio-pass compute.
4. **Split Libriheavy `markup`** so `_italic_` drops only from `vi-en`, keeping ~219 h in `en-vi`.

### Final measured hours (2026-11-30, all 7.23M audio-eligible rows measured)
Published at `huybik/hibiki-zero-vi-full-sft`, `curation/curation.parquet` (8,778,364 rows; full
gate-by-gate drop counts in [curation](../agent-memory/curation.md#results)):

| Corpus | Raw | Kept `vi-en` | Kept `en-vi` | Major drops (`vi-en` / `en-vi`) | Phase 1 role |
|---|---:|---:|---:|---|---|
| Common Voice | 943 h | 836 h | **906 h** | clarity 75 / speaker 13, clarity 16 | `en-vi` trained; `vi-en` pair & repeat |
| Libriheavy | 9,542 h | 6,026 h | **6,597 h** | overlap 1,081, speaker 795, long 491, band 346, markup 324 / speaker 1,190, overlap 1,081, long 344 | `en-vi` trained; `vi-en` pair & repeat |
| GigaSpeech 2 | 5,738 h | **3,863 h** | 0 h | broken 816, dup 392, no clip 256, transcript 208, 2-spk 104 / noisy target 4,456 | `vi-en` trained; `en-vi` pair (manifest only) |
| PhoAudiobook | 939 h | **912 h** | 0 h | long 15, broken 6 / narrow band 933 | `vi-en` trained; `en-vi` pair |
| viVoice | 571 h | **459 h** | 341 h | speaker 97 / band 140, speaker 78 | `vi-en` trained; `en-vi` pair & repeat (333 h) |
| **Total** | **17,734 h** | **12,096 h** | **7,843 h** | | **12,737 h real-in + 589 h repeat** |

---

## 4. New 40k-hour pipeline: design and completed stages

### 4.1 Ingest and segmentation (done — 2026-11-30)
All new real-speech shards (`yodas`, `yodas_more`, `yodas2`, `vietspeech`, `yodas_en`) are on the
Hub (`anquachdev/en-vi-speech-20k`). Pipeline rules implemented in `training/tranche/{yodas,yodas2,vietspeech}.py`:

- **Shorter source rows (`5–16 s`, `ROW_S`):** lowered from `22.4 s` because English runs ~1.2×
  longer than Vietnamese and VieNeu speaks ~12% slower, which cost 18.8% of the YODAS pilot to the
  `280`-frame (`22.32 s`) cap.
- **Short conversational turns (`2–5 s`, `SHORT_S`):** whole 2–5 s caption runs are kept and 35% of
  cuts in longer runs end a 2–5 s turn → **~11% of new hours are under 5 s** (vs. ~1% before), plus
  669 h under 5 s from `vietspeech`.
- **Two-ASR agreement:** every clip is transcribed by Qwen3-ASR (punctuated transcript kept as row
  text) and gated against YouTube captions at `CER ≤ 0.15` (EN) / `≤ 0.25` (VI), plus FLEURS test
  overlap rejection (`filters.overlaps`).
- **YODAS2 acoustic pause cutter (`yodas2.py`):** because YODAS2 cue edges rarely land on pauses
  (22%), clips are cut on real audio pauses and matched against the interior caption span
  (`asr.cer_within`), with row-level `bandwidth_hz` measured via `training/audio/bandwidth.py`.
- **Per-video caps & quality metadata:** `yodas_en` 20 min/video, `yodas` 60 min/video (`yodas_more`
  capped to 2 h in cleanup); each shard stores `bandwidth_hz`, `spread_db`, and `asr_cer`.

### 4.2 Synthetic-voice and pre-translation cleanup (done — 2026-12-01)
Calibrated synthetic-speech detection (`lab260/Spectra-AASIST3`, Apache-2.0, cross-checked against
`Speech-Arena-2025/DF_Arena_1B_V_1`; AUC 1.000 VI / 0.974 EN) revealed heavy YouTube TTS channel
contamination—especially in long videos (`yodas_more` 55%, `yodas` 31%, `vivoice` 18–34%,
`yodas2` 11%, `vietspeech` 7%, `yodas_en` 3.5%, `giga` 0.5%).

`training/tranche/synth.py` + `clean.py` scored and tagged every row of the new pools before
translation (`<source>/clean/<shard>.parquet` with first drop reason; raw rows stay on the Hub so
thresholds remain reversible):
1. **Synthetic (`Spectra-AASIST3`, first 4.04 s):** VI `< 3.0`, EN `< −0.53` (5/3 probe rows per
   video, all rows on disagreement; row-by-row on VietSpeech and viVoice).
2. **Eval overlap:** none found.
3. **Loops:** zlib compression ratio `> 2.4` on spoken words (chants, choruses).
4. **Cross-corpus duplicates:** `≥ 8` spoken words already seen in existing corpora or an earlier
   new shard.
5. **Video cap:** `> 2 h` per video across `yodas` + `yodas_more` (kept in 8-row context blocks).

| Source | Kept | Synthetic | Duplicate | Loop | Video cap |
|---|---:|---:|---:|---:|---:|
| `yodas` (0023–0079) | **2,296 h** | 1,218 h | 46 h | 8 h | — |
| `yodas` pilot (0000–0022) | **623 h** | 382 h | 6 h | 1 h | — |
| `yodas_more` | **932 h** | 1,801 h | 237 h | 8 h | 220 h |
| `yodas2` | **4,132 h** | 340 h | 221 h | 1 h | — |
| `vietspeech` | **915 h** | 113 h | 93 h | — | — |
| `yodas_en` | **15,118 h** | 537 h | 54 h | 5 h | — |

`vivoice` was also scored (`vivoice/synth/`, **20.9%** flagged); gating it out of real targets /
EN→VI repeat rows is tracked in §7.

### 4.3 Translation (done for 40k; upgraded to `Qwen4-35B-A3B` for future runs)
- **Completed (2026-12-01 to 12-02):** **10,067,805 rows** translated with `Qwen3.8-27B-NVFP4`
  using packed document-order context (`w8_terse`) and spoken TTS normalization in both directions
  (543 failed-every-try name lists skipped). A mid-run `n|` prompt-echo leak (1.84% of `yodas_en`,
  5,101 VI rows) was fixed and all 70,597 affected rows were re-translated; the numbered prompt
  (`1|...`, `2|...`, PR #254) eliminated echoes completely (0 in 27k test rows). Length ratios read
  clean (`en/vi` p1 `0.65–0.71`, `vi/en` p1 `0.75`).
- **Upgraded model for any future / re-translated rows (PR #262/#265):** `translate.py` now runs
  **`Qwen4-35B-A3B-NVFP4`** (`RadixArk/Qwen4-35B-A3B-NVFP4`) both ways in 30.9 GiB (fits a 5090
  solo or shares a larger GPU under MPS; [tranche-translate](../agent-memory/tranche-translate.md)).
- **Remaining MT quality work:**
  - Add a **minimum length-ratio check** in `translate.py:bad()` for future runs to catch silent
    clause drops automatically.
  - Optionally run batched reference-free **MT-QE** (COMETKiwi / MetricX-QE) over translated rows
    and persist `mt_qe` so Tier 2 curation (§6) can drop the bottom 5–10%.

---

## 5. Remaining data work before Phase 2 training

### 5.1 Voicing (`voice.py` — next, awaiting GPU box)
Run `voice.py run` on `yodas`, `yodas_more`, `yodas2`, `vietspeech`, `yodas_en`, plus
`voice.py run en_speech` to ASR-check and re-voice broken Mac-voiced Vietnamese clips on existing
`en_speech` (measured on 2 shards: cuts broken rate from `7.05% → 2.74%` on Common Voice and
`2.06% → 0.69%` on Libriheavy).

- **Already landed in `voice.py` before launch:**
  - **Clearest-8 s HNR reference (PR #250):** trims silence at 30 dB and clones from the highest-HNR
    8 s window (`audio/hnr.py:clearest`) instead of blindly taking the first 8 s. On 393 `yodas_en`
    clips (10–16 s), this raised output HNR by **`+0.25 ± 0.05 dB`**, cut `< 2 dB` HNR clips from
    **`1.1% → 0%`**, and cut catastrophic voice collapse (`speaker_sim < 0.25`) from
    **`3.9% → 1.8%`** ([tranche-tts](../agent-memory/tranche-tts.md#the-reference)).
  - **Unblocked shards & bounded disk (PR #253):** failed-translation rows remain unvoiced without
    holding back their shard; downloaded inputs and pushed outputs are deleted as shards finish
    (~800 GB total turnover).
- **Quality gates & improvements to apply during / after voicing:**
  - **Proper-noun CER fallback in ASR check:** 5 of 12 sampled GigaSpeech "broken" rows were valid
    English with Vietnamese proper names misspelled by Qwen3-ASR (*Binh Dinh → Benin*). Accept rows
    with `CER ≤ 0.10` at normal pace so entity-rich turns are not discarded: on the 40k English sources it keeps
    143 h of 1,519 h broken; a `WER ≤ 0.25` cap besides would keep 104 h, leaving out short lines as sound
    ([curation](../agent-memory/curation.md#the-40k-caches)). The rest are mostly real defects (repeats,
    omissions, wrong words; median CER 0.19), which only a second try recovers.
  - **Post-voicing audio curation (`curate_audio.py`):** measure and gate every voiced clip on
    **`speaker_sim ≥ 0.25`** (higher for Tier 2) and **`HNR ≥ 2.0 dB`** (plus `bandwidth_hz` on
    real-recording repeat targets).
  - **Multi-speaker check (`halves_sim`) with a clip-length rule:** run WeSpeaker first-half vs.
    second-half cosine on multi-speaker-prone corpora (`yodas*`, `yodas_en`), **only on clips
    `≥ 6 s`** (or with a duration-adjusted threshold): raw `halves_sim < 0.40` falsely flags 31–42%
    of `< 4 s` single-speaker clips, which would destroy the 2–5 s short-turn slice
    ([curation](../agent-memory/curation.md#audio)).
  - **TTS engine diversity:** Phase 1 keeps VoxCPM2's VI→EN slices (`pho`, `vivoice`, `giga`,
    `yodas` 0000–0003). Avoid letting 100% of Phase 2 overfit to VieNeu-TTS v3 Turbo's (130M)
    timbre and ~12% slower cadence if budget permits—either reserve a clean slice for VoxCPM2 / a
    second Apache engine or monitor `speaker_sim` and cadence on non-VieNeu eval sets.
  - **Persist all per-row quality columns** (`asr_cer`, `mt_qe`, `tts_wer`, `tts_cer`,
    `speaker_sim`, `halves_sim`, `hnr_db`, `bandwidth_hz`, `synth_score`, `duration_s`) so curation
    tiers can be re-cut in ~1–2 minutes without re-running MT, TTS, or Mimi encoding.

### 5.2 Cache build (`cache.py build --direction both`)
- Build every new source in both directions so opposite-direction caches supply source word
  timestamps (`start_floor`) and clean real-target rows supply Phase 2 repeat rows.
- The build ends by pushing each folder's manifest, so runs stream it at once; the 40k folders,
  built before manifests, need `python -m training.finetune.manifest build --push` once.
- **Mimi silence pre-roll decision (decide before encoding ~24k h of new caches):** fresh-state
  Mimi encoding creates frame-0 start-up codes (~58% residual mismatch at stream joins;
  [sft-training](../agent-memory/sft-training.md#trainer)). Either keep fresh-state encoding
  (compatible with Phase 1 caches immediately) or add a short silence pre-roll and re-encode Phase 1
  Mimi codes too (~half a cache build). **Never** mix pre-rolled and non-pre-rolled caches.

### 5.3 Noise bank expansion and quiet-clip level alignment
1. **Expand beyond OpenSLR 28 (6.7 h, 129 files):** add DNS Challenge / WHAM! / DEMAND / real
   ambient noise so 36–40k hours do not loop 129 files. Keep a strict held-out split of noise files
   for post-training room-hallucination testing ([noisy-source](../agent-memory/noisy-source.md#rooms)).
2. **Fix the quiet-clip / input-level mismatch (critical):** in the Nov 23 experiment (`exp1`),
   newly noisy-encoded caches dropped FLEURS-vi quiet clips (`< −32.5 dBFS`) by **−5 to −10 chrF**
   ([exposure-bias-runs](../agent-memory/exposure-bias-runs.md#the-quiet-clips)). Align the noisy
   encoder's gain distribution with the live/eval input level stage (`hibiki_mlx/level.py`,
   `eval_rows.read_source`), covering quiet clips down to `−35 dBFS` plus mild mic-EQ / codec
   diversity.
3. **Cache hygiene:** use distinct augmentation seeds across directions (`seed 0` `vi-en`, `seed 1`
   `en-vi`), and never put a clean cache beside its `-noisy` copy (noisy caches already keep 40% of
   rows clean). Keep `--room-share 0.5` active throughout SFT and GRPO.

---

## 6. Two-tier curation tables for WSD training

Once Phase 2 caches and audio measures finish, build **two** curation parquet files covering both
Phase 1 and Phase 2 caches (`train.py --curation`):

| Tier | Used in | Gate profile & mix |
|---|---|---|
| **Tier 1 (`curation_broad.parquet`)** | WSD stable phase (`--schedule constant`) | All hard gates (no broken/OCR/markup/overlap/duplicate/loop/eval-leak, `target_s ≤ 19.5 s`, `HNR ≥ 2.0 dB`, `speaker_sim ≥ 0.25`, `halves_sim ≥ 0.40` on `≥ 6 s` clips, `real_target bw ≥ 10.5 kHz`, non-synthetic real clips, speaker cap 15 h / video cap 2 h, `CER ≤ 0.15` EN / `≤ 0.25` VI, drop bottom ~5% `mt_qe` if scored). Real-in → TTS-out only, plus ~5% clean real-target repeat rows per direction. |
| **Tier 2 (`curation_anneal.parquet`)** | WSD decay branches (`--schedule decay`, ~10% tail) | Stricter quality cut (**~4–6k h total, 50/50 VI→EN & EN→VI**): top `mt_qe`, `speaker_sim ≥ 0.45`, `HNR ≥ 4.0 dB`, `CER ≤ 0.10` EN / `≤ 0.15` VI, zero synthetic-flagged rows anywhere (including viVoice), balanced domains (spontaneous + encyclopedic + read + 2–5 s turns), ~5% cleanest repeat rows per direction, full noisy augmentation + `--room-share 0.5`. |

---

## 7. Open data decisions

| Decision | Current default | Options / trade-off |
|---|---|---|
| **viVoice synthetic voices (20.9% flagged)** | Scored in `vivoice/synth/`; not yet gated in `curate.py` | Add `synth_score` gate to `curate.py` to exclude flagged viVoice clips from EN→VI repeat rows (and Tier 2) once Phase 2 supplies replacement VI repeat rows |
| **Vietnamese pool size (~14.1k h vs. 20k target)** | Stopped ingest here (~38% VI / ~62% EN) | Rebalance in training via VI upsampling / stream weighting to 45–55%; optional looser YODAS2 CER adds only +300–400 h; Bud500 rejected |
| **Mimi silence pre-roll** | Fresh-state encoding (matches Phase 1) | Decide before Phase 2 cache build: keep fresh-state, or add pre-roll and re-encode Phase 1 Mimi codes |
| **VieNeu 10.5 kHz bandwidth gate** | Off for all 48 kHz TTS targets | Keep off unless listening checks reveal dull VieNeu outputs (turning it on purges deep/male voices) |
| **Phase 2 TTS engine mix** | VieNeu-TTS v3 Turbo (3× faster, clearest-8 s ref) | Optionally voice a clean Tier 2 slice with VoxCPM2 or another Apache engine to reduce single-TTS timbre/cadence bias |
