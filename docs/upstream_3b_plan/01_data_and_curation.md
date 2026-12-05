# Part 1: Data Mix, Curation, and Cache Readiness

Back to [README.md](README.md) · Next: [02_sft_recipe.md](02_sft_recipe.md)

This document specifies how to assemble the ~40k-hour dataset for a clean start from upstream 3B
so that every direction hears real human speech and generates clean, voice-matched audio. It
implements the rules in [data_50k_quality_plan.md](../data_50k_quality_plan.md) using the
training-time row-exclusion design in [curation](../agent-memory/curation.md).

---

## 1. Corpus inventory (post-ingest)

Ingest for the new pools finished on 2026-11-30 ([data-40k](../agent-memory/data-40k.md)):

| Direction's primary real source | Existing (curated est.) | Newly ingested | Raw real total | Notes |
|---|---:|---:|---:|---|
| **Real English (`en-vi` source)** | ~6–8k h (`en_speech`: Libriheavy + CV) | 15,713 h (`yodas_en` 0000–0334) | **~22–24k h** | `yodas_en` adds spontaneous/conversational English (~11% under 5 s); ~3.5% flagged synthetic |
| **Real Vietnamese (`vi-en` source)** | ~5k h (PhoAudiobook + viVoice + GigaSpeech 2) | 3,568 h (`yodas` 0023–0079) + 4,689 h (`yodas2`) + 3,197 h (`yodas_more`) + 1,121 h (`vietspeech`) | **~17.6k h** | ~14k h human after synthetic-voice filtering (see §3); `vietspeech` is 16 kHz VI→EN only (669 h under 5 s) |

*Existing `yodas` pilot shards (0000–0022, ~1k h VI) also fold into the real-VI pool after the same
curation and synthetic-voice checks.*

---

## 2. Asymmetric source vs. target rules (stop symmetric flipping)

Caches are still built in pairs (`--direction both`) so each row's other direction supplies source
word timestamps for `start_floor` ([sft-training](../agent-memory/sft-training.md#target-timing)),
but **training selects rows asymmetrically via `--curation`**:

```text
Source side (what the model HEARS)              Target side (what the model GENERATES)
───────────────────────────────────             ──────────────────────────────────────
• Real human speech preferred                   • Clean, studio-grade, full-band speech ONLY
• Noisy, reverberant, 16 kHz, phone-band OK     • HNR ≥ 2.0 dB, ≥ 1 s speech, no buzz/clipping
• Short 2–5 s turns included (10–15%)           • Real-recording targets: bandwidth ≥ 10.5 kHz
• Per-speaker / per-video caps enforced         • TTS targets: no 10.5 kHz Welch cutoff (preserves
                                                  deep/male voices), gated on speaker_sim + HNR + ASR
```

Concrete per-corpus routing:

| Corpus | Allowed in `vi-en`? | Allowed in `en-vi`? | Why |
|---|---|---|---|
| `giga` (GigaSpeech 2) | **Yes** (real VI source, CER ≤ 0.10) | **No** | Noisy YouTube audio + unpunctuated ALL-CAPS transcripts |
| `pho` (PhoAudiobook) | **Yes** (real VI source) | **No** | 16 kHz native (~7.7 kHz cutoff) |
| `vietspeech` | **Yes** (real VI source, 16 kHz, short turns) | **No** | 16 kHz single sentences |
| `vivoice` | **Yes** (real VI source, human subset) | **Clean human subset only** | Exclude multi-speaker (`halves_sim < 0.40`), `<10.5 kHz`, `<2 dB HNR`, and synthetic-flagged channels |
| `yodas` / `yodas2` / `yodas_more` (VI) | **Yes** (human subset; cap or exclude synthetic) | **Cleanest human subset only** (or skip) | Only flip rows passing `bw ≥ 10.5 kHz`, `HNR ≥ 2.0 dB`, `halves_sim ≥ 0.40`, non-synthetic, punctuated |
| `en_speech` (Libriheavy + CV) | **Capped small share (≤15% of VI→EN)** | **Yes** (curated real EN source) | VI→EN source here is VieNeu TTS; round 4e regressed real VI when `en_speech` hit 29% |
| `yodas_en` | **Clean human subset only** (optional) | **Yes** (primary spontaneous real EN source) | Fixes the 91% Libriheavy audiobook skew |

**Direction balance target:** aim for roughly **45–55% `vi-en` / 45–55% `en-vi`** in directional
training hours, with **≥85% real human sources** in both directions (do not backfill EN→VI with
voice-cloned English from the VI tranche unless a small clean subset is explicitly ablated).

---

## 3. Filter synthetic voices out of "real" YouTube corpora

Two calibrated synthetic-speech detectors (`lab260/Spectra-AASIST3`, Apache-2.0, and
`Speech-Arena-2025/DF_Arena_1B_V_1`, measurement only) showed that YouTube Vietnamese contains a
large share of TTS channels ([data-40k](../agent-memory/data-40k.md#synthetic-voices)):

- `yodas_more`: **~55%** flagged by both detectors (~1.8k of 3.2k h)
- `yodas` (0023–0079): **~31%** (~1.1k of 3.6k h)
- `vivoice`: **~18–34%**
- `yodas2` (vi100/101): **~11%** (~0.5k of 4.7k h)
- `vietspeech`: **~7%**; `yodas_en`: **~3.5%**; `giga`: **0.5%**

Before translation/voicing (or before training via `curation.parquet`):
1. Run `Spectra-AASIST3` (Apache-2.0) on all rows (or 3–5 probe rows per video, since flags cluster
   by video: 92% of multi-row videos are all-flagged or all-clean) and store `synth_score` in the
   row metadata / curation table.
2. **Hard rule:** never use a synthetic-flagged clip as a **real target** (`en-vi` target in
   `vivoice`/`yodas*`).
3. **Source rule:** drop synthetic-flagged videos from `yodas_more` and `yodas` before spending
   MT/TTS GPU hours on them (especially `yodas_more`, where >50% of voicing compute would otherwise
   be spent re-voicing YouTube TTS). Keep a small listen-verified spot check of flagged vs.
   unflagged clips to confirm the threshold.

---

## 4. Translation, TTS diversity, and pre-cache quality gates

Before building caches for the 12.3M new rows:
- **Translation (`Qwen4-35B-A3B`):**
  - Keep packed document-order context (`w8_terse`) in both directions.
  - Add a **minimum length-ratio check** in `translate.py:bad()` to catch silent clause drops.
  - Score translations with a batched reference-free **MT-QE** model (e.g., COMETKiwi / MetricX-QE)
    and store `mt_qe` per row so Tier 2 curation can drop the bottom 5–10%.
- **Multi-speaker check before TTS:**
  - Run `halves_sim` (WeSpeaker first-half vs. second-half cosine, threshold `0.40`) on new
    multi-speaker-prone corpora (`yodas_en`, `yodas*`) *before* voicing, or exclude in curation.
- **TTS engine diversity & voice gating:**
  - Do not voice all 28k+ new hours exclusively through VieNeu-TTS v3 Turbo (130M): in the YODAS
    pilot, VieNeu's cadence was ~12% slower and voice match dropped −0.081 vs. VoxCPM2
    ([tranche-tts](../agent-memory/tranche-tts.md)). Keep VoxCPM2's existing tranche slices and mix
    a second high-fidelity Apache TTS engine (or VoxCPM2 on clean slices) alongside VieNeu.
  - Gate every voiced clip on **`speaker_sim` (≥ 0.25 hard floor; higher for Tier 2)** +
    **`HNR` (≥ 2.0 dB)** + **ASR check** (add CER fallback `WER ≤ 0.25 and CER ≤ 0.10` so valid
    sentences with Vietnamese proper names aren't discarded).
  - For verified single-speaker recordings/videos, enroll the TTS prompt from the cleanest
    6–8 s speech-dense segment rather than blindly taking the first 8 s.
- **Persist all quality columns** (`asr_cer`, `mt_qe`, `tts_wer`, `tts_cer`, `speaker_sim`,
  `halves_sim`, `hnr_db`, `bandwidth_hz`, `synth_score`, `duration_s`) so curation thresholds can
  be tuned in ~1 minute without re-running MT, TTS, or Mimi encoding.

---

## 5. Noise bank expansion, level alignment, and Mimi cache notes

1. **Expand the augmentation bank beyond OpenSLR 28 (6.7 h):**
   - Add DNS Challenge / WHAM! / DEMAND / real ambient recordings so 40k hours do not loop the same
     129 background files. Keep a strict held-out split of noise files for post-training room
     hallucination testing ([noisy-source](../agent-memory/noisy-source.md#rooms)).
2. **Fix the quiet-clip / input-level mismatch (critical):**
   - In the Nov 23 experiment (`exp1`), training on newly noisy-encoded caches dropped FLEURS-vi
     quiet clips (`< −32.5 dBFS`) by **−5 to −10 chrF**
     ([exposure-bias-runs](../agent-memory/exposure-bias-runs.md#the-quiet-clips)).
   - Ensure the noisy cache encoder's gain distribution matches what the live/eval **input level
     stage** (`hibiki_mlx/level.py`, `eval_rows.read_source`) actually outputs—including both
     level-staged loud clips and quiet clips down to −35 dBFS, plus mild mic-EQ / codec diversity.
   - Always use distinct augmentation seeds across directions (`seed 0` for `vi-en`, `seed 1` for
     `en-vi`) and never put a clean cache folder beside its `-noisy` copy (noisy caches already keep
     40% of rows clean).
3. **Mimi silence pre-roll (optional, decide before encoding new caches):**
   - Encoding each clip from a fresh Mimi state creates frame-0 start-up codes and ~58% residual
     mismatch at stream joins ([sft-training](../agent-memory/sft-training.md#trainer)).
   - Because ~28k hours of new caches have not been built yet, decide upfront whether to keep
     existing fresh-state encoding (consistent with existing curated caches) or add a short silence
     pre-roll (requires re-encoding existing caches' Mimi codes too, ~half a cache build, to avoid
     a split distribution). Do **not** mix pre-rolled and non-pre-rolled caches without testing.

---

## 6. Two-tier curation tables for WSD training

Because `train.py --curation` filters rows at load time without rewriting caches, generate **two**
curation parquet files from the same measured metadata:

| Tier | Used in | Gate profile |
|---|---|---|
| **Tier 1 (`curation_broad.parquet`)** | WSD stable phase (`--schedule constant`) | All hard gates: no broken/OCR/markup/overlap/duplicate, `target_s ≤ 19.5 s`, asymmetric real-target bandwidth `≥ 10.5 kHz`, `HNR ≥ 2.0 dB`, `speaker_sim ≥ 0.25`, `halves_sim ≥ 0.40`, non-synthetic real targets, speaker cap 15 h, `CER ≤ 0.15` (EN) / `≤ 0.25` (VI), drop bottom ~5% `mt_qe` |
| **Tier 2 (`curation_anneal.parquet`)** | WSD decay branches (`--schedule decay`, ~10% tail) | Stricter quality cut (~4–6k h total, 50/50 EN/VI): top `mt_qe`, `speaker_sim ≥ 0.45`, `HNR ≥ 4.0 dB`, `CER ≤ 0.10` (EN) / `≤ 0.15` (VI), zero synthetic-flagged rows on either side, balanced domains (conversational + encyclopedic + read + short 2–5 s turns) + full noisy augmentation |
