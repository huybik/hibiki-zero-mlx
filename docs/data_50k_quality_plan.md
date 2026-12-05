# Scaling to 40k Hours: Data Quality Plan

Date: 2026-11-28 (updated 2026-11-29 for 40k h target)

## Motivation

Empirical results from the current ~17.5k unique hours (~10.5k real EN in `en_speech`, ~6k real VI in
PhoAudiobook + viVoice + GigaSpeech 2, and ~1k real VI in the YODAS3 pilot) show that simply scaling
the existing recipe toward 40k hours will hit diminishing returns or regress:

- Adding more GigaSpeech 2 moved FLEURS by nothing in round 4
  ([tranche-yodas](agent-memory/tranche-yodas.md)).
- The 1k-hour YODAS3 pilot produced **+0.05 chrF** (`[-0.30, +0.41]`) on real Vietnamese while
  **hurting EN→VI** (`-1.48` on FLEURS-en test, `-1.78` on dev;
  [tranche-yodas](agent-memory/tranche-yodas.md#pilot-results)).
- On outside conversational speech, the shipping model wrote English for 18 of 100 OneVoice EN→VI
  clips (quiet, conversational) and misidentified the user's own Vietnamese mic clips as English
  ([two-way](agent-memory/two-way.md#next)).

This document records the pipeline and data-design changes to make **before** scaling to ~40k total
hours so every added hour improves both translation accuracy and voice-preserving speech quality.

---

## Target Budget (~40k Hours Total)

Aim for **~40k total unique hours**, balanced as closely as clean open corpora allow (~20–24k h
real English + ~16–20k h real Vietnamese):

| Language | Existing (curated) | New generation | Total target |
|---|---:|---:|---:|
| Real English (`en-vi` source; clean subset `vi-en` target) | ~8.5–9k h (`en_speech`) | ~11–13.5k h (`yodas_en` spontaneous) | **~20–22.5k h** |
| Real Vietnamese (`vi-en` source; clean subset `en-vi` target) | ~5.5–6.5k h (tranche + YODAS3 pilot) | ~3.75k h (YODAS3 0023–0079) + ~4.7–6k h (YODAS2) | **~14–16.5k h** *(up to ~18–20k if clean pools allow)* |
| **Total** | **~14–15.5k h** | **~20–23k h** | **~35–40k h** |

Do **not** pad Vietnamese to 20k with low-quality livestreams or high-CER (>0.30–0.35) noisy YouTube
chatter: ~22–24k real EN + ~16k clean real VI is stronger than a 20k/20k split diluted with bad
transcripts or single-speaker livestreams.

---

## 1. Decouple Source and Target Quality (Stop Symmetric Flipping)

Currently every corpus is built in both `vi-en` and `en-vi` directions. That creates two leaks:

- **Noisy real audio becomes a generated target:** flipping noisy YouTube Vietnamese (YODAS /
  GigaSpeech 2) into `en-vi` trains the model to synthesize background noise, room reverb, and
  clipped mic audio.
- **Synthetic TTS becomes the source:** in the first two-way run, ~80% of EN→VI rows heard
  voice-cloned English rather than real English, driving EN→VI regressions on real speech.

### Changes

- **Gate source and target asymmetrically:**
  - **Source side:** allow noisy, reverberant, 16 kHz, and phone-band real recordings (matching live
    mic and FLEURS conditions).
  - **Target side:** require clean, studio-grade, full-band speech with high clarity (HNR /
    UTMOS / DNSMOS). Apply the **10.5 kHz bandwidth gate only to real recordings** (catching 8/16 kHz
    upsampled sources such as PhoAudiobook or narrow-band YouTube clips) — **not** as a per-clip
    Welch −50 dB cutoff on 48 kHz VieNeu/VoxCPM2 TTS outputs, where natural spectral roll-off above
    10 kHz systematically purges clean, high-HNR deep/male voices.
- **Keep dirty real-VI as `vi-en` only:** only flip the cleanest real-VI subset (passing a strict
  target-cleanliness gate) into `en-vi`.
- **Unlock 16 kHz real English for `en-vi`:** [en-speech-corpus](agent-memory/en-speech-corpus.md)
  excluded 16 kHz English corpora because EN was treated as a generated `vi-en` target. For `en-vi`,
  16 kHz real conversational, podcast, and telephony English is ideal source speech paired with
  clean 48 kHz Vietnamese TTS targets.

---

## 2. Rebalance Domains, Speakers, and Utterance Lengths

Current domain skew:

- **English (~10.5k h):** ~91% Libriheavy (older literary audiobooks, with 24.5% overlapping 6-word
  runs within recordings) + ~9% short Common Voice read prompts; virtually no spontaneous,
  conversational, technical, or news English.
- **Vietnamese (~7k h):** mostly YouTube monologues and audiobooks; weak on dialogue,
  encyclopedic/news/medical/tech vocabulary (FLEURS / MultiMed-ST), and Central/Southern dialects.

### Changes

- **Balance real sources (~20–24k real-EN + ~16–20k real-VI)** rather than relying heavily on
  TTS-sourced directions.
- **Expand English beyond Libriheavy:** add ~11–13.5k h of spontaneous, conversational, podcast,
  interview, and encyclopedic/news English (e.g., YODAS3 EN, Emilia-YODAS EN if access is granted,
  podcasts/talks), with strict per-speaker/channel caps (15 h/speaker or 20 min/video) and
  deduplication.
- **Expand Vietnamese beyond GigaSpeech 2:** combine remaining YODAS3 (`0023–0079`) with YODAS2
  (`espnet/yodas2`) plus any clean conversational/news/regional-dialect sources (preserving strict
  eval n-gram deduplication in [filters.py](../training/tranche/filters.py)).
- **Add a 10–15% slice of short utterances (2–5 s):** the `5.0–22.4 s` floor in
  [yodas.py](../training/tranche/yodas.py) starves the model of short conversational turns (such as
  the OneVoice failures).

---

## 3. Fix Segmentation, Multi-Speaker Clips, and the 280-Frame Trap

In the YODAS pilot, **18.8% of VieNeu-voiced rows were rejected at cache build** for exceeding
`max_frames = 280` (22.32 s) because VieNeu speaks ~12% slower than VoxCPM2 and English runs
~1.15–1.27× longer than Vietnamese ([tranche-yodas](agent-memory/tranche-yodas.md#pilot)).
Moreover, in [rows.py](../training/cache/rows.py), long clips collapse `room_s` toward 0, forcing
**near-zero target delay** on the longest, hardest sentences.

### Changes

- **New data ingest:** lower the source clip length ceiling from 22.4 s to **15–16 s** so
  VieNeu-voiced targets stay comfortably under 22.32 s with healthy delay room, recovering ~10–15%
  wasted TTS compute.
- **Existing already-cached data:** gate **directionally on target length** (e.g., `target_s ≤ 19.5 s`,
  leaving ≥2.8 s of delay room under 280 frames) rather than symmetrically dropping `max(en_s, vi_s) > 17 s`,
  which needlessly discards >1,000 h of already-voiced rows with ample delay room.
- **Cut on sentence/clause boundaries** (using punctuated ASR + word timestamps or acoustic pauses)
  rather than arbitrary mid-clause boundaries.
- **Detect and drop/split multi-speaker clips before TTS:**
  [engine.py](../training/tranche/vieneu/engine.py) clones from the first 8 s of a clip. On
  interviews/podcasts where speaker B enters mid-clip, the whole target is synthesized in speaker
  A's voice. Run a cheap WeSpeaker embedding similarity check between the first and second half of
  each clip before voicing.

---

## 4. Clean Source Transcripts and Use Dual-ASR Consensus Before MT/TTS

Current transcript defects that propagate into MT and TTS:

- **GigaSpeech 2:** unpunctuated ALL-CAPS transcripts get lowercased into `en-vi` targets
  ([tranche-cache](agent-memory/tranche-cache.md)), teaching unpunctuated lowercase Vietnamese.
- **Libriheavy:** 1.7% OCR-damaged rows (`OCR_MARK`) were only dropped at training time after
  translation and voicing; `[193]` page numbers, OCR `*` glitches, and `_italic_` markup remain
  ([en-speech-corpus](agent-memory/en-speech-corpus.md#quality-filters)). Note that `_word_`
  italics are spoken by the reader and translated cleanly into `text_vi`, so they should only be
  stripped/filtered for `vi-en` (where raw `_` sits in target text), not dropped from `en-vi`.
- **YODAS3:** gating a single FP8 Qwen3-ASR pass against noisy YouTube captions at `CER ≤ 0.15`
  discards good speech in the `0.15–0.25` band where YouTube captions are noisy, while letting
  shared errors through.

### Changes

- **Pre-clean text before MT and TTS:** strip OCR artifacts, page numbers, and markup up front, and
  standardize casing and punctuation across all corpora (and keep unpunctuated GigaSpeech 2 out of
  `en-vi` targets).
- **Use two-system ASR agreement for unlabelled web speech (YODAS2/3):** keep Qwen3-ASR's
  punctuated transcript when it agrees with YouTube captions (CER ≤ 0.15 for EN where the pool is
  large, ≤ 0.25 for VI where the pool is scarce), or pair Qwen3-ASR with a second ASR / CTC score
  where captions are unreliable.
- **Run a music/overlap/SNR pre-filter before ASR and TTS** so musical or heavily overlapped clips
  do not burn GPU cycles or corrupt speaker enrollment.

---

## 5. Add Semantic MT Quality Estimation and Spoken-Simultaneous Rules

Translation is now unified on one model for both directions, `Qwen4-35B-A3B`
([tranche-translate](agent-memory/tranche-translate.md)); its predecessor `Qwen3.8-27B` already fixed
`Index-Translate`'s EN→VI spoken-digit failures and literal sense errors. However, `bad()` in
[translate.py](../training/tranche/translate.py) still checks only surface heuristics (empty,
non-Latin script, `[`, source-language echo, and upper character bound). It misses:

- **Silent truncation / dropped clauses** (no lower length-ratio gate),
- **Semantic mistranslations**,
- **Heavy clause reordering**, which increases latency (LAAL / End Offset) in simultaneous
  translation.

### Changes

- **Score translations with reference-free MT QE** (e.g., COMETKiwi / MetricX-QE batched on GPU)
  and drop or re-translate the bottom 5–10% with a stronger model.
- **Add a minimum length-ratio check** to `bad()` to catch dropped clauses immediately.
- **Enforce spoken TTS normalization and monotonic-friendly phrasing in both directions:** expand
  numbers, units, and abbreviations for TTS in VI→EN as well as EN→VI; keep clause order reasonably
  monotonic where natural in the target language; translate all new English corpora in **document
  order with context** rather than shuffled single sentences.

---

## 6. Upgrade TTS Quality, Voice-Match Gating, and Engine Diversity

Moving from VoxCPM2 to VieNeu-TTS v3 Turbo gave a 3× speedup, but reduced voice match by **−0.081**
(`0.687 → 0.604`), roughly doubled the broken rate (`3.9% → 7.1–8.7%`), and slowed cadence by ~12%
([tranche-tts](agent-memory/tranche-tts.md)). Meanwhile,
[voice.py](../training/tranche/voice.py) gates only on ASR WER/CER and global pace — not on voice
similarity or audio clarity.

### Changes

- **Gate every generated clip on `speaker_sim` (WeSpeaker) + `UTMOS`/`HNR`** alongside the ASR
  check, reusing the fast PyTorch WeSpeaker/HNR scorers in
  [voice_scores.py](../training/finetune/voice_scores.py). Drop or retry rows where cloning
  collapsed or audio exhibits codec buzz/clipping.
- **Select the cleanest reference per speaker/video** instead of always cloning from the row's own
  first 8 s. On verified single-speaker recordings/videos, enrolling from the highest-SNR,
  speech-dense 6–8 s segment improves both voice match and TTS reliability.
- **Mix TTS engines across the 40k hours:** avoid voicing 100% of new synthetic targets with a
  single 130M model so the student/teacher does not overfit to VieNeu's timbre and slower cadence
  (in the YODAS pilot, the only notable VI→EN lift was on VieNeu-voiced eval sets). Keep VoxCPM2
  (already voicing PhoAudiobook, viVoice, GigaSpeech 2, and YODAS 0000–0003) and/or mix another
  high-fidelity Apache engine on clean slices alongside VieNeu.
- **Keep ASR checking mandatory on 100% of generated speech in both directions** (including
  completing `voice.py run en_speech` on the existing `en_speech` Vietnamese clips).
- **Fix proper-noun false rejections in `voice.py`:** 5 of 12 sampled GigaSpeech "broken" rows were
  valid English containing Vietnamese proper names misspelled by Qwen3-ASR (*Binh Dinh → Benin*;
  [tranche-tts](agent-memory/tranche-tts.md#the-check)). Add a CER fallback (e.g., accept when
  `WER ≤ 0.25` and `CER ≤ 0.10` with normal pace) so entity-rich sentences are not systematically
  discarded.

---

## 7. Expand Acoustic Augmentation, Causal Timing, and Per-Row Metadata

- **Scale the noise/RIR augmentation bank far past OpenSLR 28's 6.7 h**
  ([noisy-source](agent-memory/noisy-source.md#conditions)): looping 129 background noise files over
  40k hours invites overfitting. Add DNS Challenge / WHAM! / DEMAND / real ambient noise, widen
  gain down to quiet microphone levels (`-35 dBFS`, addressing the quiet-clip collapse in
  [teacher-next](agent-memory/teacher-next.md#order)), add lossy codec and mic-EQ simulation, and
  enable `--room-share` during SFT (not only GRPO).
- **Strengthen causal alignment:** build on the `--pair-cache-dir` start-time floor
  ([sft-training](agent-memory/sft-training.md#target-timing)) with clause/word-level monotonic
  alignment bounds so target words do not anticipate unspoken source clauses mid-sentence.
- **Persist all quality metrics as parquet columns up front:** store `asr_cer`, `asr2_cer`,
  `mt_qe`, `tts_wer`, `speaker_sim`, `src_utmos`, `tgt_utmos`, `src_snr`, `bandwidth_hz`,
  `single_speaker_sim`, and `domain` on every row. At 40k hours, this allows filtering,
  curriculum scheduling, or upweighting top-tier data at cache/training time without re-running MT
  or TTS.

---

## Implementation Priority Before Scaling

1. **Corpus mix & direction asymmetry:** add spontaneous/conversational/encyclopedic EN (~11–13.5k h)
   + diverse VI (~8.5–10k h from YODAS3 + YODAS2); stop flipping noisy real-VI into `en-vi` targets.
2. **Quality metadata & gates:** add `speaker_sim`, `UTMOS`/`HNR`/SNR, `MT-QE`, dual-ASR, and
   multi-speaker checks, stored per row; apply 10.5 kHz bandwidth only to real recordings, not 48 kHz
   TTS outputs.
3. **Segmentation & reference selection:** cap new source clips at 15–16 s (plus a 2–5 s
   conversational slice), use directional target length caps on existing caches, and enroll from the
   cleanest same-speaker segment.
4. **TTS & acoustic diversity:** mix TTS engines (do not run all 40k h through a single 130M model)
   and expand the noise/codec/level augmentation bank.
