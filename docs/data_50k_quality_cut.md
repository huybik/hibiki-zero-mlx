# Cutting the current data by the 40k quality plan

Date: 2026-11-29 · Code: [PR #225](https://github.com/huybik/hibiki-zero-mlx/pull/225) · Companion to
`docs/data_50k_quality_plan.md`

The current training data (8.78M rows, 17,734 h of recordings in each direction) now has a curation:
for each row and each direction, either "keep" or the first quality gate that leaves it out. Training
reads it with `--curation` and skips the rows it leaves out. No cache is rewritten.

As of this writing (after fixing the audit findings below), VI→EN keeps **12,512 h** and EN→VI
**7,858 h** (part of Libriheavy, PhoAudiobook and GigaSpeech 2 is still being measured). Once
measuring finishes, expect roughly **11,500–12,000 h VI→EN** (~5,200–5,400 h real Vietnamese +
~6,600 h real English target) and **~7,800 h EN→VI** (~7,500 h real English + 343 h viVoice).

## What a row must pass

The gates run in this order, each on the rows the ones before it kept. Hours are those of each row's
source recording.

| Gate | Leaves out | Why |
|---|---|---|
| no clip | tranche rows whose English was never voiced | nothing to train on |
| broken | tranche rows whose English TTS failed the ASR check (`en_broken`: 830 h, of which 816 h GigaSpeech 2) | in no cache; must leave before duplicate/speaker |
| ocr | Libriheavy rows matching `packs.OCR_MARK` (172 h) | already dropped by loader; must leave before overlap/speaker |
| markup | Libriheavy rows with `[193]` page numbers or OCR `*` glitches (both ways), plus `_italic_` marks (`vi-en` only) | page numbers/`*` are junk both ways; `_italic_` words are spoken aloud and cleanly translated into `text_vi`, so only literal `_` in `text_en` leaves `vi-en` |
| transcript | GigaSpeech 2 rows whose ASR disagrees with the transcript by over 10% CER | wrong text, wrong translation |
| long (both) | rows where *both* clips run over 19.5 s (before overlap) | leaves both ways, so never blocks a shorter overlapping row |
| overlap | Libriheavy rows sharing a 6-word run with an earlier kept row of the same recording | the segments overlap |
| noisy target | EN→VI only: GigaSpeech 2 | YouTube and podcast audio as a target |
| narrow band | EN→VI only: PhoAudiobook | 16 kHz files, nothing above ~7.7 kHz |
| long | per direction: rows whose *target* clip is over 19.5 s | leaves ≥2.82 s of delay room under `max_frames=280` (22.32 s); the 16 s source cap is for new ingest |
| two speakers | viVoice and GigaSpeech 2 rows whose recording's two halves sound like different people | the TTS cloned one voice for both |
| voice | rows whose cloned voice doesn't match the recording (`< 0.25`) | catastrophic cloning failure (stranger's voice) |
| target band | real-recording targets under 10.5 kHz (`real_target` only) | catches narrow-band 8/16 kHz real recordings (viVoice, Common Voice, Libriheavy); never applied to 48 kHz TTS outputs |
| target clarity | the target clip's HNR under 2.0 dB, or under 1 s of speech | noise, roughness, buzz |
| duplicate | a sentence the same speaker (GigaSpeech 2: any recording) already said in a kept row | repeats and re-uploads (411 h of TV boilerplate/re-uploads in GigaSpeech 2) |
| speaker | a reader's or channel's rows past its first 15 h | one voice should not dominate |

The target is what the model learns to speak: the real English recording (Common Voice, Libriheavy)
or the VoxCPM2 English clone (viVoice, PhoAudiobook, GigaSpeech 2) for VI→EN, and the real Vietnamese
recording or the VieNeu Vietnamese clone for EN→VI. Noisy or 16 kHz audio stays as a source, since
real microphones sound like that, as the plan asks.

### The audio measures

Every row not dropped in *both* directions by `PRE_AUDIO_GATES` gets its two clips decoded the way
the cache build decodes them, then measured:

- **Bandwidth (`audio/bandwidth.py`):** highest frequency within 50 dB of the spectrum's peak at
  Mimi's 24 kHz, vectorized with `scipy.fft.rfft` (0 Hz max diff vs `scipy.signal.welch`, 3–4×
  faster). Taken only for real recordings that can be targets (`en_speech` and `vivoice`; skipped on
  `giga`, `pho` and all TTS clips).
- **Clarity (`voice_scores.py`):** harmonics-to-noise ratio (HNR) with exact power-of-two 1024-point
  FFT (max diff 8e-6 dB vs 1280). Offloaded to CUDA GPU (`hnr_db_batch`) on the box where CPU workers
  are the bottleneck; run on CPU workers on Mac MPS where the GPU is the bottleneck. Skipped for
  `giga` and `pho` real recordings (`NEVER_TARGET = set(NOT_TARGETS)`).
- **Voice match (`voice_scores.py`):** WeSpeaker ResNet34-LM cosine between the recording and its
  clone, and between the recording's two halves (viVoice, GigaSpeech 2), batched in 2.0 s
  right-padded buckets with masked frame-mean and float32 masked TSTP on a native float16 conv/BN
  trunk (~5× faster embedding throughput on MPS, min cosine 0.994 and median 0.9992 vs unbatched
  float32).

Thresholds:

| Measure | Line | What it rests on |
|---|---|---|
| clone vs recording | 0.25 | catastrophic-collapse floor (strangers 0.17 at p95; VieNeu own clip 0.24 at p1, VoxCPM2 0.56 at p1) |
| recording halves | 0.40 | halves of two different channels 0.42 at p95; halves of one clip 0.49 at p1 |
| real target bandwidth | 10.5 kHz | Mimi codes to 12 kHz; applied to real recordings only (`real_target`) |
| target HNR | 2.0 dB | Libriheavy's 5th percentile is 2.1; the models' own speech scores 4–7 dB |

## Audit fixes (2026-11-29)

Four issues found in the first pass were fixed in `curate.py` / `curate_audio.py`:

1. **Removed 10.5 kHz Welch cutoff on 48 kHz TTS outputs (+~2,300 h EN→VI, +~290 h Pho VI→EN):**
   On 1.54M measured `en_speech` rows, the VieNeu clips dropped by `<10.5 kHz` actually had **higher
   HNR** (6.30 dB median vs 5.89 dB kept) and **3× fewer `<2 dB` clips** (0.40% vs 1.23%), with
   identical `speaker_sim` (0.551 vs 0.549), while Libriheavy per-speaker drop rates spanned 1% (p10)
   to 65% (p90) with 103 speakers losing >70% of rows. VieNeu's natural roll-off near 10 kHz caused
   the −50 dB cutoff to purge clean deep/male voices. `target band` now applies to `real_target`
   only.
2. **Changed `long` from symmetric `max(en_s, vi_s) > 17.0` to directional `target_s > 19.5`:**
   The 16 s source ceiling is for new ingest (preventing VieNeu targets from exceeding 280 frames).
   On existing caches, both lengths are known, and `target_s ≤ 19.5` keeps ≥2.82 s of delay room
   under 22.32 s, recovering ~1,000+ h of healthy cached rows.
3. **Excluded `en_broken` (830 h) and `packs.OCR_MARK` (172 h) before `overlap` / `duplicate` /
   `speaker`:** GigaSpeech 2's 816 h of uncached `en_broken` rows had inflated kept hours, won
   `duplicate` ties against healthy rows, and would have been measured unnecessarily by
   `curate_audio.py`.
4. **Split Libriheavy `markup`:** `[num]` (10.3k rows) and OCR `*` glitches (26.6k rows) leave both
   ways; `_word_` italics (78.4k rows, ~275 h) leave `vi-en` only and stay in `en-vi`.

## Hours as of this writing

Measured: Common Voice, viVoice, ~half of PhoAudiobook, ~40% of Libriheavy. GigaSpeech 2 is not
measured yet; the rest is measured on the Mac ([curation](agent-memory/curation.md#state)). A row not yet measured passes every audio gate, so the kept hours below will fall
slightly (mainly Libriheavy VI→EN clarity/band ~3–4% and GigaSpeech 2 halves/clarity ~3–5%).

VI→EN:

| Gate | Common Voice | GigaSpeech 2 | Libriheavy | PhoAudiobook | viVoice | Total |
|---|---:|---:|---:|---:|---:|---:|
| all | 943 | 5,738 | 9,542 | 939 | 571 | 17,734 |
| no clip | 0 | 256 | 0 | 0 | 0 | 256 |
| broken | 0 | 816 | 0 | 6 | 7 | 830 |
| ocr | 0 | 0 | 172 | 0 | 0 | 172 |
| markup | 0 | 0 | 324 | 0 | 0 | 324 |
| transcript | 0 | 208 | 0 | 0 | 0 | 208 |
| overlap | 0 | 0 | 1,081 | 0 | 0 | 1,081 |
| long | 0 | 37 | 491 | 15 | 2 | 545 |
| two speakers, voice | 8 | 0 | 2 | 0 | 1 | 12 |
| target band | 12 | 0 | 128 | 0 | 0 | 140 |
| target clarity | 75 | 0 | 122 | 3 | 1 | 200 |
| duplicate | 0 | 411 | 3 | 2 | 5 | 420 |
| speaker | 12 | 0 | 926 | 0 | 97 | 1,035 |
| **kept** | **836** | **4,011** | **6,293** | **914** | **459** | **12,512** |
| of which not yet measured | 1 | 4,011 | 3,882 | 492 | 8 | 8,394 |

EN→VI:

| Gate | Common Voice | GigaSpeech 2 | Libriheavy | PhoAudiobook | viVoice | Total |
|---|---:|---:|---:|---:|---:|---:|
| all | 943 | 5,738 | 9,542 | 939 | 571 | 17,734 |
| no clip | 0 | 256 | 0 | 0 | 0 | 256 |
| broken | 0 | 816 | 0 | 6 | 7 | 830 |
| ocr | 0 | 0 | 172 | 0 | 0 | 172 |
| markup | 0 | 0 | 105 | 0 | 0 | 105 |
| transcript | 0 | 208 | 0 | 0 | 0 | 208 |
| overlap | 0 | 0 | 1,081 | 0 | 0 | 1,081 |
| noisy target, narrow band | 0 | 4,456 | 0 | 933 | 0 | 5,389 |
| long | 1 | 2 | 344 | 0 | 0 | 348 |
| two speakers, voice | 8 | 0 | 2 | 0 | 1 | 12 |
| target band | 0 | 0 | 0 | 0 | 138 | 138 |
| target clarity | 16 | 0 | 18 | 0 | 0 | 34 |
| duplicate | 0 | 0 | 3 | 0 | 4 | 7 |
| speaker | 13 | 0 | 1,208 | 0 | 79 | 1,300 |
| **kept** | **906** | **0** | **6,609** | **0** | **343** | **7,858** |
| of which not yet measured | 1 | 0 | 4,054 | 0 | 10 | 4,065 |

## Speed optimizations (2026-11-29)

- **Mac, the whole remaining pass (2026-11-29):** PhoAudiobook **8.3 s a shard** (45 s before
  `928aa5e`, 22.5 s after it), Libriheavy ~100–115 rows/s, GigaSpeech 2 **~67 s a shard**: the
  speaker ResNet on the Neural Engine beside MPS (`--ane`), BatchNorm folded, 1 s buckets for short
  clips, GigaSpeech 2's and viVoice's whole recording combined from its halves, and `nice -n 10`
  instead of 19 (which confined the job to the efficiency cores). The ~19.5 h the pass had left is
  now ~8–9 h. Parity with the earlier measures: bandwidth and HNR identical, `speaker_sim` median
  diff 0.002–0.007 (details in the curation note).
- **Box CUDA (5090, CPU-worker bound):** skips 816 h of `en_broken` GigaSpeech 2 + 172 h OCR rows
  pre-audio, skips `tts_bw_hz` everywhere, vectorizes `bandwidth_hz` (3–4× faster, 0 Hz diff),
  offloads `hnr_db` to CUDA GPU (`hnr_db_batch`), and halves IPC bandwidth via `int16` slices.

## Using it

```bash
python -m training.finetune.train ... --curation /Volumes/data/datasets/curation/curation.parquet
```

`grpo.py` and `grpo_profile.py` take the same flag. Validation rows are never curated, so scores
stay comparable with past runs.
