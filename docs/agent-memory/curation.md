# Curation

Read when touching `training/finetune/curate.py`, `curate_audio.py`, `training/audio/bandwidth.py`,
a run's `--curation` (`rows.load_rows`) or `training/hub.py`'s `read_columns`: which rows of the
current training data each direction leaves out, by the 40k data-quality plan, and the measures
behind it.
Back to [CONTEXT.md](../../CONTEXT.md) · [Decision](#decision) · [Gates](#gates) · [Audio](#audio) ·
[Results](#results) · [State](#state) · [Running](#running)

## Decision

- The user asked for a smaller, cleaner training set following the plan (2026-11-28), toned down to
  40k h total and audited on 2026-11-29.
- A curation leaves rows out at training time, per direction (`--curation` on `train.py`,
  `grpo.py`, `grpo_profile.py`; `rows.curated_out`): caches are never rewritten
  ([sft-data-caches](sft-data-caches.md)), the noisy copies keep the clean caches' ids
  ([noisy-source](noisy-source.md)), and a gate's threshold changes with one `gate` run (~1 min).
  Validation rows are not curated.
- Asymmetric, as the plan says: noisy, 16 kHz or reverberant recordings stay as sources; a
  target must be full band (10.5–12 kHz for real recordings), clear (high HNR) and its speaker's
  voice. GigaSpeech 2 (noisy) and PhoAudiobook (16 kHz) are VI→EN only.

## Gates

`curate.py gate` gives each row, per direction, the first gate that leaves it out, in this order
(each on the rows the gates before it kept; "earlier" is id order). The duplicate key keeps letters
of every script: Arrow's `\w` is ASCII's, and had read "mẹ ơi" and "mè ơi" as one sentence.

| Gate | Leaves out | Why |
|---|---|---|
| no clip | a tranche row whose English was never voiced (256 h) | in no cache |
| broken | a tranche row whose English TTS failed the ASR check (`en_broken`, 830 h: 816 h GigaSpeech 2) | in no cache; must leave before duplicate/speaker |
| ocr | a Libriheavy row matching `packs.OCR_MARK` (172 h) | dropped by loader; must leave before overlap/speaker |
| markup | Libriheavy `[193]` page numbers and OCR `*` glitches (both ways, 105 h), plus `_italic_` marks (`vi-en` only, +219 h) | reader speaks `_italic_` words and `text_vi` has no `_` |
| transcript | a GigaSpeech 2 row whose ASR CER against its transcript is over 0.10 | 0.10–0.15 held a wrong number in 5 of 20 ([tranche-cache](tranche-cache.md#gates)) |
| long (both) | both clips over 19.5 s (before overlap) | leaves both ways, never blocks shorter overlapping rows |
| overlap | a Libriheavy row sharing a 6-word run with an earlier kept row of its recording | segments of one recording overlap ([en-speech-corpus](en-speech-corpus.md#quality-filters)) |
| noisy target | en-vi: GigaSpeech 2 | YouTube and podcasts as recorded |
| narrow band | en-vi: PhoAudiobook | 16 kHz files: nothing above ~7.7 kHz |
| long | per direction: target clip over 19.5 s | leaves ≥2.82 s delay room under `max_frames=280` (22.32 s) |
| two speakers | a viVoice or GigaSpeech 2 row whose recording's halves score under 0.40 | the TTS clones one voice for both ([Audio](#audio)) |
| voice | a row whose clone scores under 0.25 against its recording | catastrophic cloning failure ([Audio](#audio)) |
| target band | a real-recording target (`real_target`) under 10.5 kHz | catches narrow-band 8/16 kHz real recordings; never applied to 48 kHz TTS outputs |
| target clarity | the target clip's HNR under 2.0 dB, or under a second of speech in it | noise, roughness, buzz ([Audio](#audio)); a click over silence |
| duplicate | a transcript its speaker already said in an earlier row every gate above kept (GigaSpeech 2: any row) | repeats and re-uploads (411 h in GigaSpeech 2); Common Voice prompts read by many speakers stay |
| speaker | a reader's or channel's rows past its first 15 h, of those every gate above keeps | one voice should not dominate |

## Audio

`curate_audio.py` measures every row not dropped in both directions by `PRE_AUDIO_GATES`, decoded
as the cache build decodes it (`audio/decode.py`):

- Bandwidth (`audio/bandwidth.py`, `bandwidth_hz`): HiFiTTS-2's estimate (highest frequency within
  50 dB of the Welch peak) at Mimi's 24 kHz, vectorized with `scipy.fft.rfft` (3–4× faster than
  `scipy.signal.welch`, 0 Hz max diff on 24/48 kHz real speech). Measured only for real recordings
  that can be targets (`en_speech` and `vivoice`); skipped on `giga`, `pho` (`NEVER_TARGET = set(NOT_TARGETS)`)
  and all TTS clips (`tts_bw_hz` is null).
  - Why TTS is not gated on 10.5 kHz: VieNeu's natural energy above 10 kHz is ~4e-5
    ([vi-tts](vi-tts.md)). On 1.54M measured `en_speech` rows, VieNeu clips under 10.5 kHz had
    higher HNR (6.30 vs 5.89 dB), 3× fewer `<2 dB` clips (0.40% vs 1.23%), identical `speaker_sim`
    (0.551 vs 0.549), and dropped 1% (p10) to 65% (p90) per Libriheavy speaker (103 speakers >70%
    dropped) — purging clean deep/male voices.
- `speaker_sim` and `halves_sim`: WeSpeaker ResNet34-LM cosines (`voice_scores.embeddings`),
  right-padded to 2.0 s buckets with masked frame-mean and float32 masked TSTP on a native float16
  conv/BN trunk (`_encoder_fast`) with cached `kaldi.fbank` mel banks/windows (~6–8 buckets per
  chunk instead of ~350–400; min cosine 0.994, median 0.9992 vs unbatched float32; ~5× faster on
  MPS). Halves only for `vivoice` and `giga`.
- HNR (`voice_scores.hnr_db` / `hnr_db_batch`): exact power-of-two 1024-point FFT (`640 + 266 = 906
  <= 1024`, max diff 8e-6 dB vs 1280). Offloaded to GPU (`hnr_db_batch`) on CUDA so CPU workers on
  box 62513802 only decode/resample/speech-cut; run in CPU workers on MPS so Mac GPU stays
  dedicated to ResNet34. Skipped for `giga` and `pho` real recordings (`NEVER_TARGET`).
- IPC: workers send `int16` PCM slices to the main process (half the pickle/pipe size of float32).
- Speed:
  - Mac MPS (3 PhoAudiobook shards, 2026-11-29): **~56 rows/s steady-state (~22–23 s/shard)**
    against **29 rows/s (~45 s/shard)** before (**1.93× faster**, 86% of bare M4 Pro FP16 peak);
    `tts_hnr_db` max diff `0.00001 dB`, `speaker_sim` median diff `0.0018`.
  - Box 62513802 (CUDA, CPU-worker bound): skips 816 h `en_broken` GigaSpeech 2 + 172 h OCR rows
    pre-audio, skips `tts_bw_hz` everywhere, vectorizes `bandwidth_hz` (3–4×), offloads HNR to GPU,
    and halves IPC traffic.

## Results

Partial-measure gate run (2026-11-29, after audit fixes; see `docs/data_50k_quality_cut.md`):
- VI→EN: **12,512 h** kept (8,394 h unmeasured) → expected **~11,500–12,000 h** final.
- EN→VI: **7,858 h** kept (4,065 h unmeasured) → expected **~7,800 h** final (up from ~5,500 h).

## State

The audio pass runs on the Mac now; the box is generating data (user, 2026-11-29) and holds
nothing of the curation (`/workspace/curate` deleted; its logs, profiles and `curation-v2.parquet`
are in `/Volumes/data/datasets/curation/box-62513802/`).

- `measures/` holds every measure taken so far, the box's and the Mac's (checksums matched):
  `en_speech` 1,187 shards, `pho` 109, `vivoice` 442; 2,026,803 rows. `curation.parquet` (md5
  `d3d393db13c55069b970408ae79a9c4a`) is the table the pass reads, gated by `928aa5e`.
- None of it is on the Hub: `/Volumes/data/datasets/curation/` (`rows.parquet`,
  `curation.parquet`, `measures/`) is the only copy.
- Left to measure (rows not dropped both ways pre-audio and not in `measures/`):

  | Corpus | Rows | Speech embedded | Mac time at 56 PhoAudiobook rows/s |
  |---|---:|---:|---:|
  | Libriheavy | 1,465,958 | 8,260 h | ~6.6 h |
  | GigaSpeech 2 | 3,585,278 | 12,908 h (3,761 h of it the halves) | ~12 h |
  | PhoAudiobook | 151,646 | 946 h | ~0.8 h |
  | viVoice, Common Voice | 3,256 | – | minutes |

  Speech is 0.9 of each clip's duration (an assumption) with the 2.0 s bucket padding (Libriheavy
  +10%, GigaSpeech 2 +28%: its clips are short, median 2.8 s), at the measured ~1,370 s of padded
  audio a second. GigaSpeech 2 downloads 211 GB (228 shards of 0.92 GB, both parts).
- The Mac's earlier pass (the code before `928aa5e`) reached 17 GB with swap full and was stopped.
  The new code's main process holds up to three `CHUNK` (2,048-row) chunks of `int16` speech (~1.5
  GB each on Libriheavy) and `AHEAD` (4) shards being read, each twice (Arrow and Python bytes).
- Speed levers not yet tried, estimated from the numbers above; profile each on a few shards
  before the full run ([CONTEXT](../../CONTEXT.md)):
  - finer length buckets for short clips (GigaSpeech 2's padding 28% → ~6%: ~2.3 h);
  - BatchNorm folded into each convolution (eval mode, the same function; ~36 of ~70 passes over
    the large activations gone: maybe 10–20%);
  - GigaSpeech 2's whole-recording embedding from its halves' pooled statistics, instead of
    embedding the whole recording besides its halves (29% of its audio, ~3 h), checked first against the voice gate on ~2,000 rows, since each
    half normalizes its own filterbank mean;
  - the trunk on the Neural Engine (Core ML, `inference/tools/coreml.py`) beside the GPU: untested.
- After the pass: `gate` with `--measures`, the final hours here and in
  `docs/data_50k_quality_cut.md`, then `curation.parquet` to the Hub.
- Open for the user: whether VieNeu targets get the 10.5 kHz band gate back ([Audio](#audio)
  says why they don't; VieNeu's dull band argued for it).

## Running

```bash
python -m training.finetune.curate read --dir /Volumes/data/datasets/curation          # ~40 min, Mac
python -m training.finetune.curate patch-broken --dir /Volumes/data/datasets/curation  # ~30-90 s
python -m training.finetune.curate_audio --root <measures> --curation <dir>/curation.parquet  # see below
python -m training.finetune.curate gate --dir /Volumes/data/datasets/curation \
  --measures /Volumes/data/datasets/curation/measures                                  # ~1-2 min
```

- `read` needs `HF_TOKEN_AN` (the tranche repo is gated); `patch-broken` adds/refreshes `broken`
  (`en_broken`) onto an existing `rows.parquet` without re-reading the rest.
- `gate` without `--measures` (or with an empty measures directory) applies pre-audio gates only.
- Files: `/Volumes/data/datasets/curation/` holds `rows.parquet` (490 MB), `curation.parquet`
  (54 MB), `measures/<corpus>/<shard>.parquet` and logs.
- The audio pass on the Mac, from the main checkout (`code/`), overnight only (the user games on
  the Mac), stopped by its PID and its workers' (`pgrep -P`), never `pkill -f`:

  ```bash
  unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
  export HF_HUB_DISABLE_XET=1; set -a; . ./.env; set +a   # HF_TOKEN_AN; never print it
  nice -n 19 caffeinate -i -s /opt/homebrew/Caskroom/miniconda/base/bin/python \
    -m training.finetune.curate_audio --device mps --workers 8 \
    --root /Volumes/data/datasets/curation/measures \
    --curation /Volumes/data/datasets/curation/curation.parquet \
    --corpora en_speech pho vivoice giga >> /Volumes/data/datasets/curation/audio-mac.log 2>&1
  ```

  It plans for ~10 min (each shard's ids from the Hub), then logs a line a shard. A rerun measures
  only the rows `measures/` lacks; delete any `measures/*/*.tmp` a stop left first.
