# Curation

Read when touching `training/finetune/curate.py`, `curate_audio.py`, `training/audio/bandwidth.py`,
a run's `--curation` (`rows.load_rows`) or `training/hub.py`'s `read_columns`: which rows of the
current training data each direction leaves out, by the user's 50k data-quality plan, and the
measures behind it.
Back to [CONTEXT.md](../../CONTEXT.md) · [Decision](#decision) · [Gates](#gates) · [Audio](#audio) ·
[Results](#results) · [Running](#running)

## Decision

- The user asked for a smaller, cleaner training set following the plan, the cut left to the agent
  (2026-11-28), and allowed dropping the 10.5 kHz target band "if too little data".
- A curation leaves rows out at training time, per direction (`--curation` on `train.py`,
  `grpo.py`, `grpo_profile.py`; `rows.curated_out`): caches are never rewritten
  ([sft-data-caches](sft-data-caches.md)), the noisy copies keep the clean caches' ids
  ([noisy-source](noisy-source.md)), and a gate's threshold changes with one `gate` run (~1 min).
  Validation rows are not curated.
- Asymmetric, as the plan says: noisy, 16 kHz or reverberant recordings stay as sources; a
  target must be full band (10.5-12 kHz), clear (high HNR) and its speaker's voice. So GigaSpeech
  2 (noisy) and PhoAudiobook (16 kHz) are VI→EN only, as the plan keeps dirty real Vietnamese. The
  plan's other parts (gating new TTS at generation, mixing TTS engines, a wider noise bank, 16 kHz
  English for EN→VI) are for the data still to be made.

## Gates

`curate.py gate` gives each row, per direction, the first gate that leaves it out, in this order
(each on the rows the gates before it kept; "earlier" is id order). The duplicate key keeps letters
of every script: Arrow's `\w` is ASCII's, and had read "mẹ ơi" and "mè ơi" as one sentence.

| Gate | Leaves out | Why |
|---|---|---|
| no clip | a GigaSpeech 2 row whose English was never voiced (168,773 rows, 256 h) | in no cache |
| markup | a Libriheavy row whose English holds `[193]` page numbers, `_italic_` marks or asterisks | read aloud as nothing, written as text |
| transcript | a GigaSpeech 2 row whose ASR CER against its transcript is over 0.10 | 0.10-0.15 held a wrong number in 5 of 20 ([tranche-cache](tranche-cache.md#gates)) |
| long | a row whose longer clip is over 17 s | the plan's 15-17 s ceiling, at its top |
| overlap | a Libriheavy row sharing a 6-word run with an earlier kept row of its recording | segments of one recording overlap ([en-speech-corpus](en-speech-corpus.md#quality-filters)) |
| two speakers | a viVoice or GigaSpeech 2 row whose recording's halves score under 0.40 | the TTS clones one voice for both ([Audio](#audio)) |
| voice | a row whose clone scores under 0.25 against its recording | a stranger's voice ([Audio](#audio)) |
| noisy target | en-vi: GigaSpeech 2 | YouTube and podcasts as recorded |
| narrow band | en-vi: PhoAudiobook | 16 kHz files: nothing above ~7.7 kHz |
| target band | the target clip under 10.5 kHz | Mimi codes to 12 kHz; a dull target teaches dull speech |
| target clarity | the target clip's HNR under 2.0 dB, or under a second of speech in it | noise, roughness, buzz ([Audio](#audio)); a click over silence |
| duplicate | a transcript its speaker already said in an earlier row every gate above keeps (GigaSpeech 2, which has no speaker: any row) | repeats and re-uploads; the copy kept is a trainable one; one Common Voice prompt read by many speakers stays |
| speaker | a reader's or channel's rows past its first 15 h, of those every gate above keeps | one voice should not dominate |

The target is the English recording or the tranche's VoxCPM2 English into English, the tranche's
Vietnamese recording or the EN-VI dataset's VieNeu Vietnamese into Vietnamese.

## Audio

`curate_audio.py` measures every row the text gates keep (7.7M of 8.78M), each clip decoded as
the cache build decodes it (`audio/decode.py`, Opus throughout):

- Bandwidth (`audio/bandwidth.py`, `bandwidth_hz`): HiFiTTS-2's estimate (highest frequency within
  50 dB of the Welch peak) after soxr's resample to Mimi's 24 kHz. The English corpus was filtered
  by the same estimate at the files' own rates; on a viVoice shard both put every recording and
  99.6% of the VoxCPM2 clips on the same side of 10.5 kHz, and this one reads at most ~11.5 kHz.
  The tranche's YODAS2 ingest stores the same measure (the gen-40k session, 2026-11-29).
- `speaker_sim` and `halves_sim`: WeSpeaker ResNet34-LM cosines (`voice_scores.embeddings`, the
  clips trimmed to 0.04 s multiples and batched by length, the ResNet in float16). Against each clip
  whole: cosine ≥ 0.953 (Common Voice's short clips), 0.990 at the 1st percentile; float16 vs
  float32 rounded to 1.0000. Halves only for viVoice and GigaSpeech 2: audiobooks and Common
  Voice have one reader a recording.
- HNR of both clips (`voice_scores.hnr_db`); none for a GigaSpeech 2 recording, never a target.
- Calibration, 300 rows each: a recording against its own clone scored 0.24 / 0.30 / 0.49 at the
  1st / 5th / 50th percentile for VieNeu (Common Voice), 0.56 / 0.62 / 0.73 for VoxCPM2 (viVoice);
  against another row's clone 0.17 / 0.35 at the 95th / 99th (VieNeu). Halves of one viVoice clip
  0.49 / 0.57 / 0.74 (1st / 5th / 50th); halves of two channels' clips 0.36 / 0.42 / 0.50 (90th /
  95th / 99th).
- Thresholds: halves under 0.40 (two channels' clips 0.42 at the 95th percentile, one clip's
  0.49 at the 1st), clone under 0.25 (a stranger's level), HNR under 2.0 dB (Libriheavy's 5th
  percentile, 2.1, over 1M rows; Common Voice has 8% under it, viVoice's recordings 0.01%, the models' own
  speech scores 4-7 dB, [slices-runs](slices-runs.md)). UTMOS and DNSMOS, which the plan also
  names, were not run: another model over 7M rows.
- VieNeu's Vietnamese is dull: its energy above 10 kHz is ~4e-5 of the whole
  ([vi-tts](vi-tts.md)), so 43% of Common Voice's VieNeu clips and 26% of Libriheavy's read under
  10.5 kHz. The line still holds for it, since no cliff means duller throughout: at 6 and 8 kHz the
  clips over it sat 38-39 and 41-43 dB under their peak, those at 9.5-10.5 kHz 44-48 and 49, at
  8-9.5 kHz 48-54 and 51-54, under 8 kHz 50-58 and 62-65 (real English 34-35 and 35-37). The
  user allowed dropping the line "if too little data"; EN→VI keeps ~2/3 of the first two-way run's
  ~8,500 h ([two-way](two-way.md#two-way-run)), so it stays.
- viVoice's own recordings read under 10.5 kHz in 25% of rows: they leave EN→VI, not VI→EN.
- VoxCPM2 copies its reference's band: a third of its English clones of PhoAudiobook (16 kHz)
  read under 10.5 kHz, 4.3% of viVoice's, so target band leaves VI→EN rows out too.
- Speed: the workers' CPU bounds the pass on box 62513802, whose 19.2-CPU quota it shares with
  the gen-40k ingest: 17 workers took ~8 CPUs, ~65 rows/s on Libriheavy, ~97 once `hnr_db` ran in
  float32, and slowed the ingest by ~70% ([tranche-box](tranche-box.md#operating)), so the rest ran
  with 8. At equal priority the process feeding the GPU had waited on its 17
  workers and embedded 3.5x slower (a batch's launch ~28 ms against ~20); small Common Voice
  shards had left the GPU idle until one chunk stream ran across shards. On the box's i5-14600K
  the ResNet on the CPU is useless (under 1 s of audio a second a core).
- On MPS, `embeddings` pads each batch's count to a power of two: MPS compiles and keeps a graph
  per input shape, and unpadded the Mac's viVoice shards slowed from 37 s to 106 s in 12 shards
  as the process grew to 9 GB. Padded, ~40 s a shard, steady, cosine to the CPU's 1.0000.

## Results

## Running

```bash
python -m training.finetune.curate read --dir /Volumes/data/datasets/curation   # ~40 min, Mac
python -m training.finetune.curate_audio --root <measures> --curation <dir>/curation.parquet  # box
python -m training.finetune.curate gate --dir /Volumes/data/datasets/curation \
  --measures /Volumes/data/datasets/curation/measures                            # ~1-2 min
```

- `read` needs `HF_TOKEN_AN` (the tranche repo is gated); it reads only each shard's text and
  length columns, as byte ranges from the CDN (`hub.read_columns`: 231 KB of a 205 MB Common Voice
  shard, where `HfFileSystem` read ~18 MB and fsspec's planner fetched the whole file).
- `gate` without `--measures` applies the text gates and the corpus rules only; a row the audio
  pass has not measured meets no audio gate, and the report's last line counts those hours.
- The audio pass measures the rows the text gates keep (`TEXT_GATES`) that its root lacks: a rerun
  resumes, and after a gate changes it measures the rows newly kept, a shard's into
  `<shard>.<n>.parquet` (planning reads each measured shard's id column: ~7 min for ~500 on the
  box). A clip the cache builds would reject (`decode.Rejected`) gives its row null measures, so
  it is not tried again and its target fails clarity: no cache holds it.
- Files: `/Volumes/data/datasets/curation/` holds `rows.parquet` (text and lengths, 490 MB),
  `curation.parquet` (54 MB), `measures/<corpus>/<shard>.parquet` and the logs.
