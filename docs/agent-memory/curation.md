# Curation

Read when touching `training/curation/curate.py`, `curate_audio.py`, `curate_mac.sh`, `speaker_ane.py`,
`training/core/audio/bandwidth.py`, a run's `--curation` (`rows.load_rows`) or `training/core/hub.py`'s `read_columns`: which
rows of the current training data each direction leaves out, by the 40k data-quality plan (Tier 1, and the decay's
Tier 2), and the measures behind it.
Back to [CONTEXT.md](../../CONTEXT.md) · [Decision](#decision) · [The 40k caches](#the-40k-caches) · [Gates](#gates) · [Audio](#audio) ·
[Tier 2](#tier-2) · [Results](#results) · [State](#state) · [Running](#running)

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

## The 40k caches

The 40k run's caches (yodas 0000–0079, yodas_more, yodas2, vietspeech, yodas_en; [data-40k](data-40k.md)) hold every
voiced row both ways, the TTS's flagged ones too ([tranche-cache](tranche-cache.md#gates)), and a row the curation does
not name trains. `curate.py read-40k` reads their voiced rows (the only ones a cache can hold) and `gate` gives them the
plan's Tier 1 ([01](../upstream_3b_plan/01_data_and_curation.md) section 6) on what their caches keep for it
(`curate_40k`), beside the first data's gates, into one curation, `curation-40k.parquet` ([State](#state)):

- `clean`, both ways: the pilot's tars 0000–0022 were voiced and cached before `clean.py`, so their curation leaves
  out its drops (`<source>/clean/`); the other shards' drops were never voiced.
- `broken`, in the direction whose target is the TTS: `en_broken` in `vi-en` of a Vietnamese source, `vi_broken` in
  `en-vi` of yodas_en. The proper-noun fallback keeps an English one at normal pace (`filters.normal_pace`) whose CER is
  at most 0.10 (`FALLBACK_CER`) on the Whisper-normalized `text_en` and `en_asr` the check's WER compares
  (`filters.english_compared`): 74,372 rows, 143.3 h by `en_duration_s`, of the 713,591 rows and 1,519 h broken in the
  English sources (yodas from 0023), the very rows the rescoring kept ([data-40k](data-40k.md#state)); 1,975 of them
  then leave on `Vietnamese letters` (by a sample of 8, Vietnamese names the TTS read and the ASR wrote in Vietnamese,
  as "Quách Văn Phải" for "Quach Van Phai"). The plan's added WER ≤ 0.25 would keep 104 h: the rows it leaves out are
  short lines where one name puts the WER over it, and they read as well as the rest by sample (~10 of 12 each a name
  or a misheard first word, as "Linh Lan" heard "Ling Lang"); from CER 0.10 about half are real defects. Vietnamese
  has no fallback: its check is already a CER (over 0.15, `voice.BROKEN`), so a broken clip at normal pace is over
  0.15, and no note gives it another rule.
- `Vietnamese letters`, in `vi-en`: an `en_asr` with Vietnamese letters `text_en` lacks (a lead-in the TTS spoke in
  Vietnamese, or a name; the cache build's rule before 2026-12-08).
- The same rows' real clips stay fit as repeat-row targets and pairs: the other direction meets `clean` only. No
  other Tier 1 gate is applied to them: no audio gate (voice match, HNR, target band, two speakers; only a sample is
  measured, for [Tier 2](#tier-2)), no duplicate or speaker cap but the cleaning's.
- Which rows train is the run's folders: `--cache-dir` `yodas`, `yodas_more`, `yodas2`, `vietspeech` (`vi-en`, real
  VI → TTS EN) and `en-vi/yodas_en` (`en-vi`, real EN → TTS VI). Their pairs, `en-vi/yodas`, `en-vi/yodas_more`,
  `en-vi/yodas2`, `en-vi/vietspeech` and `yodas_en`, go in `--pair-cache-dir`, read for their text only, so no TTS
  clip is heard (a row's direction is its shard's, `rows.load_rows`). A `--repeat-cache-dir` folder repeats its real
  targets under the curation's gates of its own direction; VietSpeech's 16 kHz clips (Vietnamese input only) meet no
  band gate here, so `en-vi/vietspeech` is no repeat folder.

Built 2026-12-09 ([State](#state)). Rows and hours of the recording (the Vietnamese clip, yodas_en's English), of the
voiced rows: each gate's in the direction it leaves (`clean` both), and what each direction keeps:

| Source | Voiced | `clean` | `broken` | `Vietnamese letters` | Kept `vi-en` | Kept `en-vi` |
|---|---:|---:|---:|---:|---:|---:|
| yodas 0000–0022 | 264,664 (1,012 h) | 102,226 (389 h) | 12,082 (44 h) | 1,974 (8 h) | 148,382 (571 h) | 162,438 (623 h) |
| yodas 0023–0079 | 955,668 (2,296 h) | | 163,036 (338 h) | 7,356 (20 h) | 785,276 (1,938 h) | all |
| yodas_more | 395,704 (932 h) | | 88,129 (190 h) | 2,090 (6 h) | 305,485 (736 h) | all |
| yodas2 | 1,692,851 (4,132 h) | | 239,939 (471 h) | 17,008 (47 h) | 1,435,904 (3,614 h) | all |
| vietspeech | 808,457 (915 h) | | 148,115 (141 h) | 4,251 (6 h) | 656,091 (768 h) | all |
| yodas_en | 6,215,125 (15,117 h) | | 265,491 (516 h, `en-vi`) | | all | 5,949,634 (14,602 h) |

- The trained directions keep 3,331,138 rows, 7,627 h of Vietnamese `vi-en`, and 5,949,634 rows, 14,602 h of English
  `en-vi`, less what the build's own gates dropped from the caches (alignment, timing, frame cap, FLEURS: 0.3–8%,
  [data-40k](data-40k.md#state)): a row missing from a cache is not trained whatever its gate.
- The pilot's `clean` (389 h, mostly synthetic voices) is the only gate here that takes rows from its caches: its build
  dropped the TTS-flagged rows itself, so its `broken` and `Vietnamese letters` rows were never cached, and the few
  broken ones the fallback keeps are not in them either.

## Gates

`curate.py gate` gives each row, per direction, the first gate that leaves it out, in this order
(each on the rows the gates before it kept; "earlier" is id order). The duplicate key keeps letters
of every script: Arrow's `\w` is ASCII's, and had read "mẹ ơi" and "mè ơi" as one sentence.

| Gate | Leaves out | Why |
|---|---|---|
| no clip | a tranche row whose English was never voiced (256 h) | in no cache |
| clean | a 40k row the cleaning dropped (`<source>/clean/`), both ways: the pilot's yodas 0000–0022 (389 h) | cached before `clean.py` ([The 40k caches](#the-40k-caches)) |
| broken | a tranche row whose English TTS failed the ASR check (`en_broken`, 830 h: 816 h GigaSpeech 2); a 40k row's TTS flag in its target's direction, but the proper-noun fallback | in no cache; must leave before duplicate/speaker |
| Vietnamese letters | `vi-en`: a 40k row whose `en_asr` has Vietnamese letters `text_en` lacks (86 h) | a lead-in the TTS spoke in Vietnamese, or a name |
| ocr | a Libriheavy row matching `manifest.OCR_MARK` (172 h) | dropped by loader; must leave before overlap/speaker |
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
as the cache build decodes it (`core/audio/decode.py`). A 40k source's rows serve [Tier 2](#tier-2) alone, so it skips
those Tier 2 cannot keep in the direction they train (Tier 1 leaves them out there, or their CER is over Tier 2's),
and measures a sample of shards (`--shards CORPUS=N`, spread evenly; the voiced part is `vi_audio` for yodas_en):

- Bandwidth (`core/audio/bandwidth.py`, `bandwidth_hz`): HiFiTTS-2's estimate (highest frequency within
  50 dB of the Welch peak) at Mimi's 24 kHz, vectorized with `scipy.fft.rfft` (3–4× faster than
  `scipy.signal.welch`, 0 Hz max diff on 24/48 kHz real speech). Measured only for real recordings
  (VietSpeech's 16 kHz too, so Tier 2's band gate keeps it out of `en-vi`); skipped on `giga`, `pho`
  (`NEVER_TARGET = set(NOT_TARGETS)`) and all TTS clips (`tts_bw_hz` is null).
  - Why TTS is not gated on 10.5 kHz: VieNeu's natural energy above 10 kHz is ~4e-5
    ([vi-tts](vi-tts.md)). On 1.54M measured `en_speech` rows, VieNeu clips under 10.5 kHz had
    higher HNR (6.30 vs 5.89 dB), 3× fewer `<2 dB` clips (0.40% vs 1.23%), identical `speaker_sim`
    (0.551 vs 0.549), and dropped 1% (p10) to 65% (p90) per Libriheavy speaker (103 speakers >70%
    dropped) — purging clean deep/male voices.
- `speaker_sim` and `halves_sim`: WeSpeaker ResNet34-LM cosines (`voice_scores.pooled_stats`, then
  `head`): clips right-padded to length buckets (`EMBED_BUCKETS_S`: 1 s steps to 6 s, then 2 s), masked
  frame-mean and float32 masked TSTP; on MPS a float16 trunk with every BatchNorm folded into its
  convolution (+14%, max diff 4e-7). Min cosine 0.994, median 0.9992 against each clip alone in
  float32. Halves only for `HALVES`, the YouTube and podcast corpora: `vivoice`, `giga` and the 40k's yodas sources.
  - Short clips read as two voices: under 0.40 on the 40k sources' kept rows (2,000 a source of yodas, yodas2,
    yodas_more, yodas_en; 2026-12-01, `/Volumes/data/hibiki-zero-evals/mac/pre-voicing-2026-12-01/halves*.py`):
    31–42% of rows up to 4 s, 13–20% at 4–6 s, 6–12% at 6–8 s, 2–7% past 8 s (5–8% of hours in all; yodas_more
    most). One voice by construction: Common Voice's readers (cv27-00029, 3,000 clips) 3.0% at 4–6 s and under 1%
    from 6 s, VieNeu's clones of them 15.8% up to 4 s and 5.2% at 4–6 s. So Tier 2's gate takes recordings of 6 s
    or more only.
  - Mac (`--ane`): ~72% of each chunk's audio runs on the Neural Engine (`speaker_ane.py`) beside MPS,
    in fixed-shape float16 Core ML programs, one per bucket (with enumerated shapes Core ML left the
    ResNet off the Neural Engine: ~520 s of audio/s, slower than the CPU alone; fixed shapes ~2,850),
    batches of 8 submitted 8 at a time, in a process of its own. Each program keeps its last inputs
    alive until its next call: Core ML reads an input's memory after predict returns, and freed
    inputs segfaulted at a later predict. Cosine to MPS >= 0.99997.
  - A HALVES row whose halves both have a second of speech gets its whole recording's statistics
    combined from its halves' (`voice_scores.combine`: exact over the output steps; each half keeps
    its own filterbank mean), not a third pass over the same audio. Against a pass over the whole
    recording (2026-11-29): `speaker_sim` |diff| median 0.0075, p99 0.047 on 4,000 GigaSpeech 2
    rows, 1 voice-gate flip (of 10 under 0.25); viVoice median 0.0063, none. 1.34-1.42x on those
    corpora.
- HNR (`core/audio/hnr.py`'s `hnr_db`, `voice_scores.hnr_db_batch`): exact power-of-two 1024-point FFT (`640 + 266 = 906
  <= 1024`, max diff 8e-6 dB vs 1280). Offloaded to GPU (`hnr_db_batch`) on CUDA so CPU workers on
  box 62513802 only decode/resample/speech-cut; run in CPU workers on MPS so Mac GPU stays
  dedicated to ResNet34. Skipped for `giga` and `pho` real recordings (`NEVER_TARGET`).
- IPC: workers send `int16` PCM slices to the main process (half the pickle/pipe size of float32).
- Speed on the Mac (2026-11-29, end to end, `nice -n 10`, 10 workers, `--ane`): PhoAudiobook 8.3 s a
  shard (~155 rows/s; 45 s on the code before `928aa5e`, 22.5 s after it at `nice -n 19` on MPS),
  Libriheavy ~100-115 rows/s, GigaSpeech 2 ~67 s a shard (~210 rows/s), the embedding the bound on
  each; peak RSS 7-10 GB. `nice -n 19` (and ~15 up) puts the job on the efficiency cores: 10 workers
  measured 108 rows/s there against 402 at `nice -n 10` (379 at 5, 109 at 15), so `nice -n 10`, which
  still yields to the foreground. Parity with the measures taken before (13,000 PhoAudiobook,
  Libriheavy and viVoice rows): bandwidth and HNR identical, `speaker_sim` |diff| median
  0.002-0.007; 1 voice-gate flip in 11,458 Libriheavy rows, 2 two-speaker flips in 3,031 viVoice.
- Box 62513802 (CUDA, CPU-worker bound): skips 816 h `en_broken` GigaSpeech 2 + 172 h OCR rows pre-audio, skips
  `tts_bw_hz` everywhere, vectorizes `bandwidth_hz` (3-4x), offloads HNR to GPU, and halves IPC traffic.
- Synthetic voices: every viVoice row and the new sources' are scored (`<source>/synth/<shard>.parquet`,
  `synth_score` under `filters.SYNTH_BELOW` is synthetic; [data-40k](data-40k.md#cleanup)). viVoice: 20.9% of its rows
  (56,277), [Tier 2](#tier-2)'s `synthetic` gate, no Tier 1 gate; the new sources' flagged rows are dropped before
  translation.

## Tier 2

`curate.py anneal` writes `curation_anneal.parquet`, the plan's Tier 2 ([01](../upstream_3b_plan/01_data_and_curation.md)
section 6) for the WSD decay ([02](../upstream_3b_plan/02_sft_recipe.md) section 5), which runs on the 40k data and
passes it instead of `curation-40k.parquet`: the same rows, columns and Tier 1 gates, then per direction on the rows
Tier 1 keeps (names appended to `GATES`, so old codes keep their meaning). A direction's rows whose recording is its
target are its repeat rows' (`rows.repeat_rows`): they meet every gate but the quota. `curate.py decay` widens it for
a decay that starts early ([decay-data](decay-data.md)).

| Gate | Leaves out | Why |
|---|---|---|
| synthetic | viVoice rows its synth parts flag, both ways (56,277 of 269,350) | the plan's zero synthetic rows; the 40k sources' left before translation; GigaSpeech 2, PhoAudiobook and en_speech are not scored |
| unmeasured | a row with no audio measures | Tier 2 is measured rows only: the 40k sources are measured in a sample |
| anneal transcript | the recording's transcript CER over 0.10 (English) or 0.15 (Vietnamese); a null CER (en_speech) meets none | the plan's |
| anneal two speakers | a recording of 6 s or more whose halves score under 0.40 | Tier 1's at any length for viVoice and GigaSpeech 2; under 6 s one voice reads as two too often ([Audio](#audio)) |
| anneal voice | `speaker_sim` under 0.45, 0.02 less a second under 8 s (or under a second of speech) | the plan's 0.45; short clips score lower, and 0.45 left out 69% of yodas_en's 2–3 s rows ([short-turns](short-turns.md)) |
| anneal band | a real target under 10.5 kHz | Tier 1's rule, on the 40k sources' real clips as repeat targets (and VietSpeech's 16 kHz in `en-vi`) |
| anneal clarity | the target clip's HNR under 4.0 dB (the TTS's or the recording's, as `curate` picks), or under a second of speech | the plan's |
| quota | a real-in row (the recording its source) past its corpus group's hours (`QUOTA_H`), in its id's blake2b order; yodas_en's under 5 s past 250 h (`SHORT_QUOTA_H`) | each direction ~2,500 h; no ranking by quality, which would favour some voices; short turns ~10% of `en-vi` ([short-turns](short-turns.md)) |

- Quotas, real-in hours: `vi-en` 1,100 yodas+yodas_more+yodas2 and 525 GigaSpeech 2 (spontaneous YouTube and podcasts,
  65%), 300 PhoAudiobook and 200 viVoice (read and narrated, 20%), 375 VietSpeech (15%: single sentences, p50 3.7 s,
  `vi-en`'s shortest clips); `en-vi` 1,250 yodas_en (spontaneous, 50%), 950 Libriheavy and 300 Common Voice (read;
  Common Voice's many speakers and accents at 300 h, not its ~10% of the read hours). The epoch before the decay trained
  mostly on yodas_en's spontaneous English (14,602 h): an all-read `en-vi` decay would regress it unseen, the
  validation sets being read speech, so Tier 2 needs the 40k sources' measured sample.
- Not in it: `mt_qe` (not scored), English under 2 s (none cut: [short-turns](short-turns.md)), a 40k speaker cap beyond the cleaning's 2 h a video (the
  hash thins channels evenly), a yodas row out of `vi-en` (broken TTS) as `en-vi` repeat target (the pass skips it).
- The sample (`--shards`: the i·L/N-th of a source's L shards) is sized by Tier 2's CER (it keeps 84% of yodas_en's
  Tier 1 hours, 86% yodas, 74% yodas2, 70% yodas_more, 97% VietSpeech) and a check (2026-12-10, MPS): YODAS2
  vi100-00000438, 998 rows: `speaker_sim` p10/50/90 0.45/0.62/0.71, VieNeu English HNR p50 6.5 dB, 91% of the hours
  pass `vi-en`; yodas_en, 1,200 rows of 0100 and of 0213: `speaker_sim` p50 0.51 and 0.49 (VieNeu's Vietnamese of
  English voices), 65% and 62% pass `en-vi`. Scripts, logs, measures: `/Volumes/data/hibiki-zero-evals/mac/tier2-2026-12-10/`.

  | Source | Shards | Rows measured | Hours | Passed (expected) / kept | Embedding, est. | Download |
  |---|---:|---:|---:|---:|---:|---:|
  | yodas_en | 66 of 335 | 965,931 | 2,393 | 1,548 (~1,480) / 1,250 | 3.5 h | 102 GB |
  | yodas2 | 380 of 1,437 | 291,896 | 728 | 634 (~620) / 571 | 1.1 h | 41 GB |
  | yodas | 20 of 80 | 193,436 | 538 | 460 (~460) / 415 | 0.8 h | 35 GB |
  | yodas_more | 22 of 80 | 62,285 | 153 | 127 (~130) / 114 | 0.2 h | 20 GB |
  | vietspeech | 18 of 27 | 424,999 | 500 | 400 (~425) / 375 | 0.8 h | 24 GB |

  Estimated ~6.6 h of embedding; the pass took 4.2 h (2026-12-10 17:08–21:22 at `2b97f1f9`, yodas_en 2.2 h, no pause).
- Built 2026-12-11 (`anneal` at `a4a28160`, ~150 s, 8.1 GB peak) on Tier 1 gated again with every measure, in
  `/Volumes/data/datasets/curation/tier2-short/` (the Hub's `curation-40k.parquet` stays the epoch's: `box.py prepare`
  fetches `curation/` at each segment): every quota met, 2,500 h each way (`vi-en` 1,323,687 rows, `en-vi` 1,048,122),
  repeat targets 5,197 h `vi-en`, 806 h `en-vi`; logs: `/Volumes/data/hibiki-zero-evals/mac/tier2-short-2026-12-11/`.
  On the Hub's `curation/`: `curation_anneal.parquet` (sha256 `cc0864ce`), its inputs `rows-40k.parquet`, `measures.tar` (`117106a0`).

## Results

Final gate run (2026-11-30, every row measured): VI→EN **12,096 h** kept, EN→VI **7,843 h**
(tables in [01_data_and_curation.md](../upstream_3b_plan/01_data_and_curation.md#3-existing-data-curation-curationparquet--done); the partial run of 2026-11-29 had 12,512 h and 7,858 h).

## State

- The 40k caches' curation (2026-12-09, [The 40k caches](#the-40k-caches)): in `/Volumes/data/datasets/curation/`,
  `rows-40k.parquet` (501 MB, 10,332,469 voiced rows, as many as each source's voicing) and `curation-40k.parquet`
  (119 MB, sha256 `63455ab9d55504c4e6eb8be2e44856f7b62c9cde26c7d4c1b49527c0a9219738`, 19,110,833 rows: the first
  data's 8,778,364, every column and gate equal to `curation.parquet`'s, then the 40k rows; its gates' dictionary
  gained `clean` and `Vietnamese letters`), with `read-40k.log` and `gate-40k.log`. On the Hub at
  `curation/curation-40k.parquet`, commit `83cc8f7`, checked by sha256. Ids are unique across the table, and
  `rows.curated_out` leaves out 3,597,484 rows `vi-en` and 6,352,953 `en-vi`. A run on the 40k caches passes it as
  `--curation`; one on the first data alone keeps the same rows with it.
- The first data's audio pass measured every row its pre-audio gates keep (2026-11-30).
  `/Volumes/data/datasets/curation/`: `rows.parquet`, `curation.parquet` (md5
  `1d20a6910421749fbfed1095da7d9776`, 8,778,364 rows, gated at `2b6b70d`), `measures/` (`en_speech`
  2,937 files, `vivoice` 796, `pho` 333, `giga` 228; 7,232,941 rows), the logs, and the box's in
  `box-62513802/`. The box holds nothing of it.
- On the Hub, beside the caches: `huybik/hibiki-zero-vi-full-sft` (dataset), `curation/`: `curation.parquet`,
  `rows.parquet` and `measures.tar` (the `measures/` tree), commit `553679a`, checked by sha256.
- The first data's pass (`curate_mac.sh`, 10 workers): ~216 rows/s on GigaSpeech 2 (embedding 97-99% of the time),
  ~75 rows/s on Libriheavy with viVoice revisits.
- A rerun measures only wanted rows `measures/` lacks, reading no shard without one: a revisit (rows a changed gate now keeps in a measured shard) goes
  into `<shard>.<n>.parquet`. It downloads its whole shard's audio and embeds little, so `interleave` spreads revisits
  among the new shards, whose embedding hides their downloads (109 PhoAudiobook revisits in a row waited 363 s).
- Downloads: a shard read for its audio comes whole in one curl stream into memory (`hub.read_file`), not by column
  ranges (`read_columns`, ~11 MB/s a stream: the Libriheavy stretch waited on the Hub 42% of the time). The Mac's line
  gives one stream ~31 MB/s and parallel ranges less (8: 23 MB/s), so more streams cannot pass ~30-45 MB/s; a new
  Libriheavy shard with a revisit beside it needs ~35 MB/s, GigaSpeech 2's ~14. Planning reads the measured shards'
  ids 64 at a time (16 took ~24 min). The pass reads through pyarrow's system memory pool: the default (mimalloc on
  macOS) kept what it freed (6 shard reads: 234 MB to 1.7 GB held, the system pool ~280 MB).
- Sizing a pass: speech is 0.9 of each clip's duration (an assumption), padded to its bucket (Libriheavy +10%,
  GigaSpeech 2 +28%: median 2.8 s), at the measured ~1,370 s of padded audio a second.
- Memory on the Mac (2026-11-30, Libriheavy, flat over 10 min): the main process ~9 GB at 640 s MPS batches (5.2 GB
  of it MPS cache), 10 workers ~4.6 GB, ~9 GB wired (MPS, Neural Engine); at `voice_scores.BATCH_S` 320 and 6 workers
  ~7 + ~2.7 GB and ~7 GB wired at the same rows/s. Workers measure ~300 rows/s at 10, the embedding takes ~120. The
  footprints hid most of it: macOS's malloc keeps freed blocks of its medium zone (32 KB-8 MB: rows' audio bytes, the
  workers' int16 clips) and its large cache resident outside every footprint, compressed under pressure rather than
  dropped: killing a 6-minute pass freed 28.4 GB against 10.4 GB of footprints, with `MallocMediumZone=0
  MallocLargeCache=0` 5.3 GB against 5.7 GB at ~111 rows/s against ~127. Bounded per process (~3 GB after 24 shard
  parses and after 72), it adds up over 8-12 processes; the downloads, the MPS embedding and the Neural Engine each
  held memory flat alone. Before the fix the pass beside the user's Chrome sessions (~25-30 GB) swapped 81 GB and hung
  the Mac (2026-11-29). `curate_mac.sh` sets both malloc variables and pauses the pass under memory pressure; a worker
  then holds ~145 MB (was ~460), so it runs 10 (at 6 the workers were the bottleneck: ~70 rows/s on Libriheavy).
- Speed levers: all four the handover listed are in (finer buckets, BatchNorm folded, GigaSpeech 2's
  whole from its halves, the Neural Engine), and `nice -n 10`. Untried: channels-last on MPS.
- Open for the user: whether VieNeu targets get the 10.5 kHz band gate back ([Audio](#audio)
  says why they don't; VieNeu's dull band argued for it).

## Running

```bash
python -m training.curation.curate read --dir /Volumes/data/datasets/curation          # ~40 min, Mac
python -m training.curation.curate read-40k --dir /Volumes/data/datasets/curation      # ~20 min, Mac
python -m training.curation.curate patch-broken --dir /Volumes/data/datasets/curation  # ~30-90 s
python -m training.curation.curate_audio --root <measures> --curation <dir>/curation-40k.parquet  # see below
python -m training.curation.curate gate --dir /Volumes/data/datasets/curation \
  --measures /Volumes/data/datasets/curation/measures                                  # ~6 min
python -m training.curation.curate anneal --dir /Volumes/data/datasets/curation \
  --measures /Volumes/data/datasets/curation/measures                                  # ~3 min
```

- `read` and `read-40k` need `HF_TOKEN_AN` (the tranche repo is gated); `patch-broken` adds/refreshes `broken`
  (`en_broken`) onto an existing `rows.parquet` without re-reading the rest. `read-40k` reads 4–5 parts' columns a
  shard, 1,959 shards, 16 at a time.
- `gate` reads `rows.parquet` and `rows-40k.parquet` and writes `curation-40k.parquet`; `curation.parquet`, the first
  data's alone, is no longer written. On the Mac it took 344 s and 16.5 GB at its peak (2026-12-09, `nice -n 19`; the
  first data's gates alone ~130 s). Without `--measures` (or with an empty measures directory) it applies pre-audio gates only.
- `anneal` reads `curation-40k.parquet`, the measures and viVoice's synth parts (`HF_TOKEN_AN`): [Tier 2](#tier-2).
- Files: `/Volumes/data/datasets/curation/` holds `rows.parquet` (490 MB), `rows-40k.parquet` (501 MB),
  `curation.parquet` (54 MB), `curation-40k.parquet` (119 MB), `measures/<corpus>/<shard>.parquet` and logs.
- The audio pass on the Mac, from any checkout (it reads the main one's `.env`), its arguments `curate_audio`'s:
  `training/curation/curate_mac.sh` (10 workers, `nice -n 10`, `caffeinate`; the user gave the Mac the first data's
  whole pass, 2026-11-29; [Audio](#audio) says why not nice 19). It pauses the pass (SIGSTOP on its process tree) while
  `kern.memorystatus_vm_pressure_level` is critical and resumes it after 5 min below (not at warning, which the
  stopped pass's own compressed memory held), logging
  both. A pass that fails after measuring a shard starts again 5 min later (a network outage on
  2026-11-30 outlasted the Hub retries' 31 min and stopped it); one that fails before any stops it. Its PID is in `audio-mac.pid`; `kill` it to stop the pass, never `pkill -f`:

  ```bash
  nohup training/curation/curate_mac.sh --corpora yodas_en yodas2 yodas yodas_more vietspeech \
    --shards yodas_en=66 yodas2=380 yodas=20 yodas_more=22 vietspeech=18 > /dev/null 2>&1 &   # Tier 2's sample, ~7 h
  ```

  It plans for a minute or two (~10 min with many measured shards: their ids from the Hub), converts the Neural Engine programs
  into `weights/coreml/` the first time (~1 min), then logs a line a shard. A rerun measures only the
  rows `measures/` lacks; delete any `measures/*/*.tmp` a stop left first.
