# The 40k-hour generation

Read when generating new real-speech rows toward the ~40k-hour dataset on the box, either direction: which corpora,
how much of each, the stages and their order, what each stage stores for the plan's gates, and the run's state.
Back to [CONTEXT.md](../../CONTEXT.md) · [Goal](#goal) · [Sources](#sources) · [YODAS2](#yodas2) · [Stages](#stages) ·
[State](#state) · [Synthetic voices](#synthetic-voices) · [Cleanup](#cleanup)

## Goal

- The user (2026-11-28): "aim for 40k total with balance mix of both", on the RTX 5090 box, by the fastest route it
  has, one step at a time (real speech → translation → voicing → cache), following
  [01_data_and_curation](../upstream_3b_plan/01_data_and_curation.md); the box's disk may be cleared of anything generation does
  not need. A separate session cleans the current data by the same plan (training-time row exclusion,
  `training/curation/curate.py`, [curation](curation.md)).
- So ~20k h of real English and ~20k h of real Vietnamese in all. The cleanup session's first estimate of what
  survives its gates: ~6–7k h of `en_speech`'s real English and ~5k h of the tranche's real Vietnamese for `vi-en`
  (1.5–2.5k h clean enough to be an `en-vi` target). New: ~13–14k h of real English, ~15k h of real Vietnamese.

## Sources

- **English: YODAS3's `data/en`** (`repo.SOURCES["yodas_en"]`; 2,045 tars, 17.5 TB, CC BY 3.0 like the Vietnamese),
  cut by the Vietnamese tars' own code (`yodas.py`) at 20 min a video: a sample of 24 tars held 54.9 h of caption
  runs a tar under that cap (36.8 h under 10 min, 101.6 h uncapped), so ~270 tars give ~13k h. Spontaneous YouTube
  speech of every genre, the plan's missing English (section 2), as `en-vi` source (real, noisy is fine) and, where
  clean, `vi-en` target.
  - Emilia-YODAS EN (`amphion/Emilia-Dataset`, ~1,362 tars, already cut, diarized and DNSMOS-filtered) is gated:
    neither huybik nor anquachdev has access (2026-11-28); the user would accept its terms on the Hub.
- **Vietnamese: YODAS3's tars 0023–0079**, at 60 min a video: 4,401 h of caption runs (2,859 under 20 min, 6,290
  uncapped), kept at CER ≤ 0.25 against the caption (`Source.max_cer`): 3,568 h kept (1,506,965 rows, 401 h
  under 5 s), not the ~4.7k projected from 0023–0024: 77 h a tar over 0023–0042, 52 over 0055–0075 (more music,
  more over the CER), and the last tars nearly captionless (0076 a third of a tar; 0077 and 0078, 1,199 videos,
  no caption words; 0079 one captioned video of 21), so nothing to check a transcript against. Then **YODAS2's**
  `vi` (`yodas2`, [below](#yodas2)): 4,689 h kept (vi100 2,244, vi101 2,111, vi000's uploaders' captions 330 of
  465 shards). Then **`yodas_more`**: YODAS3 vi's 80 tars again, outside the rows `yodas` kept
  (`yodas.untaken`), to 10 h a video (2,100 h of video past the pilot tars' 20 min, 2,862 h past 60 min in
  0023–0079, mostly livestreams): 3,197 h kept (1,379,572 rows). Then **VietSpeech** (`vietspeech`,
  `training/tranche/vietspeech.py`; single sentences, 16 kHz, so Vietnamese input only, [vi-corpora](vi-corpora.md)):
  1,121 h kept (1,002,685 rows, 98%; 669 h under 5 s). GigaSpeech 2, PhoAudiobook and viVoice are in the tranche
  whole; what open Vietnamese is left is small, short or of unclear terms ([vi-corpora](vi-corpora.md)).
- The ingest ended there (user, 2026-11-30: "we stop after we have enough data"): 15,713 h of English and 12,575 h
  of Vietnamese new, 12.3M rows. Real Vietnamese reaches ~17.6k h with the tranche's ~5k surviving the cleanup,
  ~14k of it human by the detectors ([below](#synthetic-voices)). The [cleanup](#cleanup) then kept 8,275 h of
  the new Vietnamese (~13.3k h with the tranche's) and 15,118 h of the English: ~10.0M rows to translate.

## YODAS2

`ingest segments yodas2` (`training/tranche/yodas2.py`, on `yodas.py`'s pipeline through its `Corpus`): a shard is
`data/vi{000,100,101}/audio/<N>.tar.gz` (~50 whole videos, ~10 h of 24 kHz WAV, one gzip stream) and its
`text/<N>.json`, named `<subset>-<N>`.

- Its captions are timed by cue only (YouTube's display chunks, p10/p50/p90 1.8/2.7/4.3 s, end to end), and a cue's
  edge sits in a pause no more often than its middle (shard vi100/00000210: 22% of either within 0.16 s of a frame
  20 dB under the speech median). So the cues mark only the speech (runs of cues with no tag and no cue of
  interjections alone, "ừ ừ" being how YouTube writes music), and rows end at quiet stretches of the audio: 20 ms
  frames at most 6 dB over the run's 5th percentile or 30 dB under its 90th, 0.12 s or longer (~5.6 per 10 s of
  speech; the longest run without one p50 9 s, p90 35 s).
- A row's caption is its run's words timed by their place in their cue, 1 s past either edge; its CER
  (`asr.cer_within`) is against the stretch of that caption the transcript matches best, the words timed 0.5 s or
  more inside the row (a quarter of a short one) held in it, over the longer of the transcript and those words: a
  transcript that drops the clip's start or end is charged (0.44% of a first version's kept rows were). Each run
  stays within half the gap to its neighbours, so two runs' rows never share audio, and a run is cut to what is
  left of the video's cap before it is read (an hour at most, ~0.8 GB in a cutting process).
- CER ≤ 0.25 like YODAS3's from tar 0023. Sampled 2026-11-28: at 0.12–0.25 the transcript is the better text ("ghen
  tuông" where the caption has "ghen tôi"); at 0.25–0.35 mostly real speech with garbled names; at 0.35–0.45 gaming
  and vlog chatter hard to tell from a wrong transcript. Its captions are worse than YODAS3's (CER p50 0.12–0.20
  against 0.056).
- Shards vi100-00000210/211 (check, `--workers 6`): 3,386 and 3,441 rows cut, 2,493 and 2,108 kept (6.00 and 5.05 h,
  11% under 5 s), cut in ~45 s, heard in ~85 s. Open gate on 212/213: 3,040 and 2,926 cut, 15–20% not Vietnamese.
- YODAS2 gives no bandwidth estimate, so each row's `bandwidth_hz` is measured as the curation measures a real
  target's (`training/core/audio/bandwidth.py`: HiFiTTS-2's estimate, the highest frequency within 50 dB of the Welch peak
  at 24 kHz, soxr in the ingest env). Shard vi100-00000212 (check, `--workers 4` beside the English tars): 3,040 rows
  cut, 1,742 kept (4.23 h; 467 not Vietnamese, 820 over the CER), cut in 47 s, 64 s in all; bandwidth p5/p50/p95
  6.4/11.0/12.0 kHz, 60% at or over the plan's 10.5 kHz target gate.

## Stages

What each stage changed for the plan (its section in brackets):

- Ingest (`ingest segments yodas|yodas_en`, [tranche-yodas](tranche-yodas.md#rows)): rows of 5–16 s (`ROW_S`, [3]:
  22.4 s lost 18.8% of the pilot's VieNeu rows to the 280-frame cap) and caption runs of 2–5 s whole (`SHORT_S`,
  [2]); each row's transcript is Qwen3-ASR's, gated on its CER against YouTube's ASR caption, two systems agreeing
  ([4]); its asr part stores a `bandwidth_hz` (YODAS3's: the video's from YODAS's metadata, another estimator than
  the curation's; YODAS2's: the row's, measured as the curation does) and the row's `spread_db` (loud against quiet
  20 ms frames) for the clean-target choice ([1], [7]). The curation measures a real target's bandwidth itself
  (`curate_audio.py`), so nothing reads the stored column yet.
- Translation (`translate.py`, [tranche-translate](tranche-translate.md)): Qwen3.8-27B NVFP4 both ways,
  `--direction vi-en` for `yodas`, `--direction en-vi` for `yodas_en`, consecutive rows of a video packed 8 to a
  prompt ([5]). At its measured ~51 rows/s and ~407 rows an hour of audio (both languages' tars), ~2.2 h of
  translation per 1,000 h.
- Voicing (`voice.py run yodas yodas_en`, [tranche-tts](tranche-tts.md)): English for `yodas`, Vietnamese for
  `yodas_en` (`vi_audio`), each from the row's own clip, every try heard by the ASR ([6]).
- Cache (`cache.py build yodas yodas_more yodas2 vietspeech yodas_en --direction both`, [tranche-cache](tranche-cache.md)): every row both ways
  (a row's pair times its source); which rows train which direction is the trainer's row selection, by the stored
  quality columns ([1], [7]). English rows are dropped when they share 13 words with a FLEURS en sentence.

## State

- Box 62513802 (RTX 5090, 19.2 CPUs, 123 GB RAM, 350 GB disk; [tranche-box](tranche-box.md)), the ingest's alone
  from 2026-11-29 (user: "we have the full box for ingest only"); the cleanup session's audio pass is stopped.
- Ingest from `/workspace/wt-ingest` (detached at a commit of `main`) into `/workspace/tranche/repo`, beside
  `restart.sh asr-ingest` (from that worktree). Checks at `--no-push` came first: en 0000–0001 and vi 0023–0024
  (numbers in [tranche-yodas](tranche-yodas.md#gate)), YODAS2 [above](#yodas2).
  - `yodas` tars 0023–0079 done 2026-11-29 07:41 UTC+7; `yodas_en` 0000–0334 done 20:48 UTC+7, **15,713 h kept**
    (log `/workspace/logs/gen40k-ingest.log`; ~124 s a tar from 0022, [tranche-yodas](tranche-yodas.md#for-a-box-that-only-ingests)).
  - `yodas2` from 21:20 UTC+7 (`/workspace/gen40k/ingest_yodas2.sh`: `--shards 465:`, vi100 and vi101, then
    `0:465`, vi000; log `/workspace/logs/gen40k-yodas2.log`, PID file `gen40k-yodas2.pid`; resume as `ingest.sh`
    with `setsid`, it skips what is written). Done 2026-11-30 13:04 UTC+7, all 1,437 shards, **4,689 h kept**;
    at 269 shards 58% of the rows cut were kept (dropped 206k on CER, 74k `unheard`, 72k language), one shard
    every ~16 s, ~1,000 h kept an hour.
  - `yodas_more` 0000–0079 from 13:24 UTC+7 (`/workspace/gen40k/ingest_yodas_more.sh`, log
    `gen40k-yodas-more.log`, PID file `gen40k-yodas-more.pid`): ~58 h a pilot tar, one every ~3.6 min. Of tar
    0000's 29,536 rows, 20 meet a `yodas` row at its end pause, sharing ≤ 10 ms (the cut's frame grid). Done
    17:30 UTC+7, **3,197 h kept** (20–40 h a tar from 0023).
  - `vietspeech` 0–26 from 17:31 UTC+7 (`/workspace/gen40k/ingest_vietspeech.sh`, log `gen40k-vietspeech.log`;
    terms accepted for anquachdev, whose token `yodas.download` sends): one shard every ~1.7 min, done 18:17 UTC+7,
    **1,121 h kept**. Every source's segments and asr parts are on the Hub (yodas 80, yodas_more 80, yodas_en 335,
    yodas2 1,437, vietspeech 27); the logs are copied to
    `/Volumes/data/hibiki-zero-evals/box-62513802/synth-asr-2026-11-29/logs/`.
  - From 2026-11-30 22:51 to 12-01 02:20 UTC+7, `synth.py` over every source ([cleanup](#cleanup), log
    `/workspace/logs/synth.log`). The host lost its network 23:35–23:54 UTC+7 and the run stopped on a download;
    `/workspace/gen40k/synth_all.sh` now reruns a failed try (20 at most, each skips what is written), as a
    multi-day job's script should. That failure's traceback printed `HF_TOKEN_AN` from aria2c's command line:
    scrubbed from the log; `yodas.download` now gives it on aria2c's stdin. Not rotated: the user keeps it while it
    still works (2026-12-04: "dont need rotation if can still access"), so voicing does not wait for a new one.
  - Its shards first came every ~20 s with the cutters and the GPU half idle: the main process inflated each
    shard's one gzip stream and handed ~2 GB of WAV to the cutters, a full core. Now the fetch inflates it to a
    plain tar (zlib, ~7 s, two shards ahead, `yodas.FETCHES`) and each cutter reads its own video by offset
    (`yodas2.video_job`). The GPU is still ~59% busy: not yet profiled further.
  - **Stopped 2026-11-29 22:12 to 11-30 07:12 UTC+7, ~9 h of the box idle**: a commit per shard (~180 an hour)
    hit the Hub's 128 commits an hour per repo (HTTP 429), the stage stopped, and its process hung on a cancelled
    ASR request (fixed: `hear_video` cancels the row). Commits now go every 5 min at most (`PUSH_EVERY_S`). Check a
    running ingest's log at least hourly: a quiet log is not a running one.
- The ASR server, swept 2026-11-29 on 3,000 YODAS3 vi rows alone on the GPU (`/workspace/gen40k/asr_sweep/`, 512 in
  flight, async scheduling, 8k tokens a step): 141 rows/s, GPU ~90%. Transcripts capped at 256 tokens: 156 rows/s
  (+11%), 96.7% of transcripts identical, the rest loops and noise read as Chinese, as variable as reruns alone
  (98.2–98.6% identical); taken (`asr.MAX_TOKENS`). Within 2%, so not taken: prefix caching off, a compiled audio
  encoder, 16k tokens a step, 768 seqs.
- **Translated 2026-12-01 04:17 to 12-02 17:17 UTC+7** (`gen40k/translate_all.sh`, then `retranslate_pipes.sh`;
  logs and scripts in `/Volumes/data/hibiki-zero-evals/box-62513802/translate-40k-2026-12-01/`), the whole GPU:
  **10,067,805 rows**, every kept row but 543 that failed every try (lists of names said the same in both
  languages): yodas 0023–0079 955,668, yodas_more 395,704, yodas2 1,692,851, vietspeech 808,457 to `text_en`;
  yodas_en 6,215,125 to `text_vi`. All on the Hub. 35.4 h: vi→en ~82 rows/s (vietspeech's short rows 150), en→vi
  71, 69 from the restart below ([tranche-translate](tranche-translate.md#the-40k-runs-sweep-2026-11-30)).
  - The window format's marker echoed into lines ("1|n|Có một quý ông…", found on the Mac 2026-12-01, samples in
    `/Volumes/data/hibiki-zero-evals/mac/pre-voicing-2026-12-01/`): 1.84% of yodas_en's rows, 5,101 of the
    Vietnamese sources'. yodas_en resumed at shard 0192 under PR #249's rejection rule (12-02 05:55 UTC+7: 1 in
    1.35M), and `null_pipes.py` nulled the 70,597 rows written before, translated again single and context-free:
    2 rows hold a pipe now, their source's own. The prompts now show the format numbered (`1|Vietnamese`, …:
    none echoed in 27k bench rows against 433) and the rule is gone (PR #254,
    [tranche-translate](tranche-translate.md#replies)). Otherwise the translations read well (en/vi length p1
    0.65–0.71, p99 1.7–1.9; vi/en 0.75, 1.54).
  - A stopped translate.py leaves its `VLLM::EngineCore` running, holding the GPU at 100% (PPID 1): kill it by the
    PID `nvidia-smi` lists before a retry starts. `pgrep -f "a\|b"` matches neither: one pattern a call.
  - `$HF_HOME/hub/blobs` (4.4 GB, `.huggingface-shared-blobs`) is huggingface_hub's shared blob store, holding the
    tranche dataset's cached parts: not a leftover; keep it.
- **Box stopped 2026-12-02 17:50 UTC+7** after translation, then **destroyed at 20:10** (user): another renter held
  its GPU. Voicing runs on a new box ([tranche-box](tranche-box.md#state)), its envs and models built by
  `box/envs.sh vieneu asr`; nothing it reads was only on the old disk.
- Voicing: `restart.sh voice` ([tranche-tts](tranche-tts.md#running)) from a checkout of main: yodas, yodas_more, yodas2 and vietspeech into English, then yodas_en into Vietnamese.
  - Each row is cloned from its clearest 8 s (PR #250, merged 2026-12-02;
    [tranche-tts](tranche-tts.md#the-reference): +0.25 dB output HNR on the long rows it moves, no change in voice
    match or broken rows), its clearest 6 s from yodas_en 0078 on (0000–0077 at 8 s; the user's choice,
    2026-12-07: 17.8% faster, voice match −0.009).
  - ~23.4k h of kept sources: ~39 h of the 5090 at the 602× measured on YODAS's English (yodas_en's Vietnamese not
    yet timed).
  - Disk: it reads ~455 GB of segments from the Hub (yodas_en 255, yodas2 75, yodas 0023–0079 ~54, yodas_more 51,
    vietspeech 19) and writes ~17 GB per 1,000 h voiced (the pilot's en_audio, 38 kbps; both languages' Opus at
    one bitrate), ~400 GB: each downloaded shard is deleted once read and each written one once pushed, which
    needs ~3 MB/s to the Hub (box 62513802's ingest pushed ~6).
  - A row whose translation failed every try (lists of names said the same in both languages: in 184 of yodas_en's
    first 265 shards and 13 of the Vietnamese sources') is left unvoiced; voice held such a shard back until
    2026-12-02, which would have left most of yodas_en unvoiced.
  - **On box 64380350 from 2026-12-06 17:56 UTC+7** ([tranche-box](tranche-box.md#state)): `restart.sh voice`
    from `/workspace/hibiki-zero` on main (all five sources; log `/workspace/logs/voice.log`) since 2026-12-07
    ~00:30 UTC+7, once references were made a window at a time ([tranche-tts](tranche-tts.md#in-production)).
    yodas_more's 76 shards were voiced before, with part of yodas2, and yodas 0023–0025 in the windowed loader's
    check. ~55 attempts/s, ~520× real time at the host's 431 W cap, the GPU ~90% busy; beside the ASR under MPS
    since 2026-12-07 ~09:30 UTC+7, +8% on the bench ([tranche-tts](tranche-tts.md#in-production)). yodas2 and
    vietspeech were done by 2026-12-07 15:48 UTC+7; yodas_en then ran 68.7 rows/s at 8 s references (~4.5 min a
    shard, 4.4% broken), and from 0078 (22:00) at 6 s. Still broken 20-22% on
    yodas_more's first shards and 17-20% on yodas 0023–0025 (what the broken rows are: below).
  - **Done 2026-12-08 15:02 UTC+7**, every shard on the Hub: 24,010 h voiced, 9.7% of the rows broken (kept in the
    shards as `{lang}_broken`; the cache build keeps them both ways, for the curation to drop: [curation](curation.md#the-40k-caches)), ~21,700 h not: English ~7,500 of 9,140 h, Vietnamese
    ~14,200 of 14,870. yodas_en from 0078 at 6 s: 11,421 h in 17.1 h, ~670× real time. The box cost ~$29.

    | Source | Shards | Rows | Broken | Hours voiced |
    |---|---:|---:|---:|---:|
    | yodas 0023–0079 | 57 | 955,668 | 19.0% | 2,605 |
    | yodas_more | 80 | 395,704 | 24.0% | 938 |
    | yodas2 | 1,437 | 1,692,851 | 16.0% | 4,569 |
    | vietspeech | 27 | 808,457 | 20.6% | 1,025 |
    | yodas_en | 335 | 6,215,125 | 4.3% | 14,872 |
    | **All** | **1,936** | **10,067,805** | **9.7%** | **24,010** |

  - One try a row ([tranche-tts](tranche-tts.md#the-check)), so ~2,300 h stay broken; no second try was run (user,
    2026-12-08: the cache build next). The English sources' broken rows, scored again on the Mac from the stored
    `en_asr` (2026-12-09; 713,591 rows, 1,519 h by `en_duration_s`), are mostly real defects, not the ASR's spelling
    of names: 382 h off pace; at normal pace 143 h at CER ≤ 0.10 (names; the curation keeps them,
    [curation](curation.md#the-40k-caches)), 260 h at 0.10–0.15 and 734 h over (repeated or dropped phrases, wrong
    words; median CER 0.19). Short lines break most (52% under 6 words, 29% at 6–12, 11% over 25), lines starting
    mid-sentence hardly more (19.3% against 18.0%). So a second try would serve them as it would yodas_en's ~640 h
    (VoxCPM2's GigaSpeech 2 retries rescued 38%), and each row it changes needs its caches built again. The scripts
    and per-row scores: `/Volumes/data/hibiki-zero-evals/mac/rescore-40k-2026-12-09/`.
  - Its logs, GPU and memory samples and the bench records: `voice-40k-records.tgz` (45 MB, sha256 2b8b4717…93a1)
    in `/Volumes/data/hibiki-zero-evals/box-64380350/`.
- Caches: **done 2026-12-09 06:38 UTC** on box 64380350 (`restart.sh cache`, from 2026-12-08 17:25 UTC), in the cache
  repo both ways: 1,936 shards (the pilot's yodas 0000–0022 were cached before), 102,934 h of Mimi audio (both clips,
  the delay included), the 1,883 shards after the restart at 7,986× real time
  ([cache-speed-cuda](cache-speed-cuda.md#the-40k-build-on-the-rtx-5090)); ~378 GB on the Hub with the pilot's 23.

  | Source | Shards | Rows | Kept `vi-en` | Kept `en-vi` | Mimi h `vi-en` / `en-vi` |
  |---|---|---|---|---|---|
  | yodas 0023–0079 | 57 | 1,506,965 | 929,127 (61.7%) | 908,394 (60.3%) | 5,213 / 5,154 |
  | yodas_more | 80 | 1,379,572 | 381,194 (27.6%) | 372,243 (27.0%) | 2,087 / 2,061 |
  | yodas2 | 1,437 | 1,923,991 | 1,650,120 (85.8%) | 1,539,892 (80.0%) | 9,333 / 8,708 |
  | vietspeech | 27 | 1,002,685 | 792,975 (79.1%) | 783,929 (78.2%) | 2,157 / 2,138 |
  | yodas_en | 335 | 6,470,165 | 6,008,663 (92.9%) | 6,179,799 (95.5%) | 32,612 / 33,471 |
  | All | 1,936 | 12,283,378 | 9,762,079 | 9,784,257 | 51,402 / 51,532 |

  Most of the rows left out are the cleanup's (`clean:`, [below](#cleanup)): yodas_more 71.3%, yodas 36.6%, vietspeech
  19.4%, yodas2 12.0%, yodas_en 3.9%. The build's own gates (alignment, timing, max frames) take 0.3–8%, the most in
  yodas2's `en-vi` (6.7% alignment). The TTS-flagged rows are in, for the curation to drop per direction
  ([curation](curation.md#the-40k-caches)). Checked before the box went (`verify_caches.py`): every shard whose inputs
  are on the Hub is cached there both ways, none empty, none left on the box, and 20 sampled shards (two a source and
  direction) load with the log's row counts as `[33, T]` int32 codes. It stopped once, at 18:45 after 53 shards, when
  dropping the inputs of an empty shard deleted the blob the next empty one shared, and ran again from 18:55 with the
  fix (#281, [tranche-cache](tranche-cache.md)). In `/Volumes/data/hibiki-zero-evals/box-64380350/`: the bench's
  records, `cache-bench-records.tgz` (7 MB, sha256 93ef27e2…9517), and the run's log, the check and its output,
  `cache-40k-run-records.tgz` (147 KB, sha256 a93f22de…a5a1).
- The unified data plan and status: [01_data_and_curation.md](../upstream_3b_plan/01_data_and_curation.md).

## Synthetic voices

Two synthetic-speech detectors on samples of the real sources (2026-11-29; scripts and per-row scores on the box in
`/workspace/gen40k/synth/`, copied to `/Volumes/data/hibiki-zero-evals/box-62513802/synth-asr-2026-11-29/`):
`lab260/Spectra-AASIST3` (Apache-2.0) and `Speech-Arena-2025/DF_Arena_1B_V_1` (non-commercial: measuring only),
a clip's score the mean of its first three 4.04 s windows at 16 kHz. Calibrated on human clips (FLEURS vi and en,
`common-vi-en`'s Common Voice) and our own TTS (`common-vi-en` `vi_audio`, VieNeu; `yodas/en_audio`, VoxCPM2 and
VieNeu), all through the tranche's Opus round trip so the codec is not what is scored: AUC 1.000 on Vietnamese for
both, 0.974 and 0.947 on English. At thresholds that flag 1% of the human clips:

| Sample | Spectra | DF Arena | Both |
|---|---:|---:|---:|
| YODAS3 vi, 1,928 rows of 20 tars from 0023 | 37.6% | 34.0% | 30.9% |
| viVoice, 1,000 rows | 31.3% | 33.6% | 17.7% |
| PhoAudiobook, 1,000 | 7.0% | 8.2% | 3.3% |
| GigaSpeech 2, 1,000 | 4.0% | 3.1% | 0.5% |
| YODAS3 en, 2,000 rows of 8 tars | 4.6% | 5.5% | 3.5% |
| YODAS2 vi100 and vi101, 2,000 rows of 10 shards | 16.0% | 16.0% | 11.4% |
| YODAS2 vi000 (uploaders' captions), 815 rows of 10 shards | 13.9% | 10.7% | 4.9% |
| `yodas_more`, 1,900 rows of 20 tars | 61.1% | 56.6% | 55.0% |
| VietSpeech, 1,000 rows of 10 shards | 15.9% | 17.0% | 7.0% |

- Real, not the detectors on YouTube audio: GigaSpeech 2 (YouTube too) is flagged by both on 0.5%; they agree on
  90% of YODAS3 vi rows; its flags go by video (of 128 videos with 3+ rows, 34% all flagged, 58% none, 8% mixed:
  TTS channels); its flagged rows read cleanly (CER p50 0.015 against 0.086) with near-silent pauses (`spread_db`
  p50 52 against 30). So the two-ASR gate favours TTS. No clip has been listened to yet.
- Longer videos are more often TTS: of the YODAS3 vi sample's 1,331 videos, 17% under 20 min are mostly flagged,
  31% at 20–120 min, 51% at 2–4 h and 59% over 4 h (`bylength.py`); `yodas_more`, from the long videos past the
  cap, measured 55%.
- Every row of the real sources is now scored ([cleanup](#cleanup)): the new sources' flagged rows are dropped
  before translation; viVoice's (20.9% of its rows) are the curation's to keep out of real targets
  ([curation](curation.md#audio)).

## Cleanup

Before translation, each row of the new sources gets its first reason to drop, or none (`training/tranche/clean.py`,
[01_data_and_curation.md](../upstream_3b_plan/01_data_and_curation.md#42-synthetic-voice-and-pre-translation-cleanup-done--2026-12-01)), in `<source>/clean/<shard>.parquet` (`id`, `drop`): translation leaves those rows
untranslated, voicing skips them and the cache build drops them as `clean: <reason>` (`repo.dropped`).

- Synthetic: `synth.py` scores rows with Spectra-AASIST3 alone (DF Arena's licence is non-commercial) on their first
  4.04 s, compiled (Inductor max-autotune, TF32): 400 windows/s on the 5090 against 120 eager, scores within 0.15 of
  eager fp32's (bf16 flipped 6 of 1,024 clips). A video's 5 probe rows (3 in English), spread over it, go first,
  all its rows when they disagree (~9% of YODAS3 vi videos); VietSpeech and viVoice row by row. `SYNTH_BELOW` on the
  first window: Vietnamese 3.0, between our VieNeu TTS (p99 2.8) and FLEURS (p1 7.15): 99.0% of the TTS flagged,
  0.4% of FLEURS, 1.6% of GigaSpeech 2 (4.1% at FLEURS's 1%); English -0.53, FLEURS and Common Voice's 1% (no gap:
  VieNeu p50 -1.1): 99.0% of VieNeu, 60% of VoxCPM2. Its parts `<source>/synth/<shard>.parquet` (`synth_score`,
  `synth_own`) cover yodas, yodas_more, yodas2, vietspeech, vivoice and yodas_en. Spectra needs Triton: the vieneu
  env (the cache env's 3.14t lacks it, 2026-11-30).
- Then an evaluation sentence overlapped (`filters.overlaps`: none), loops (zlib packs the spoken words over 2.4:
  chants, "không phải" x8, choruses), duplicates (8+ spoken words said in an earlier row: PhoAudiobook, viVoice,
  GigaSpeech 2 or en_speech first, then the sources in order) and a video's hours past 2 h (yodas and yodas_more
  together, in blocks of 8 rows spread over it). On the Mac, ~25 min for Vietnamese, ~30 for English.

| Source | Kept | Synthetic | Duplicate | Loop | Video cap |
|---|---:|---:|---:|---:|---:|
| yodas 0023–0079 | 2,296 h | 1,218 h | 46 h | 8 h | |
| yodas 0000–0022 (the pilot's, translated and voiced before) | 623 h | 382 h | 6 h | 1 h | |
| yodas_more | 932 h | 1,801 h | 237 h | 8 h | 220 h |
| yodas2 | 4,132 h | 340 h | 221 h | 1 h | |
| vietspeech | 915 h | 113 h | 93 h | | |
| yodas_en | 15,118 h | 537 h | 54 h | 5 h | |
