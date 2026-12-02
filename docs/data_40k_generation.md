# The 40k-hour generation: what we did

Date: 2026-11-29, 09:00 UTC+7 · Box 62513802 (RTX 5090) · PR #224 (merged 2026-11-29) · Plan:
[data_50k_quality_plan.md](data_50k_quality_plan.md)

We are on step 1 of 4: collecting real speech. All 57 new YODAS3 Vietnamese tars are done (3,568 h of real
Vietnamese kept), and English tars 0000–0021 (967 h). The run is paused since 08:53, to speed up the
transcription server before going on.

Real Vietnamese is coming in lower than planned. About 13.3k h is reachable, against the 20k target. English
should reach its 20k.

## Goal

- The ask (2026-11-28): about 40k hours in total, balanced between the two languages, so ~20k h of real English
  and ~20k h of real Vietnamese. Use the fastest route on the 5090 box, one step at a time (real speech →
  translation → voicing → cache), and follow the 50k quality plan.
- A separate session (hibiki-zero-5d) cleans the existing data by the same plan. Its first estimate of what
  survives its gates: ~6–7k h of real English and ~5k h of real Vietnamese.
- So the new data needed is ~13–14k h of real English and ~15k h of real Vietnamese.

## Sources chosen

| Language | Source | Expected | Why |
|---|---|---|---|
| English | YODAS3 `data/en`, tars 0000–0334 | ~14.7k h | Spontaneous YouTube speech of every genre, the English the plan says is missing. Videos capped at 20 min, so the hours come from many speakers. |
| Vietnamese | YODAS3 `data/vi`, tars 0023–0079 | 3,568 h (planned 4.7k) | The rest of YODAS3's Vietnamese (the pilot used 0000–0022). Videos capped at 60 min, since the pool is short. |
| Vietnamese | YODAS2 `vi` (vi100 and vi101 first, then vi000) | 4,689 h | The only other large open Vietnamese corpus; needed a new cutter (below). |
| Vietnamese | YODAS3 `data/vi` again, past each video's cap (`yodas_more`) | 3,197 h | Added 2026-11-30 for the shortfall: the rest of the long videos, to 10 h a video, outside the clips already taken. |
| Vietnamese | VietSpeech (`NhutP/VietSpeech`) | 1,121 h | Added 2026-11-30: 1.03M single sentences of 2–8 s, Apache-2.0, 16 kHz, so Vietnamese input only. |

Not available: Emilia-YODAS English is gated (neither account has access). Other open Vietnamese corpora are
small, have unclear terms, or are already in the dataset (GigaSpeech 2, PhoAudiobook, viVoice).

## What changed in the pipeline (PR #224)

Each change maps to a section of the quality plan.

- **English as a source language.** A source now records its language. English clips are transcribed and
  gated as English (`en_gate`), translated `en-vi`, voiced into Vietnamese, and checked against the FLEURS
  English test sentences so no test text leaks in. Translation refuses a direction that doesn't match the
  source's language.
- **Shorter rows (plan §3).** Rows are 5–16 s, down from 22.4 s. At 22.4 s the voicing model's length cap
  dropped 18.8% of the pilot's rows.
- **Short turns (plan §2).** 35% of cuts end a 2–5 s row, and 2–5 s caption runs are kept whole. About 11% of
  the hours are now under 5 s; it was ~1% before.
- **Two-ASR agreement (plan §4).** Every clip is transcribed by Qwen3-ASR and kept only if that transcript
  agrees with YouTube's caption: character error rate ≤ 0.25 for Vietnamese (the pool is short), ≤ 0.15 for
  English (the pool is huge). Qwen3-ASR's transcript becomes the row's text.
- **Quality columns for choosing clean targets (plan §1, §7).** Each row stores its bandwidth and loudness
  spread, so training can pick which rows are clean enough to be a generated target. No row is dropped on these
  at ingest: the cleanup session's row selection decides at training time.
- **Faster downloads.** Tars download over 8 connections (8.5 GB in under 30 s, against ~40 MB/s on one).
- **YODAS2 cutter (new).** YODAS2's captions are timed only per caption line (~2.7 s chunks), and the line
  edges don't fall in pauses. So rows are cut at real pauses found in the audio, and a clip's transcript is
  matched against the stretch of caption around it. The match must cover the words well inside the clip, so a
  transcript that drops the clip's start or end is caught.
- Two code reviews ran on the PR; everything they found was fixed.

## Checks before the full run

Each check ran on one or two tars without pushing:

| Check | Rows kept | Hours | Notes |
|---|---:|---:|---|
| English tar 0000 | 14,150 of 17,846 | 40.4 h | Transcript-vs-caption error rate (median) 0.060 |
| English tar 0001 (short rows on) | 16,470 of 20,784 | 40.6 h | 3.8 h under 5 s |
| Vietnamese tar 0023 | 28,762 of 33,406 | 81.1 h | Transcript-vs-caption error rate (median) 0.055 |
| Vietnamese tar 0024 (short rows on) | 34,508 of 41,222 | 84.4 h | 8.1 h under 5 s |
| YODAS2 shards vi100-210 / 211 | 2,493 / 2,108 | 6.0 / 5.1 h | Of ~10 h each; sampled error bands read well up to 0.25 |

## The run so far

- **Setup.** The ASR server (Qwen3-ASR FP8) takes 0.6 of the GPU. The translation environment (12 GB) and
  Qwen3.8-27B NVFP4 (19 GB) are already on the box. We waited for the translation tuning session to merge
  first (#223: Qwen3.8-27B both directions).
- **Started.** The first tar finished at 00:51 on 2026-11-29. Each tar is pushed to
  `anquachdev/en-vi-speech-20k` as soon as it is written.
- **Vietnamese, done at 07:41** (tars 0023–0079): 1,980,917 clips cut, 1,506,965 kept (76%), **3,568 h**, of
  which 401 h are under 5 s. Clips dropped: 288,899 on the error-rate check, 170,754 not Vietnamese, 14,299 on
  numbers the caption got wrong.
- **Why it's under the 4.7k planned.** Tars 0023–0042 kept 77 h each on average, tars 0055–0075 only 52 h: the
  later tars have more music and fail the check more often. And the corpus's last tars hold almost no captions:
  0076 is a third of a tar, 0077 and 0078 have none (1,199 videos), 0079 one captioned video of 21. Without a
  caption a clip can't get the two-transcriber check, so those videos give nothing.
- **English, 07:51–08:53**: tars 0000–0021, 967 h kept, ~2.8 min and 44 h a tar, so ~14.7k h from the 335 tars.
  Paused at 08:53 at your request, to tune the transcription server first.
- **English resumed at 09:17**, sped up (PR #226), with the box for the ingest alone: ~2 min a tar (124 s) against
  ~3.2 min from 09:47.
- **English, done at 20:48**: all 335 tars, **15,713 h** kept.
- **YODAS2 Vietnamese, 21:20 to 13:04 on 2026-11-30** (9 h stopped, below): all 1,437 shards, **4,689 h** kept
  (vi100 2,244 h, vi101 2,111 h, vi000 330 h), one shard every ~16 s (~1,000 h an hour).
- **More YODAS3 Vietnamese, from 13:24** (`yodas_more`): the 80 tars again, taking what lies past each video's cap
  and outside the clips already kept, up to 10 h a video. ~58 h a tar on the pilot's tars (capped at 20 min
  before), one tar every ~3.6 min; done at 17:30, **3,197 h** kept.
- **VietSpeech, 17:31 to 18:17**: all 27 shards, **1,121 h** kept (98% of its 1.03M sentences).
- **Done at 18:17 on 2026-11-30.** Everything is on the Hub (`anquachdev/en-vi-speech-20k`).
- **Cleaning, 22:51 on 2026-11-30 to 02:50 on 2026-12-01** ([below](#cleaning-the-new-data-2026-11-30-to-12-01)).
- **Translation, 04:17 on 2026-12-01 to 17:17 on 2026-12-02** (35.4 h): **10,067,805 clips**, all the clips kept
  but 543 that failed every try (lists of names that read the same in both languages). Vietnamese ran at ~82
  clips/s, English at ~70. A tuning sweep first made it 2–3% faster (PR #246).
- **A format leak, fixed.** In ~1.8% of English clips (and 0.1% of Vietnamese) the model copied the prompt's
  `n|` placeholder into its translation ("n|Có một quý ông…"), which the voice would have read aloud. Found
  mid-run; the run switched to a fix that rejects them, and the 70.6k clips written before were translated
  again. The prompt now shows the format with real numbers, which removed it entirely in a test (PR #254).
- **Box stopped at 17:50 on 2026-12-02**, then **destroyed at 20:10**: another renter had taken its GPU, so it
  could not start again. Voicing will run on a new box; everything it needs is on the Hub.

### Speed

- One Vietnamese tar every ~7 min, about 430 h of real Vietnamese per hour of running.
- Late in the Vietnamese tars the limit was transcription, at ~80 clips/s against ~140 on tars 0024–0025. The
  likely cause was the cleanup session's job on the same GPU (14% of it against the ASR's 42%), so the two took
  turns. Not tuned mid-run, per the project's rule.
- The cleanup session paused its pass at 07:54 (its user's request), so the box is now the ingest's alone.
- **What held the English tars back** (tuned 09:17–09:47, with the ingest running):
  - The transcription speed (~140 clips/s) was capped by the program sending the clips, not by the server.
    Its connections were all in one pool, which cost ~7 ms of CPU per clip on a single core. Split into 16
    pools, it costs ~2 ms, and the server now hears ~220 clips/s.
  - The box's 19.2 CPUs were oversubscribed: 16 cutting processes plus the server's scheduler and the sender
    asked for ~19.5, so the box throttled everything, the server too, and the GPU idled. With 14 cutting
    processes nothing starves.
  - The server got two scheduling options worth ~8% when the CPU is busy, and 0.85 of the GPU.
  - Videos whose first sample clips come back in the wrong language skip the rest of their clips.
- The CPU is now the limit: cutting (decoding the videos and re-encoding the clips) takes the box's CPUs. The
  GPU is the limit from the translation step on.

### Sharing the box with the cleanup session

- Its workers ran at the lowest priority, but that doesn't protect the ingest. The box has one CPU allowance
  (19.2 CPUs) for everything in it, and low-priority work still spends it. With 17 workers it took ~40% of the
  CPU, and a Vietnamese tar went from ~6 min to ~10.5 min.
- Agreed with that session: 8 workers from 03:51, which brought tars back to ~7 min, and 12 once the English
  tars started. It paused at 07:54 instead, and will say before it starts again.

### Incidents

- **22:12 on 2026-11-29 to 07:12 on 2026-11-30: YODAS2 stopped, ~9 h of the box idle (~$4.60).** One commit per
  shard (~180 an hour) went over the Hub's 128 commits an hour per repository. The run stopped, and a bug in the
  new code then left its process hanging instead of exiting, so nothing showed it had died, and nobody checked
  the log in that time. Fixed: commits now go at most every 5 minutes, and the hang is gone. The 28 shards written
  but not pushed went up on the restart.

- **23:35–23:54 on 2026-11-30: the box's host lost its network**, and the AI-voice scoring stopped on a download.
  Restarted once it was back, now under a script that retries a failed run by itself. That failure's error message
  printed the tranche account's Hugging Face token into the box's log (removed, and the code no longer puts the
  token where an error can show it): **rotate `HF_TOKEN_AN`**.

- 06:33: one cutting process crashed with a memory-corruption error inside native audio code, which stopped
  the run. It was restarted at 06:35 and resumed at the first unfinished tar; one tar (0067) was redone. The tar
  being cut when it crashed (0068) went through cleanly on the rerun, so it's intermittent, not one bad video.
  The next launch records the exact call if it happens again.

## Cleaning the new data (2026-11-30 to 12-01)

Before translating, every new clip was checked, and the ones not worth translating are left out (they stay in the
dataset, marked with the reason, so the thresholds can change later):
- **AI voices**: a synthetic-speech detector (Spectra-AASIST3, free for commercial use) scored a few clips of every
  video, and all clips of a video when they disagreed; VietSpeech and viVoice clip by clip. About 2.6 h on the box.
- **Repeats** (the same sentence said before, here or in the older corpora), **loops** (a chant or chorus repeated),
  clips matching a **test sentence** (none), and any video's hours **past 2 h**.

| Source | Kept | AI voices | Repeats | Other |
|---|---:|---:|---:|---:|
| YODAS3 Vietnamese, tars 0023–0079 | 2,296 h | 1,218 h | 46 h | 8 h |
| YODAS3 Vietnamese past the cap | 932 h | 1,801 h | 237 h | 228 h |
| YODAS2 | 4,132 h | 340 h | 221 h | 1 h |
| VietSpeech | 915 h | 113 h | 93 h | 0 |
| YODAS3 English | 15,118 h | 537 h | 54 h | 5 h |

viVoice was scored too (20.9% of its clips flagged): the cleanup session decides what to do with it.

## Hours against the goal

| | Existing, after cleanup (est.) | New, cleaned | Total |
|---|---:|---:|---:|
| Real English | ~6–7k h | 15,118 h | ~21–22k h |
| Real Vietnamese | ~5k h | 8,275 h | ~13.3k h |

## What's next

1. (done) **YODAS2 Vietnamese**, **more YODAS3 Vietnamese**, **VietSpeech**: the ingest is finished.
2. (done) **English tars 0022–0334**. Each row's bandwidth is now measured as the cleanup session measures a
   target's (PR #225, merged 08:12). A one-shard check kept 1,742 of 3,040 rows (4.2 h), 60% of them clean
   enough by bandwidth to be a target.
3. (done) **Translation**: 10.07M clips.
4. **Voicing**: English for the Vietnamese clips, Vietnamese for the English clips, each in the speaker's own
   voice.
5. **Cache build**: every row in both directions; training's row selection picks which rows train which
   direction.

## Open decisions

- **viVoice's AI voices.** Scored; whether to keep them out of the real targets is the cleanup session's call.
- **The Vietnamese shortfall (~6.7k h).** Stopped here (your call). What is left:
  - a looser transcript-match threshold for YODAS2 (+300–400 h);
  - Bud500 is not worth it: 1.6–3.7 s fragments cut mid-phrase;
  - more English instead.
