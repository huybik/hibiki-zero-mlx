# The 40k-hour generation

Read when generating new real-speech rows toward the ~40k-hour dataset on the box, either direction: which corpora,
how much of each, the stages and their order, what each stage stores for the plan's gates, and the run's state.
Back to [CONTEXT.md](../../CONTEXT.md) · [Goal](#goal) · [Sources](#sources) · [YODAS2](#yodas2) · [Stages](#stages) ·
[State](#state)

## Goal

- The user (2026-11-28): "aim for 40k total with balance mix of both", on the RTX 5090 box, by the fastest route it
  has, one step at a time (real speech → translation → voicing → cache), following
  [data_50k_quality_plan](../data_50k_quality_plan.md); the box's disk may be cleared of anything generation does
  not need. A separate session cleans the current data by the same plan (training-time row exclusion,
  `training/finetune/curate.py`, [curation](curation.md)).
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
  `vi` (`yodas2`, [below](#yodas2)): ~4.8 h kept of a vi100/vi101 shard's ~10 h, so ~4.7k h of its 972, and less
  from vi000's 465 (uploaders' captions, 2.15 GB a kept hour in owsmv4 against 0.33). GigaSpeech 2, PhoAudiobook
  and viVoice are in the tranche whole; open Vietnamese beyond YODAS2 is small or of unclear terms
  ([vi-corpora](vi-corpora.md)).
- So real Vietnamese reaches ~13.3k h (~5k of the tranche's surviving the cleanup, 3.6k YODAS3, ~4.7k YODAS2), short
  of the 20k: what more there is, YODAS3's videos past 60 min (~1.9k h of 23–79, mostly livestreams), YODAS2 at a
  looser CER, or the user's choice of more English instead.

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
  target's (`training/audio/bandwidth.py`: HiFiTTS-2's estimate, the highest frequency within 50 dB of the Welch peak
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
- Cache (`cache.py build yodas yodas_en --direction both`, [tranche-cache](tranche-cache.md)): every row both ways
  (a row's pair times its source); which rows train which direction is the trainer's row selection, by the stored
  quality columns ([1], [7]). English rows are dropped when they share 13 words with a FLEURS en sentence.

## State

- Box 62513802 (RTX 5090, 19.2 CPUs, 123 GB RAM, 350 GB disk; [tranche-box](tranche-box.md)). Shared with the
  cleanup session's audio pass (hibiki-zero-5d; 2026-11-29, user), in tmux `curate` and `/workspace/curate`, at
  16 workers while the ingest is stopped (from 08:54 UTC+7; 12 agreed beside the ingest), HNR on the GPU beside its
  speaker encoder (PR #225's code). Message it to stop by PID before an ASR sweep, and to drop to 12 before the
  ingest resumes; tell it the tuned server's GPU memory. Beside it, at `nice -n 19`, its workers
  still spent the CPU quota ([tranche-box](tranche-box.md#operating): ~10.5 min a Vietnamese tar beside its 17,
  ~7 beside 8, ~6 alone), and its WeSpeaker pass on the GPU (14% of the SMs against the ASR server's 42%) left
  the ASR ~80 rows/s against ~140 alone. The ASR server runs at 0.6 of the GPU without MPS so that pass fits
  beside it and a crash of one process cannot take down the other (the MPS fault in tranche-box).
- Ingest from `/workspace/wt-gen40k` (detached at 769c6eb) into `/workspace/tranche/repo`, log
  `/workspace/logs/gen40k-ingest.log`: `yodas` tars 0023–0079 (done 2026-11-29 07:41 UTC+7), then `yodas_en`
  0000–0021 (07:51–08:53: 967 h kept, ~2.8 min and 44 h a tar, so ~14.7k h from 0000–0334), **stopped at 08:53**
  at the user's request to tune the ASR server first. The English tars are CPU-bound: their 16 cutting processes
  take 16.9 of the 19.2 CPUs, and the ASR server waits on them (0–245 rows running, none queued; the GPU ~58% busy
  at ~250 W, 30 s sampled 08:20). Resume with `setsid -f bash -c "echo \$\$ > /workspace/logs/gen40k-ingest.pid;
  exec /workspace/gen40k/ingest.sh" >> /workspace/logs/gen40k-ingest.log 2>&1 < /dev/null` (it skips the tars
  written, and pushes first what was written but not pushed). Then `yodas2` (vi100 and vi101 first, `--shards
  465:`, then vi000), after moving `wt-gen40k` to this branch's head for its measured bandwidth. Checks at
  `--no-push` came first: en 0000–0001 and vi 0023–0024 (numbers in [tranche-yodas](tranche-yodas.md#gate)),
  YODAS2 [above](#yodas2).
- Next, before the ingest goes on (user, 2026-11-29): tune the ASR server, which sets YODAS2's pace (its WAV is
  cheap to cut) and voicing's checks. Its counters over 2.37M rows: ~117 prompt and ~38 output tokens a row, ~1.7 s
  decoding a row (~43 ms a token, slow for 1.7B), its EngineCore at a full core. It runs vLLM 0.14.0 at 0.6 of the
  GPU (24.6 GB; `/workspace/gen40k/asr_ingest.sh` says 0.8), 256 seqs, max_num_batched_tokens at vLLM's 2048,
  prefix caching on, the audio encoder not compiled. To sweep, each a restart: max_num_batched_tokens 8k and 16k
  (also the encoder's budget), `compile_mm_encoder`, 512 seqs with 512 in flight (`yodas.ASR_IN_FLIGHT`), two
  engines on the GPU if the EngineCore is the limit, an output cap of 256 (`asr.MAX_TOKENS`; 2,588 rows hit 512),
  prefix caching off. Measure by replaying ~3,000 rows' 16 kHz WAV from a written tar at saturation: rows/s (~140
  alone now), GPU memory, the server's CPU, and transcripts against the current server's. For the English tars the
  cutters are the limit: profile them too (webm decode, Opus encode, the 24→16 kHz resample).
- Then translation (the `mt` env, 12 GB, and Qwen3.8-27B NVFP4-QAD at cd46ab5, 19 GB, are on the box), voicing
  and the cache build, each over all of the ingest's shards in turn: ~49 h of translation for ~8.9M rows at ~51
  rows/s, the whole GPU (the ASR server stopped).
- The user's record of the run: [docs/data_40k_generation.md](../data_40k_generation.md).
