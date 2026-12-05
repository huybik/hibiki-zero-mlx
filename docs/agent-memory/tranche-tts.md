# VieNeu TTS both ways

Read when touching `training/tranche/voice.py`, its engine `training/tranche/vieneu/` (`engine.py`, `frame.py`,
`onnx_graph.py`; its attention kernel `training/decode_attention.py`), `training/tranche/asr.py` or the `vieneu` and
`asr` envs of `training/tranche/box/envs.sh`; voicing a row in its own speaker's voice on the box, either way (the
tranche's English targets, or the EN-VI dataset's Vietnamese); speeding up VieNeu or its ASR checks; or weighing
another TTS against it.
Back to [CONTEXT.md](../../CONTEXT.md) · part of [real-vi-tranche](real-vi-tranche.md) · [Choice](#choice) ·
[Which TTS voiced what](#which-tts-voiced-what) · [The check](#the-check) · [English](#english) ·
[Vietnamese](#vietnamese) · [The reference](#the-reference) · [Running](#running) · [In production](#in-production) ·
[Optimizing VieNeu](#optimizing-vieneu)

## Choice

- [VieNeu-TTS v3 Turbo](https://huggingface.co/pnnbao-ump/VieNeu-TTS-v3-Turbo) (Apache-2.0, ~130M, 48 kHz,
  trained from scratch on ~10k h of English and Vietnamese; clones from a speaker embedding plus
  MOSS-Audio-Tokenizer-Nano reference codes; the `vieneu` 3.7.1 SDK's steps, batched on the GPU) voices both ways on
  the box (user, 2026-11-28): `voice.py run <source>` the tranche's English (an English source's Vietnamese, `run
  yodas_en`), `voice.py run en_speech` the EN-VI dataset's Vietnamese where the dataset's is broken. The MLX port that voiced the dataset on the Mac stays for the
  Mac's nights ([vi-tts](vi-tts.md)).
- For YODAS's ~20k h the user set the bar (2026-11-26): at least ~1,000× real time (RTF 0.001) on the 5090, at
  VoxCPM2's accuracy, chosen by the measures below without a listening test; and the rule (2026-11-26): optimize
  both heavily, and VieNeu is chosen if it is at least 3× VoxCPM2. Optimized on the bench, VieNeu ran 35.5 rows/s
  (583× real time) against VoxCPM2's 11.3–11.45 (~168×): 3.1×, 3.0× on rows that do not break. It keeps its SDK's
  quality: 7.7% broken against VoxCPM2's 3.8–4.5%, voice match 0.60 against 0.69, UTMOS 3.18 against 2.7. The user
  heard five rows of the production voicer (each with its Vietnamese source, one whose reference skipped the
  denoiser; `listen/` in the [records](#optimizing-vieneu)): "my listen test is good" (2026-11-28).
- The candidates for it, each from its SDK, on the bench's 2,000 rows ([method](#optimizing-vieneu)); paired
  differences against VoxCPM2 on the rows neither broke, ± standard error:

  | System | Broken | Kept WER median | Voice match | UTMOS | Speed on the 5090 |
  |---|---:|---:|---:|---:|---|
  | VoxCPM2 (production outputs) | 3.9% | 0.025 | 0.687 | 2.59 | 182× bench, ~140× beside the ASR server |
  | ZONOS3, speaker embedding | 31.2% | 0.015 | 0.594 (−0.087 ± 0.003) | 3.39 | LM 315× at 256 rows; 184× with embeddings and decode |
  | VieNeu v3 Turbo | 7.1% | 0.035 | 0.604 (−0.081 ± 0.002) | 3.18 | generation 326× at 128 rows a batch; 12× with its CPU enrolment |

  - [ZONOS3-Mini](https://huggingface.co/Zyphra/ZONOS3-Mini) (Apache-2.0, 0.8B MoE, ~0.1B active, 44.1 kHz, 43
    languages; Zyphra's `TTSLLM` on Mini-SGLang, commit a50e141) leaves English mid-line ("Adi tine jam province ay
    la to comments sa trang…"): a Vietnamese voice pulls it off English. Its Vietnamese-accent steering direction,
    or a raw reference prefix, brought broken rows to 3–5% and took the voice with them (−0.14 to −0.23 of voice
    match), so it was not optimized (its sm_120 fixes are in the records' scripts).
  - Both new models speak cleaner audio (higher UTMOS) and take ~10–20% longer to say a line (9.1–9.8 h against
    VoxCPM2's 8.2 h).
  - Not measured: Confucius4-TTS (its MaskGCT S2A and BigVGAN stages are multi-step, far from 1,000×),
    Audio8-TTS-Realistic (Seed-TTS en similarity 0.663), OmniVoice (CC-BY-NC weights).
- Kyutai's TTS 1.6B, the paper's, is out: its voice conditioning is closed (only precomputed embeddings ship).
  VoxCPM2 came from the first tranche's bake-off (2026-11-05, the H100; `training/tranche/bakeoff.py`, in git at
  494ccda): Apache models of at least 24 kHz that clone from any clip. Ruled out before it: non-commercial weights
  (F5-TTS, MaskGCT, Llasa, Spark-TTS, XTTS-v2, OpenAudio S1-mini, Fish S2), licences barring training on their
  output (IndexTTS-2, Higgs Audio v2), VibeVoice (an audible disclaimer), MegaTTS 3 (no cloning encoder), OpenVoice
  v2 (22.05 kHz), LongCat-AudioDiT (Chinese and English only). 281 real Vietnamese clips, each cloned to speak an
  English line, round-tripped through Mimi; voice match is WeSpeaker ResNet293-LM against the row's own clip (0 =
  another speaker, 1 = the speaker's other clip):

  | Mode | Broken | Voice match | RTF |
  |---|---:|---:|---:|
  | CosyVoice3 cross-lingual | 0.0% | 0.11 | 0.19 |
  | Qwen3-TTS x-vector | 1.4% | 0.21 | 0.16 |
  | VoxCPM2 reference only | 3.6% | 0.29 | 0.08 |
  | Qwen3-TTS with transcript | 5.0% | 0.31 | 0.16 |
  | VoxCPM2 with transcript | 8.2% | 0.34 | 0.08 |
  | dots.tts with transcript | 8.9% | 0.40 | 0.32 |
  | dots.tts x-vector | 8.2% | 0.43 | 0.20 |

  The user's blind listening on 20 rows (closest voice: VoxCPM2 11, Qwen3-TTS 7, dots.tts 2; the highest voice
  match lost most often, so the embedding ranks modes but does not decide) chose VoxCPM2 with transcript, run
  batched on nano-vllm-voxcpm.

## Which TTS voiced what

- The tranche's English: PhoAudiobook, viVoice, GigaSpeech 2 and YODAS shards 0000–0003 by VoxCPM2 with
  transcript on nano-vllm-voxcpm 2.0.5, at 10 flow-matching steps until 2026-11-08 ~00:40 UTC+7 and 8 after
  (within noise of 10: broken +1.0 point, kept WER median +0.003, voice match unchanged); YODAS from shard 0004
  by VieNeu ([tranche-yodas](tranche-yodas.md#voice)).
- The EN-VI dataset's Vietnamese: VieNeu in MLX on the Mac and on anquachdev's hardware, all 1,835 shards
  ([vi-tts](vi-tts.md)); where `voice.py run en_speech` has run, its broken rows by VieNeu on the box
  ([Vietnamese](#vietnamese)).

## The check

- Every try is heard by Qwen3-ASR-1.7B (`qwen-asr-serve` from env `asr`, `restart.sh asr`; the client
  `asr.Client`, YODAS's ingest's too), its language forced (`language` and `to_language` `en` or `vi`), and is
  broken when its error is over `BROKEN` or its pace (seconds per character of the line) is off `PACE` (0.0636)
  by 2× either way:
  - English: WER under Whisper large-v3's English normalizer, the line unbracketed first (the normalizer deletes
    text in brackets, which scored correct readings of a parenthetical broken), over 0.2;
  - Vietnamese: CER over `filters.spoken` (syllables, numbers written out; `asr.cer`, as ingest scores its ASR),
    over 0.15, the gate's `filters.MAX_CER`. The Mac's voicing ran 0.060–0.068 s a character (medians of
    cv27-00060, libriheavy-large-00012-00103, libriheavy-medium-00100), close enough to English's for one `PACE`.
- A row is voiced once, broken or not: time, not rows, bounds it, and a retry costs more TTS time than its rows
  give back. On six GigaSpeech 2 shards (VoxCPM2), 1, 2 and 3 tries kept 77.1%, 85.8% and 89.0% of rows, and
  0.660, 0.607 and 0.571 h of kept Vietnamese per h of English voiced.
- At most 512 transcript tokens a check (`asr.MAX_TOKENS`): uncapped, greedy decoding looped on an output to the
  model's 65k context past any timeout (one in the first ~8,000); capped, it comes back long and scores broken.
- The server stalls past a 60 s try now and then and recovers within minutes, so a check tries 10 times, 10 s
  apart (`ASR_TRIES`; 3 tries ended a run three times in two days); an HTTP error stops the run at once.
- The server runs FP8 (`--quantization fp8`, vLLM's online FP8; weights 3.87 → 2.55 GiB; `restart.sh asr`,
  2026-11-28): on the voiced rows of YODAS 0000–0001 at 256 in flight it heard 111.2 rows/s against bf16's 80.0
  (1.39×; ~12.5 ms of the GPU a row in bf16, ~9 in FP8), the broken flag agreeing on 98.7% of rows, broken 7.61%
  against 7.66%, kept WER median 0.036 against 0.037. Against bf16 and bf16 again (`asrcheck/` in the records) it
  disagrees per row ~5× as often as bf16 with itself, and every total holds: on the bench's 2,000 voiced rows the broken flag agrees with bf16 on 98.30% (bf16 again: 99.65%), broken 6.65%
  against 6.55%, kept WER 0.0501 against 0.0498. On 5,000 rows of YODAS tar 0030 cut before the gate, with their
  captions, ingest's gate agrees on 98.02% (bf16 again: 99.60%), keeps 75.88% against 76.42% (14.64 against 14.71
  h), CER against the caption 0.116 against 0.120, and the rows both keep 0.0500 against 0.0499. Its one
  systematic difference: it tags sung Vietnamese as Chinese (24 rows of 11 videos, all song lyrics, transcribed
  right; bf16 2), which the gate drops on language.
- The server spends ~92% of its time in decode steps (0.67 s a request against 0.06 s of prefill; ~53
  transcript tokens a row), each mostly a read of its weights, so a bigger batch costs it little more a step.
  Runaway transcripts (to the 512-token cap) are 0.6% of its decode tokens: no lower cap.
- Rejected: Qwen3-ASR-0.6B served 122 requests/s against the 1.7B's 138 and agreed with it on broken on 89% of
  rows (the 1.7B with itself on the Opus round trip: 95%), flagging 3 points more.

## English

`voice.py run <source>` voices each tranche segments shard on the Hub that has its `text_en` and `asr_vi` but no
`en_audio`, except those held out for evaluation (`repo.SOURCES[...].heldout`,
[giga-heldout](sft-evaluation.md#evaluation-sets)); each row from its own Vietnamese clip, as the paper conditions
on the source speaker. An English source (`repo.Source.lang`, [data-40k](data-40k.md)) is voiced the other way by
the same code: its `text_vi` from its English clip into `vi_audio` (`vi_*` columns as `en_speech`'s `vi_check`),
gated on its `asr_en` (`filters.en_gate`).

- Rows not voiced (`en_tries` 0, the other English columns null): those the cache build drops on the Vietnamese
  side alone (`filters.vi_gate` on asr_vi: language, CER over 0.15, a nghìn/triệu/tỷ the transcript lacks; 5.5%
  of GigaSpeech 2's rows), and those whose `text_en` is missing or has nothing speakable. So a shard waits for its
  asr_vi (YODAS's from ingest) as for its text_en part, and a row translation has not filled when the part is
  written (it failed every try) stays unvoiced: start a run once translation is done.
- Still broken after the check: VoxCPM2 0.2–2.2% of PhoAudiobook's rows a shard, ~1.5% of viVoice's, 10.2–11.9%
  of GigaSpeech 2's at 3 tries; VieNeu 6.1–8.7% of YODAS's at 1. On GigaSpeech 2's shard 0, 2,007 of the 2,085
  broken rows fail on WER, 78 on pace; clips under 2 s break most (23%, against 7% from 3 to 8 s), where one
  Vietnamese name the ASR spells otherwise ("Binh Dinh" heard as "Benin") is over 20% of the words. Of 12 sampled,
  5 were that ASR noise and 7 real faults (a word repeated or dropped, a number changed, a Vietnamese clause), so
  the rule stays and the cache drops them (`en_broken`).
- Prompted with the Vietnamese transcript, VoxCPM2 sometimes spoke a Vietnamese clause before the English (~0.05%
  of rows pass the WER check, e.g. pho/00003/00588), so the cache build also drops rows whose `en_asr` has
  Vietnamese letters absent from `text_en` ([tranche-cache](tranche-cache.md#gates)).
- The kept audio is Ogg Opus from 24 kHz (Mimi's rate), which decodes at 48 kHz whatever its input: readers
  resample. VoxCPM2 overshot full scale on 3% of PhoAudiobook rows and 15% of viVoice's (at most 0.23% of
  samples, hard-clipped by the encode).

## Vietnamese

`voice.py run en_speech` checks the EN-VI dataset's Vietnamese, as the Mac voiced it, against its `text_vi` and
voices again the rows it is broken on, from the row's English clip; it reads the dataset's copy in the tranche
repo (`en_speech/train/`, 1,832 shards; the 3 validation shards are evaluation rows, left as they are).

- Each shard's rows are first heard as the dataset holds them (try 0, through the checking processes, a shard
  ahead of the voicer), then those broken, or without audio, voiced once; the better of the two is
  kept. The voicer is the English one's: the same reference cut, denoiser gate and sampling.
- It writes `en_speech/vi_check/<shard>` (id, `vi_audio` as Ogg Opus from 48 kHz where a new try is kept and null
  where the dataset's stays, then of the kept audio `vi_duration_s`, `vi_asr`, `vi_cer`, `vi_tries` (0: the
  dataset's, heard only) and `vi_broken`), pushed to the tranche repo every 30 min; a row without `text_vi` is
  neither heard nor voiced (all null, `vi_tries` 0). Each shard downloads beside the root and is deleted once
  read (~447 GB in all).
- Measured on two shards (2026-11-28, records in `/Volumes/data/hibiki-zero-evals/box-62513802/vieneu-both-2026-11-28/`,
  with clips of the Mac's broken Vietnamese against the box's):

  | Shard | Rows | Broken as the dataset holds them | Fixed by one re-voice | Broken after |
  |---|---:|---:|---:|---:|
  | cv27-00060 | 8,892 | 7.05% | 61% | 2.74% |
  | libriheavy-medium-00100 | 2,617 | 2.06% | 67% | 0.69% |

  Common Voice's ~180–220 rows/s were heard (4.6 s of Vietnamese a row); Libriheavy's ~12.5 s rows were not timed
  apart. The corpus is 1,745 Libriheavy shards (409 GB) and 87 Common Voice (34 GB). In the same run YODAS 0010's
  English came out as the previous code voiced it: 6.40% broken on both, kept WER median 0.031 against 0.032.
- Its consumers: `cache.en_speech --vi-check <copy of en_speech/vi_check>` takes the new audio of the rows re-voiced
  and rejects those still broken or never heard (every train shard needs its part), and records the part in each
  shard's `source`; `cache.noisy` then fetches the same clips for a Vietnamese source
  ([sft-data-caches](sft-data-caches.md#builds), [noisy-source](noisy-source.md)).

## The reference

- A row's reference is its clip trimmed of silence at 30 dB, then its clearest 8 s: the 8 s with the highest HNR
  (`audio/hnr.py`'s `clearest`, starts 0.5 s apart; `engine.reference`), a clip of 8 s or less whole. The SDK takes
  the first 8 s, as every voicing before 2026-12-01 did (the Mac's MLX path still does: [vi-tts](vi-tts.md)).
- Measured 2026-12-01 on the Mac (`/Volumes/data/hibiki-zero-evals/mac/pre-voicing-2026-12-01/refwin.py`): 393
  yodas_en rows of 10–16 s after the trim (2 a video at most), each voiced into Vietnamese by MLX VieNeu from
  three references through the box's reference path (trim, quarter-second buckets, the denoiser under
  `CLEAN_SPREAD_DB`), scored as the curation scores them (voice match against the whole recording, HNR) and by the
  box's broken rule with Whisper large-v3-turbo standing in for Qwen3-ASR. Against the first 8 s, on the rows each
  moved (paired, ± standard error):

  | Reference | Rows moved | Output HNR | Voice match | Broken |
  |---|---:|---:|---:|---:|
  | clearest 8 s (highest HNR) | 73% | +0.25 ± 0.05 dB | +0.003 ± 0.004 | −1.8 ± 1.5 points |
  | densest 8 s (most 25 ms frames within 30 dB of the loudest) | 56% | −0.03 ± 0.05 dB | +0.006 ± 0.004 | +1.4 ± 2.2 points |

  On the clearest's moved rows, outputs under 2 dB HNR went from 1.1% to 0%, under 4 dB from 9.1% to 7.4%, voice
  match under 0.25 from 3.9% to 1.8%. The plan's hope of a closer voice (upstream_3b_plan/01 §5.1) did not show; the
  clarity did. `clearest` takes each frame's autocorrelation once (exactly `hnr_db` of each stretch, matching the
  experiment's choice on all 393 rows), ~5 ms of a loader process a 16 s row.

## Running

- Env `/workspace/envs/vieneu` (`box/envs.sh vieneu`: torch 2.15 + cu134; with `asr` for the server):
  `restart.sh voice` (the 40k run's sources, [data-40k](data-40k.md#state), rerun as shards arrive) or
  `restart.sh voice-en-speech` (to the end). Stop a run by its PID file (`/workspace/logs/voice.pid`,
  `voice-en-speech.pid`), never `pkill -f`: its spawned workers look like vLLM's.
- Disk: a shard the box has no copy of downloads beside the root (`voice.read_once`; plain HTTP, ~140 MB/s, Xet ~5)
  and is deleted once read, and a written shard once pushed (`repo.Pushes(drop=True)`): the 40k run's inputs and
  outputs are ~800 GB ([data-40k](data-40k.md#state)). Later stages read both from the Hub.
- Loading and checking run in spawned processes: as threads their Python held the GIL and starved the GPU loop
  (GPU at 2%). Pools take shares of the container's quota (`cpu_budget()`, cgroup `cpu.max`, not `nproc`): the
  loader a quarter (`LOADER_SHARE`). One ASR API process featurizes ~11 requests/s, so the server runs a third of
  the quota's worth.
- The box's container allows 6,656 threads: ffmpeg defaults to a decoder thread per host CPU, so PyAV codecs get
  `thread_count = 1`; PyAV's `AudioResampler` holds a thread per host CPU while it lives (4,075 threads from 20
  decoding threads), so `voice.py` decodes without it (`training.audio.decode`, the cache build's decoder); its
  Opus encoder (`training.audio.decode.encode_opus`) builds one too, so a semaphore shared by the checking
  processes lets 4 encode at once (`OPUS_AT_ONCE`).
- A crashed run drops its queued checks, so its GPU memory frees within minutes, except behind a check still
  trying a stalled server (up to `ASR_TRIES` × ~70 s): a hung server surfaces ~20 min after it hangs, one that
  refuses connections at once.
- At start-up the denoiser compiles its 32 lengths in ~80 s from Inductor's cache (~14 min cold; the cache is per
  torch version) and the codec in ~45 s; VieNeu loads and captures its frame in 10 s.

## In production

`voice.py` runs the `Voicer` of `vieneu/engine.py`, streamed:

- The loader's processes trim, cut and resample each shard's references and phonemize its lines a shard ahead:
  217 rows/s with 4 processes. A shard's references are ~17 GB (8 s at 44.1 kHz in float32 a row), so the next
  shard starts loading only once the voicer starts on the one before: two at most (holding three filled the
  box's 127 GB and the run was killed).
- Enrolment is streamed: the voicer takes a shard's rows 256 at a time (`ENROL_PIECE`), shortest references
  first, enrolling each piece as it takes it and dropping its references, so the frames and the checks keep
  running between pieces. Enrolling a whole shard at once held the frames for 128–156 s a shard (~30% of its
  time), with the ASR idle. A reference under one 0.25 s bucket is padded with silence to one, so the 32 compiled
  lengths cover them all.
- The SDK's own onnxruntime denoiser and speaker encoder, built by its constructor, are dropped (each holds a
  thread per core); PyTorch runs with expandable segments, as the bench did.
- Rows enter as slots free (`SLOTS` 512), from a queue of 512 chunks whose prompt embeddings a thread builds
  ahead. A chunk made again (too short, or suspected of babble) goes to the queue's front. Chunks are decoded once
  512 wait, sorted by length into batches of 64, or all that wait once nothing generates.
- The checks: 32 processes (`CHECKERS`), each hearing 8 rows at once on threads (`CHECK_ROWS`), so 256 requests
  are in flight, the server's `--max-num-seqs` (fixed, not a CPU share: they are requests, not CPU work). With 32
  in flight the checks fell ~5,000 rows behind the voicer (~40 rows/s); with 256 they keep up.
- End to end (2026-11-28, box 62513802; `voice.run` on YODAS shards 0000–0001, 21,930 rows, ~100 h of English,
  beside the ASR server under MPS, nothing pushed, `prod_e2e.py` in the records; timed from the voicer's start-up,
  compiles out, to the last shard written): 36.6 rows/s, 602× real time, still broken 7.3% and 8.5%; with 32
  requests in flight 32.2 rows/s (532×). The run is the GPU's (~97% busy, ~440 W): the voicer needs ~17 ms of it
  a row (58.3 rows/s alone) and the bf16 ASR ~12.5 ms, ~34 rows/s back to back; MPS overlaps a little more. The
  voicer's main process peaked at ~40 GB (the rows waiting for checks, two shards' references). So 20k h of YODAS
  rows take ~33 5090-hours.

## Optimizing VieNeu

- The bench: 2,000 random rows of YODAS shard 0000 that VoxCPM2 voiced in production (7.6 h of Vietnamese clips),
  each cloned from its own clip to speak its `text_en`, alone on the GPU, timed from clips in memory to waveforms
  (load, compiles and warm-up excluded), in rows/s since VieNeu says the same lines ~12% longer. Scored as
  production checks a row: VoxCPM2's outputs rescored this way agree with their stored `en_broken` on 99.2% of rows
  (3.9% broken against 3.65%). Voice match is the bake-off's WeSpeaker ResNet293-LM cosine against the row's own
  Vietnamese clip; UTMOS22 strong (SpeechMOS) stands in for naturalness. Broken rows differ by sampling noise
  (±0.6 points on 2,000 rows), so a lever that changes the output is kept only within the bench's noise on all
  four scores, and every speed-up was scored before it counted.
- Records (scripts, logs, scores, every output as 64 kbps Opus) in `/Volumes/data/hibiki-zero-evals/box-62513802/`:
  `ttsbench-2026-11-26/` (the candidates), `ttsbench-opt-2026-11-26/` (the first fast path), and
  `ttsbench-5090opt-2026-11-28/` (`vbench.py` times the production `Voicer`'s stages; `prod_e2e.py`, `asr_ab.py`,
  `asrcheck/`, `listen/`).
- VoxCPM2 optimized, the comparator (its VAE compiled in fp16, its LM in nano-vllm's CUDA graphs, 100% busy at
  515–535 W): 11.29 rows/s at production's 8 steps and 512 concurrent, 11.45 at 768; fewer steps broke more rows
  (6: 5.8%, 4: 14.6%, against 3.8%), and without CFG rows never stopped.
- The production `Voicer` on the bench, each step adding to the one above:

  | Step | Rows/s | Real time | Broken | Kept WER | Voice match | UTMOS |
  |---|---:|---:|---:|---:|---:|---:|
  | the SDK's batch engine, enrolment on the CPU in ONNX (1.3 s a clip) | 0.77 | | 7.1% | | 0.604 | 3.18 |
  | the code before this round (torch 2.8) | 29.6 | 485× | 7.3% | 0.035 | 0.594 | 3.19 |
  | torch 2.15 + cu134, the speaker fbank on the GPU, the frame's attention in Triton, MOSS whole and compiled | 50.2 | 827× | 7.3% | 0.032 | 0.593 | 3.19 |
  | the denoiser's instance norms by axis | 52.4 | 861× | 6.9% | 0.034 | 0.591 | 3.19 |
  | clean references skip the denoiser, the encode at one shape | 58.3 | 962× | 7.2% | 0.035 | 0.595 | 3.18 |
  | rejected: 5 s references (`REF_S`) | 69.5 | 1,145× | 6.9% | 0.035 | 0.572 | 3.19 |
  | rejected: 5 s references and the gate | 76.8 | 1,262× | 7.0% | 0.035 | 0.575 | 3.19 |

  Paired against VoxCPM2 on rows neither broke, voice match −0.0909 ± 0.0024 for the code before this round, −0.0901 with the gate,
  −0.1130 with 5 s references: those lose 0.02 of voice match, ~9 standard errors. At 58.3 rows/s (34.3 s):
  denoise 11.2 s, speaker encoder 1.7, codec encode 1.4, admission 2.4, frames 7.6, decode 6.8; peak 13.0 GiB
  allocated.
- What each lever does (all in production):
  - Enrolment on the GPU: the SDK's ONNX denoiser and speaker encoder in PyTorch (`onnx_graph.py`: on the speaker
    encoder cosine ≥ 0.99997 to onnxruntime, on the denoiser bit-exact to the bench's runner), its Kaldi fbank
    batched on the GPU (`training/audio/kaldi.py`, shared with the WeSpeaker scores: 0.019 ms a clip, embeddings at
    cosine 0.999999 to the SDK's kaldi-native-fbank), clips trimmed to whole 0.25 s and batched by length (81% are
    the full 8 s). Without the denoiser at all VieNeu breaks 11.9% against 6.8%: it stays.
  - The gate (`CLEAN_SPREAD_DB`): a reference whose 20 ms frame levels spread at least 40 dB (95th minus 10th
    percentile, `engine.level_spread`) is clean enough to skip the denoiser: ~30% of YODAS's. Chosen before its run
    from the bench's runs with and without the denoiser, each row taken from the run the gate would pick: broken
    6.75% against 6.80%; past ~40% skipped, broken rows grow.
  - The denoiser compiled: onnx2torch's modules read shapes from tensors, which Dynamo cannot trace, so
    `onnx_graph.py` plans the graph's shape arithmetic in NumPy for each input shape and compiles the tensor ops:
    21.3 → 8.9 ms a clip in fp16 (68 dB from fp32), a graph per reference length (32), batches padded to 16 with
    copies (instance norms keep clips apart). Its 40 InstanceNorms as fp32 sums reduced one axis at a time
    (`onnx_graph.instance_norm`; Inductor reduces `F.instance_norm`'s 841 × T plane in one block a channel):
    8.0 → 7.2 ms a clip. It compiles in Inductor's default mode: `max-autotune-no-cudagraphs` ran 8.9 → 7.4 ms a
    clip (4% on the bench) but its first compile takes ~54 min for the 32 lengths.
  - MOSS decode and encode run whole: every attention layer of the codec is causal with a window (4–10 s), which
    `engine.window_attention` runs through `flex_attention` with a sliding-window block mask, and both paths are
    compiled. The SDK's whole batch decode builds a dense T² bias and runs out of memory, and its chunked
    `batch_decode` (2 s chunks) ran 4.60 s a 512 chunks against 0.60 s now, 54.6 dB from fp32's one-row decode
    (bf16 41). Encode 98 → 35 ms for 64 references, 98.4% of the codes equal; in fp16 3.13 → 1.51 ms a clip,
    97.9% of codes as fp32's (codebook 0 99.9%; bf16 76%).
  - Shapes: Dynamo specializes a batch of one and a codec stage that fits one flex_attention block (under 33 code
    frames), and each such shape recompiles for 25–50 s. So the encode runs at one static shape (64 references
    padded to 8 s; causal layers keep the padding out of real frames), and decode batches pad to at least two rows
    and 33 frames (`DECODE_MIN_FRAMES`).
  - Continuous batching (`frame.py`): the SDK's fused CUDA-graph frame (`vieneu.v3_turbo_serve.fused`, its
    repetition penalty on the GPU inside it) with each row's own cache position, frame counter and repetition
    window, a finished row's slot refilled; the SDK's static batches run to their longest row (37% of row-frames
    real). Graph-captured writes need device tensors: a host scalar fails capture ("operation not permitted when
    stream is capturing"). 512 slots ran 3% faster than 256, 4% than 768.
  - The frame compiled: each layer's projections, norms, rotary and MLP, and the acoustic decoder with its sampling
    (attention as math), through Inductor; the cache writes stay eager, since compiling the whole frame copies the
    1.5 GB cache and runs out of memory. The top-k-first sampler draws from the 25 top-k values, the SDK's
    distribution without its sort over 1,024 codes. 10.1 → 6.0 ms a frame at 256 slots, 9.9 ms at 512.
  - The backbone's attention (`training/decode_attention.py`): a Triton kernel over each slot's live keys only, a
    program per slot and KV head, its 3 query heads padded to `tl.dot`'s 16 rows; the SDK's attends all 1,024
    positions under a mask. 0.404 → 0.170 ms a layer, the frame 9.7 → 6.0 ms at 512 slots. The SDK's prompt cache
    is left-padded: `SlotBackbone.load` (`frame.py`) moves each row's keys to its slot's start in one gather.
- No gain: two processes on the GPU (25.5 rows/s against one's 27.8: without MPS they take turns), a second CUDA
  stream beside the frames (overlaps ~25% of the shorter stage), denoiser batches of 32, `cudnn.benchmark`, longer
  decode chunks or bigger decode batches, and TensorRT 11.5 for the denoiser (fp16 no faster than the compiled
  graph and its output wrong, −0.1 dB from fp32).
- Open: the speaker encoder compiled in fp16 (0.59 → 0.18 ms a clip, 1.6 s of a bench run, but 32 more compiled
  shapes); the frame's sampler and prefill (~0.7 ms a frame); FP8 or NVFP4 frames and denoiser (not tried); checks
  that verify `text_en` as a draft in one forward pass, and vLLM past 0.14 (`qwen-asr` pins it), both needing an
  in-process vLLM (the server's HTTP API builds the prompt itself). The ~2,000× end to end once projected (~122
  rows/s, ~8.2 ms of the GPU a row) is past them all: the voicer needs ~17 ms a row and the ASR's check alone
  ~12.5 (FP8 ~9), over that whole budget.
