# VieNeu TTS both ways

Read when touching `training/tranche/voice.py`, its engine `training/tranche/vieneu/` (`engine.py`, `frame.py`,
`onnx_graph.py`; its attention kernel `training/core/model/decode_attention.py`), `training/tranche/asr.py` or the `vieneu` and
`asr` envs of `training/launch/box/envs.sh`; voicing a row in its own speaker's voice on the box, either way (the
tranche's English targets, or the EN-VI dataset's Vietnamese); speeding up VieNeu or its ASR checks; or weighing
another TTS against it.
Back to [CONTEXT.md](../../CONTEXT.md) · part of [real-vi-tranche](real-vi-tranche.md) · [Choice](#choice) ·
[Which TTS voiced what](#which-tts-voiced-what) · [The check](#the-check) · [English](#english) ·
[Vietnamese](#vietnamese) · [The reference](#the-reference) · [Running](#running) · [In production](#in-production) · its speed:
[vieneu-speed](vieneu-speed.md)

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
  denoiser; `listen/` in the [records](vieneu-speed.md)): "my listen test is good" (2026-11-28).
- The candidates for it, each from its SDK, on the bench's 2,000 rows ([method](vieneu-speed.md)); paired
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
- No gain beside the voicer: 512 sequences at 0.35 of the GPU, with 512 checks in flight. Alone it heard 201.5
  rows/s against 256's 186, but under MPS with the voicer yodas_en's bench ran 64.5 rows/s against 64.1
  (2026-12-07, [in production](#in-production)).
- Rejected: Qwen3-ASR-0.6B served 122 requests/s against the 1.7B's 138 and agreed with it on broken on 89% of
  rows (the 1.7B with itself on the Opus round trip: 95%), flagging 3 points more.

## English

`voice.py run <source>` voices each tranche segments shard on the Hub that has its `text_en` and `asr_vi` but no
`en_audio`, except those held out for evaluation (`repo.SOURCES[...].heldout`,
[giga-heldout](sft-evaluation.md#evaluation-sets)), which `--heldout` voices alone for the
[validation cache](tranche-cache.md#the-validation-cache); each row from its own Vietnamese clip, as the paper conditions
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
  the rule stays: `en_broken` marks them, and the curation drops them from the direction the TTS is the target of
  ([curation](curation.md#the-40k-caches); the caches before the 40k run dropped them).
- VieNeu's broken rows by cause (2026-12-07, box 64380350, `bench2.py`, `causes.py` and `ends.py` in
  `/Volumes/data/hibiki-zero-evals/box-64380350/voice-broken-2026-12-07/`): of yodas_en 0100's 6,144 voiced
  rows (Vietnamese) 5.0% broken, ~45% of them with the first word wrong and ~40% a repeated tail (3+ words more);
  of 5,039 yodas2 rows (English) 15.8%, half with the first word wrong, often a Vietnamese name. On yodas2 3.4% of
  voiced rows are broken by names alone, the rest of the line right; the plan's CER fallback would keep 1.3%.
  - The chunk's end at `EOS_P` ([In production](#in-production)) cut the repeated tails and overruns.
  - No help: sampling temperature 0.6 (as 0.8) or 0.4 (8.1% broken, more repeats); 0.32 s of silence after the
    reference's codes, so generation starts past a pause (first word wrong 7.8 → 6.2% of yodas2's rows, but
    repeated tails 2.4 → 3.0%: net within noise). Seven unchanged runs of the yodas_en rows broke 4.57–5.40%.
- Prompted with the Vietnamese transcript, VoxCPM2 sometimes spoke a Vietnamese clause before the English (~0.05%
  of rows pass the WER check, e.g. pho/00003/00588), so rows whose `en_asr` has Vietnamese letters absent from
  `text_en` are dropped too: by the cache build before the 40k run, by the curation since
  ([tranche-cache](tranche-cache.md#gates)).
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

- A row's reference is its clip trimmed of silence at 30 dB, then its clearest 6 s (`REF_S`): the 6 s with the highest
  HNR (`core/audio/hnr.py`'s `clearest`, starts 0.5 s apart; `engine.reference`), a clip of 6 s or less whole; 8 s until
  2026-12-07 (the table below). The SDK takes the first 8 s, as every voicing before 2026-12-01 did (the Mac's MLX
  path still does: [vi-tts](vi-tts.md)).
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
- Shorter references voice faster and match the voice less (2026-12-07, box 64380350, `bench2.py` beside the ASR
  under MPS, with `EOS_P`, against 8 s on the same rows; records in
  `/Volumes/data/hibiki-zero-evals/box-64380350/voice-broken-2026-12-07/`). Each shortens enrolment (the denoiser's
  work, [vieneu-speed](vieneu-speed.md#enrolment-in-production)) and the prompt. Voice match is `score2.py`'s
  cosine to the row's own clip (~0.49 on yodas_en, ~0.59 on yodas2):

  | `REF_S` | yodas_en rows/s | Voice match | yodas2 rows/s | Voice match | Broken | HNR |
  |---|---:|---:|---:|---:|---|---|
  | 7 s | +5.4% | −0.0043 ± 0.0008 | +2.8% | −0.0013 ± 0.0008 | as 8 s | +0.02–0.04 dB |
  | 6 s | +17.8% | −0.0093 ± 0.0008 | +15.2% | −0.0055 ± 0.0009 | yodas2 +0.9 ± 0.5 points | +0.06–0.07 dB |

  The user chose 6 s (2026-12-07): the 40k run from yodas_en 0078 on ([data-40k](data-40k.md#state)); on
  yodas_en 0100's bench rows 73.1 and 70.0 rows/s (8 s: 61.3–62.7).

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
  decoding threads), so `voice.py` decodes without it (`training.core.audio.decode`, the cache build's decoder); its
  Opus encoder (`training.core.audio.decode.encode_opus`) builds one too, so a semaphore shared by the checking
  processes lets 4 encode at once (`OPUS_AT_ONCE`).
- A crashed run drops its queued checks, so its GPU memory frees within minutes, except behind a check still
  trying a stalled server (up to `ASR_TRIES` × ~70 s): a hung server surfaces ~20 min after it hangs, one that
  refuses connections at once.
- At start-up the denoiser compiles its 32 lengths in ~80 s from Inductor's cache (~14 min cold; the cache is per
  torch version) and the codec in ~45 s; VieNeu loads and captures its frame in 10 s.

## In production

`voice.py` runs the `Voicer` of `vieneu/engine.py`, streamed:

- The loader's processes phonemize a shard's lines as it loads, and trim, cut and resample its references a
  window at a time (`References`, `REF_WINDOW` 2,048 rows, ~1.7–2.2 GB, `REF_S` at 44.1 kHz in float32 a row): the
  first window as the shard loads, each next one as the voicer takes the one before. The next shard loads once the
  voicer opens the one before, so three windows are held at most, whatever a shard's size. Whole shards' references
  (~17 GB a 13k-row shard) needed ~100 GiB of RAM: yodas 0023's 19,294 grew the voicer's process to 30.5 GiB and
  the run was killed out of memory on box 64380350's 58 GiB. Windowed, yodas 0023–0025 (19–23k references a
  shard) voiced with the box's anonymous memory at 42.7 GiB at most (2026-12-06).
- A shard's rows are voiced in the order of their clips' lengths (`prepare`), so a window's references share few
  lengths and fill the denoiser's batches.
- Enrolment is streamed: the voicer takes a window's rows 1,024 at a time (`ENROL_PIECE`), shortest references
  first, enrolling each piece as it takes it, so the frames and the checks keep running between pieces. In a
  piece, each length's references go through the denoiser and the speaker encoder together, each resampled on
  the CPU's threads as soon as it is clean while the GPU denoises the next batch, then the codec encodes 64 of
  any length at a time ([vieneu-speed](vieneu-speed.md#enrolment-in-production)). Enrolling a whole shard at
  once held the frames for 128–156 s a shard (~30% of its time), with the ASR idle. A reference under one 0.25 s
  bucket is padded with silence to one, so the 32 compiled lengths cover them all.
- The SDK's own onnxruntime denoiser and speaker encoder, built by its constructor, are dropped (each holds a
  thread per core); PyTorch runs with expandable segments, as the bench did.
- Rows enter as slots free (`SLOTS` 512), from a queue of 512 chunks whose prompt embeddings a thread builds
  ahead. A chunk made again (too short, or suspected of babble) goes to the queue's front. Chunks are decoded once
  512 wait, sorted by length into batches of 64, or all that wait once nothing generates.
- A chunk ends at the first frame whose end token has at least `EOS_P` (0.3) of the text head's probability,
  argmax or not (`frame.acoustic_frame`; the SDK ends on the argmax alone). On the bench's rows (2026-12-07,
  [the check](#the-check)): yodas_en broken 5.0 → 4.3%, 3+ extra words 1.7–1.9 → 1.2% of rows, slow 0.62 →
  0.46%; yodas2 15.8 → 14.9%, kept rows/s +3% (kept rows 0.9% shorter). No line end lost: the last word is
  missing from 6.1% of transcripts against the unchanged runs' 6.4–6.8% (yodas2 8.2 against 8.4%); voice match
  and HNR within noise.
- The checks: 32 processes (`CHECKERS`), each hearing 8 rows at once on threads (`CHECK_ROWS`), so 256 requests
  are in flight, the server's `--max-num-seqs` (fixed, not a CPU share: they are requests, not CPU work). With 32
  in flight the checks fell ~5,000 rows behind the voicer (~40 rows/s); with 256 they keep up. A checker loads
  transformers without torch (`USE_TORCH=0`), for Whisper's normalizer alone: 169 MB a process against 705, the
  32 ~5 GiB (2026-12-06).
- The ASR server and the voicer share the GPU under MPS, whose daemon `restart.sh` starts for both: time-sliced,
  the two made exactly the sum of their times alone, under MPS 8% more. On yodas_en 0100's 6,144 rows (every
  third; `bench2.py` in `/Volumes/data/hibiki-zero-evals/box-64380350/voice-broken-2026-12-07/`): the voicer alone
  80.9 rows/s (GPU 75% busy), the FP8 ASR alone 186, the two time-sliced 57.1 (12.4 + 5.4 ms a row), under MPS
  61.8 (GPU 85%, 371 W); vLLM's `--async-scheduling` added nothing either way (2026-12-07).
- End to end (2026-11-28, box 62513802; `voice.run` on YODAS shards 0000–0001, 21,930 rows, ~100 h of English,
  beside the ASR server under MPS, nothing pushed, `prod_e2e.py` in the records; timed from the voicer's start-up,
  compiles out, to the last shard written): 36.6 rows/s, 602× real time, still broken 7.3% and 8.5%; with 32
  requests in flight 32.2 rows/s (532×). The run is the GPU's (~97% busy, ~440 W): the voicer needs ~17 ms of it
  a row (58.3 rows/s alone) and the bf16 ASR ~12.5 ms, ~34 rows/s back to back; MPS overlaps a little more. The
  voicer's main process peaked at ~40 GB (the rows waiting for checks, two shards' references). So 20k h of YODAS
  rows take ~33 5090-hours.
