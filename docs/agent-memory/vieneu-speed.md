# Optimizing VieNeu

Read when speeding up the production voicer (`training/tranche/vieneu/`: `engine.py`, `frame.py`, `onnx_graph.py`;
its attention kernel `training/core/model/decode_attention.py`) or judging a lever against its bench: what each lever does,
what gave nothing, what is open. Back to [CONTEXT.md](../../CONTEXT.md) · part of [tranche-tts](tranche-tts.md),
which owns running it.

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
    batched on the GPU (`training/core/audio/kaldi.py`, shared with the WeSpeaker scores: 0.019 ms a clip, embeddings at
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
    padded to `REF_S`; causal layers keep the padding out of real frames), and decode batches pad to at least two rows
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
  - The backbone's attention (`training/core/model/decode_attention.py`): a Triton kernel over each slot's live keys only, a
    program per slot and KV head, its 3 query heads padded to `tl.dot`'s 16 rows; the SDK's attends all 1,024
    positions under a mask. 0.404 → 0.170 ms a layer, the frame 9.7 → 6.0 ms at 512 slots. The SDK's prompt cache
    is left-padded: `SlotBackbone.load` (`frame.py`) moves each row's keys to its slot's start in one gather.
- <a id="enrolment-in-production"></a>Enrolment in production (2026-12-06, box 64380350, records in
  `/Volumes/data/hibiki-zero-evals/box-64380350/voice-enrol-2026-12-06/`): `voice.run` end to end on the first
  6,144 voiced rows of yodas 0023 and 0024 beside the FP8 ASR server, nothing pushed (`voice_bench.py`), in rows/s
  from the voicer's start-up to the last shard written. Windowed references and serial enrolment ran 53.3 rows/s,
  the GPU 88% busy at 370 W of the host's 431 W cap, enrolment 151 s of 230 (denoiser 92, speaker encoder 19,
  soxr 18, codec encode 12). Each on the one before: soxr on 8 threads (53.7), each reference resampled as soon
  as it is clean while the GPU denoises the next batch and the encode in full batches of mixed lengths (54.6),
  rows in the order of their clips' lengths (55.0; the denoiser's batches 763 → 719 for 9,932 clips), pieces of
  1,024 against 256 (56.6; 697 batches): +6%, enrolment 117 s. Its outputs are unchanged: on 1,024 references
  every speaker embedding and code came out bit-equal to the code before.
  - The bound is the GPU's work, the ASR's included: generation grew 80 → 101 s as enrolment shrank, since the
    checks had used the GPU while enrolment worked the CPU. Only work taken off the GPU, or the ~11% it idles,
    moves the run.
  - No gain: enrolment on its own thread beside the frames. On the default stream 53.0 (admission 18 → 147 s:
    the two queue on one stream); the denoiser alone on its own stream 46.2 (the frames starved for the GIL and
    the GPU); the whole enrolment on its own stream crashed with an illegal memory access 12 s in (not under
    `CUDA_LAUNCH_BLOCKING`).
  - No gain: enrolment in a process of its own beside the voicer and the ASR, under MPS (2026-12-07, `bench2.py` in
    `/Volumes/data/hibiki-zero-evals/box-64380350/voice-broken-2026-12-07/`): windows of 1,024 references sent to
    an enrolling process two or four ahead ran yodas_en 0100's 6,144 rows at 63.5–64.0 rows/s from the first row,
    as inline (64.0), the GPU ~87% busy at ~384 W. With enrolment's results replayed (none done) the same rows ran
    84.1, the GPU 72% busy at 310 W: enrolment's GPU energy (~2.2 J of a row's ~5.9) is that 31%, and at the
    host's 431 W cap there is no room to overlap it. Only less enrolment work moves the run.
  - Slower: the speaker encoder on the CPU's threads (the SDK's ONNX in onnxruntime, one thread a run, on the
    voicer's 8 soxr threads; 2026-12-07, `bench2.py` at 6 s references, records in
    `/Volumes/data/hibiki-zero-evals/box-64380350/voice-ref6-spk-2026-12-07/`). On the GPU it is ~0.6 ms of a row's
    ~15; on a core ~47 ms a 6 s reference, which the run's other CPU work leaves no room for: yodas_en 0100's 6,144
    rows ran 55.3 and 55.9 rows/s against 73.1 and 70.0 on the GPU, runs alternated, enrolment 57–58 s against
    34–35, the GPU 64% busy at 293 W. Its embeddings matched (cosine ≥ 0.99995) and the codes were bit-equal.
- No gain: two processes on the GPU (25.5 rows/s against one's 27.8: without MPS they take turns), a second CUDA
  stream beside the frames (overlaps ~25% of the shorter stage), denoiser batches of 32, `cudnn.benchmark`, longer
  decode chunks or bigger decode batches, and TensorRT 11.5 for the denoiser (fp16 no faster than the compiled
  graph and its output wrong, −0.1 dB from fp32).
- Open: the denoiser's last batch of each length in a piece is padded (11% of its batches' rows); the speaker
  encoder plans each new batch shape eagerly (~60 ms each, 111 in the bench, fewer as a run sees them all);
  the speaker encoder compiled in fp16 (0.59 → 0.18 ms a clip, 1.6 s of a bench run, but 32 more compiled
  shapes); the frame's sampler and prefill (~0.7 ms a frame); FP8 or NVFP4 frames and denoiser (not tried); checks
  that verify `text_en` as a draft in one forward pass, and vLLM past 0.14 (`qwen-asr` pins it), both needing an
  in-process vLLM (the server's HTTP API builds the prompt itself). The ~2,000× end to end once projected (~122
  rows/s, ~8.2 ms of the GPU a row) is past them all: the voicer needs ~17 ms a row and the ASR's check alone
  ~12.5 (FP8 ~9), over that whole budget.
