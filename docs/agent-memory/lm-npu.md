# The LM on the Neural Engine

Read when touching `inference/coreml/lm_step.py`, `inference/coreml/export_lm_coreml.py`,
`inference/coreml/coreml.py`, `inference/swift/Sources/HibikiCore/NeuralLM.swift` or
`NeuralLM+Host.swift`, or when running the phone LM or the 3B on an NPU.
Mimi's own Core ML models are in [mimi-npu](mimi-npu.md).
Back to [CONTEXT.md](../../CONTEXT.md) · [Export](#export) · [Runtime](#runtime) ·
[Precision](#precision) · [Speed](#speed) · [Depformer slices](#depformer-slices) ·
[The 3B](#the-3b) · [Next](#next)

```text
convert_mlx.py (bf16) ─► lm_step.py (PyTorch, fp32) ─► export_lm_coreml.py --bits 6 ─► model dir ─► NeuralLM (Swift, ANE)
                                                         lm-trunk.mlmodelc   main transformer + text head, KV cache as state
                                                      or lm-trunk-0, -1 …    the same in chunks of ≤ 14 layers (the 3B)
                                                         lm-heads.mlmodelc   16 codebook heads
                                                      or lm-depformer.mlmodelc  every depformer slice + top-k sampling
                                                      or lm-depformer-0, -1 …   the same in chunks of slices (the 3B)
                                                         lm-depformer-embeddings.bin, lm-embeddings.bin
```

## Export

- Three audio heads (`audio_heads` in the config), one call a frame each: the parallel-heads
  student's ([student-heads](student-heads.md); user, 2026-11-16: "i will do parallel head then
  we can consider this"), `depformer_parallel`, a depformer whose last slice emits the last
  `parallel_codebooks` at once ([Depformer slices](#depformer-slices)), and moshi's depformer, a
  slice a codebook (no `audio_heads`: the 3B, [The 3B](#the-3b)). The Swift runtime runs only
  these Core ML LMs: `HibikiConfig.validate` refuses a directory without `lm_coreml`.
- A depformer's slices share weights as its schedule says
  (`depformer_weights_per_step_schedule`: the 3B's codebooks 8–15 run slice 8's transformer and
  input linear, each with its own input table, output head and output LayerNorm). The bf16
  staging copies them to every slice; `DepformerStep` holds a slice's tensor once where it equals
  its schedule-mate's (`torch.equal`), so sharing cannot change the math.
- The trunk is one model of at most `TRUNK_CHUNK_LAYERS` (14) layers, or chunks of them in order
  (`lm_coreml.trunk`, names without `.mlmodelc`; one `lm-trunk` where it is absent), each with its
  own KV state; a chunk before the last returns the residual stream (`residual`), the next one's
  `x`. Why 14: the students' 14-layer trunk (738 MB at 6 bits) runs on the A15's Neural Engine,
  and iOS keeps a Neural Engine model to ~1 GB of weights (Apple's ml-stable-diffusion splits its
  UNet for iOS for it), which the 3B's 28 layers (1.4 GB) pass.
- `lm_step.load` returns the bf16 weights; each module holds its own in fp32 (the 3B's 15 GB of
  fp32 at once would crowd the Mac).
- `lm_step.py` reads the bf16 staging (MLX weight names) and holds the step as fixed-shape PyTorch,
  one frame per call. `Trunk`: x [1, 2048] → hidden, text logits. Its KV cache is Core ML state
  (iOS 18), a ring of `context` (3,000) slots per layer, fp16, 172 MB (sizes here in 10^6 bytes). Frame t writes slot t mod
  3,000 and attends to the frames t − 2,999 .. t, as moshi trains. The host computes the RoPE
  tables (angles in Double, rounded straight to fp16), the slot and the mask (`Inputs.at`, as
  `NeuralLM` does), so positions never enter fp16 arithmetic.
  `Heads`: hidden + `text_emb[sampled text]` → [16, 2048] logits, the text sampled on the host
  between the two calls, as `inference.core.lm`'s `ParallelHeads`. `DepformerStep`: hidden + slice 0's
  embedding of the sampled text + Gumbel noise [16, 2048] → the 16 codebooks, every slice in one
  graph, each sampling its codebook and embedding it for the next, as `inference.core.lm`'s
  `DepFormer.sample` ([Depformer slices](#depformer-slices)).
- The heads are 16 separate matmuls: one [2048 → 32,768] matmul ran on the CPU (compute plan), the
  16 run on the Neural Engine. The embedding gathers stay on the host (465 MB fp16, memory-mapped,
  one row from each of 33 tables a frame), since gathers are CPU ops in Core ML.
- Fed the MLX runtime's own inputs, `lm_step` in fp32 matches MLX bf16's argmaxes ([Precision](#precision)).
- `python -m inference.coreml.export_lm_coreml MODEL_DIR OUT_DIR --bits 6` writes a model
  directory (converted and palettized by `coreml/coreml.py`): both models compiled,
  the tables, the tokenizer and Mimi checkpoint, and the config with `lm_coreml: {bits}` in place
  of `moshi_name`. A model with the direction table ([upstream-sft](upstream-sft.md#direction))
  adds `lm-direction.bin`, each entry as moshi's `lut` sums it into every frame's input
  (`output_proj(embed[d])`, [2, 2048] fp16), its names in `lm_coreml.direction`; the host adds the
  chosen row to the summed embeddings, so the Core ML models are as without it. Mimi's decoder comes from `export_mimi_coreml.py`
  ([README](../../inference/swift/README.md#core-ml-lm)). A `depformer_parallel` model exports
  `lm-depformer.mlmodelc` (`DepformerStep`, `depformer_top_k` recorded in `lm_coreml`) and slice
  0's table in `lm-depformer-embeddings.bin`; past 24 layers of distinct weight sets, chunks of
  slices named in `lm_coreml.depformer`, each passing the next its keys, values and input
  embedding ([The 3B](#the-3b)). `--bits` (4 or 6; `--audio-bits` the audio head's, `--ffn-bits` the SwiGLU ones', 3 too: [qat-3b](qat-3b.md#method)) palettizes weights over
  65,536 elements by k-means (every heads-student weight is over 1M; a 512-wide slice's are not, so
  the threshold was 1M until 2026-11-27), one table of 2^N entries per 16 output channels: trunk
  1,958 → 738 MB (491 MB at 4 bits), heads 134 → 51 MB. It takes ~15 min on one core. Compute plan
  of the 6-bit models: all trunk ops (2,754 with chunked attention), all 18 head ops, and all depformer ops
  (the 4-bit 3B's chunks with the counting top-k: 1,055, 1,081 and 2,133) run on the M4 Pro's Neural Engine with 0
  CPU ops (the A15 ran `topk` on its CPU). A model trained against these tables is snapped onto them first
  ([phone-student](phone-student.md#palettization)); each model's palettization prints how many weights its tables
  give back exactly, `palettized N weights to B bits: K exact` (all N for a snapped model: [qat-3b](qat-3b.md#export)).

## Runtime

- `NeuralLM` is what the delayed streams (`Generator.swift`) drive. It samples as
  `lm_gen_config` says, and `Translator.seed` seeds it. It calls the trunk's chunks in turn
  (`lmTrunkMs` is their sum).
- `NeuralLM.start` runs the frame on a serial queue and returns a wait, so the driving thread
  encodes and decodes Mimi meanwhile. The host part of a frame:
  - the 33 embedding rows summed in fp32 with Accelerate (scalar loops took 1.2 ms on the M4 Pro);
  - the text sampled on the CPU (`Sampler` on `[Float]`: exactly k kept, by quickselect, the first
    of any tied with the k-th, as MLX's argpartition keeps k; `SplitMix64`);
  - its `text_emb` row copied to the heads, and the 16 codebooks sampled;
  - or, for `depformer_parallel`, slice 0's table row copied in and the Gumbel noise filled from
    a 65,536-entry quantile table, pre-scaled by the temperature (4 lookups per `SplitMix64`
    call; zeros at temperature 0); the depformer's call is timed as `lmHeadsMs`.
  The same seed does not reproduce MLX's tokens: the generators differ.
- `Translator.step` encodes before it decodes: the Core ML LM holds the Neural Engine at the
  start of its frame, and a Mimi decode queued behind it left the CPU idle (M4 Pro: frame 26 →
  18.5 ms).
- `--lm-units ane|gpu|cpu|all` (CLI, app) places the Core ML LM; `ane` by default. `bench` and
  the app log its time per frame (`lmTrunkMs`, `lmHeadsMs`, `lmHostMs`).
- Mimi encodes on the GPU, which the LM leaves idle: the frame holds flat where the CPU's encode
  slows it ([Speed](#speed); user, 2026-11-21;
  [swift-runtime](swift-runtime.md#mimis-encoder) for its kernels).

## Precision

Teacher-forced on the MLX runtime's own steps: 695 frames of 4 FLEURS dev clips (2 each way,
`student_heads14_cb16` update 16,000, 2026-11-20; rebuilt 2026-11-25 as
`/Volumes/data/hibiki-zero-evals/mac/npu-agree/npu_agree.py`, with a model trained against the
6-bit tables: [student-heads](student-heads.md#neural-engine-agreement)). The script predates the
slimmed vendored LM, now `inference.core.lm` (it patches `Lm._sample`, now `Lm.sample`, and expects samplers to return
logprobs, and warmup now samples with the stream's own samplers): port it before rerunning.
Each column is the share of argmaxes equal to the MLX bf16 run's, given the same inputs and sampled text:

| Model | Text | Codebook 0 | 1–7 | 8–15 | All 16 |
|---|---|---|---|---|---|
| `lm_step`, PyTorch fp32 | 99.7% | 99.0% | 98.1% | 98.1% | 98.1% |
| MLX 6 bits (`convert_mlx.py --bits 6`, what ships) | 99.4% | 97.4% | 95.4% | 96.4% | 96.0% |
| Core ML fp16, M4 Pro Neural Engine | 99.3% | 97.0% | 93.7% | 95.1% | 94.6% |
| Core ML 6 bits (palettized), M4 Pro Neural Engine | 98.7% | 95.4% | 90.8% | 92.8% | 92.1% |

- The Neural Engine's fp16 costs about what MLX's 6 bits do; palettizing costs as much again.
- **Agreement drifts over long contexts — fixed by chunked online-softmax attention.** On a
  4.5-minute clip (FLEURS dev VI rows joined, 3,412–3,670 frames, the same replay), flat fp16
  attention over all 3,000 KV slots agreed on codebook 0 for 97–98% over frames 0–1,500, then fell
  to 95%, 87%, 81%, 83–84% over frames 1,500–3,670 (`z1200_ane16`; `student_heads14_cb16` s16k
  fell 96–97% → 79–80% in fp16 and 6 bits alike, while MLX 6 bits held 95–97%). There is no step
  at the ring's wrap (frame 3,000), so the loss was fp16 summing 3,000 keys in one accumulator.
  Splitting KV attention into 12 chunks of 250 keys (`_ATTN_CHUNK = 250` via `.split(250)`, since
  Core ML `MLState` rejects 4-D reshapes with error `-14`) and combining them with online-softmax
  log-sum-exp weights keeps all 2,754 trunk ops on the Neural Engine at **zero 6-bit latency cost**
  (M4 Pro 6-bit trunk 11.31 vs 11.55 ms) and cuts the long-context drift sharply on `z1200_ane16`
  (2026-11-27, `/Volumes/data/hibiki-zero-evals/mac/long-context/`):
  - frames 0–1,500: cb0 97.6–98.0% (vs 97.0–98.0%), All 16 95.0–96.5% (vs 94.0–94.8%);
  - frames 2,000–3,670: cb0 **91.4 / 89.2 / 91.4 / 95.3%** (vs 86.6 / 81.2 / 82.6 / 84.1%, **+4.8
    to +11.2 pts**), All 16 **93.0 / 92.2 / 94.6 / 94.9%** (vs 90.8 / 90.2 / 93.2 / 92.0%).
  Range is no issue: the student's activations peak at 50.5, 1,300x under fp16's limit (measured
  on the depformer student, 2026-11-16).
- The gate's first 20 FLEURS dev rows each way through the Swift CLI (`hibiki translate`, seed 42
  plus the row, the M4 Pro; `/Volumes/data/hibiki-zero-evals/mac/gate/heads_cb16_s16k_coreml6_ane_swift_20rows/`,
  scratch script; the CLI reports no end offset). chrF / BLEU / length ratio / EOS, health pass on
  both:

  | Set | Core ML 6 bits, Swift | MLX 6 bits, `gate.py` ([student-heads](student-heads.md#speed)) |
  |---|---|---|
  | fleurs-vi/dev (20) | 28.09 / 1.97 / 1.44 / 20 of 20 | 30.40 / 2.04 / 1.72 / 15 of 20 |
  | fleurs-en/dev (20) | 25.30 / 7.64 / 1.02 / 16 of 20 | 25.79 / 6.95 / 1.02 / 17 of 20 |

  Sampled with other generators and another Mimi encoder (MLX Swift against rustymimi), so the
  rows differ token by token; a full-set gate, scored on the same runtime, decides.

## Speed

`student_heads14_cb16` update 16,000, Core ML 6 bits on the Neural Engine, 2026-11-20 and 21. The
LM's own time per frame (trunk / heads / host) and the whole frame, medians:

| Device | LM | Frame (paced) |
|---|---|---|
| M4 Pro, back to back (Python, `coremltools`) | 11.2 / 0.9 / – ms | |
| A15 from cool, minutes 1–10 | 42.6–44.3 / 3.2–3.5 / 2.2–5.9 ms | 52.2–53.9 ms |

- **From cool it holds the frame flat for 10 minutes** (the A15, iPhone 13 Pro Max, wired; a
  FLEURS dev clip looped, `--model heads6 --clip clip-vi.wav`; Mimi on the GPU, 2026-11-21):
  52.2–53.9 ms a frame every minute, p90 ≤ 55.3 after minute 1, lag ≤ 0.08 s, thermal "serious"
  from 324 s, footprint 541 MB. The LM held 50.6–52.2 ms a frame, with no throttle step; on the GPU in
  MLX, a 14-layer depformer cut of the 3B (4 bits, 8 codebooks) had run 64 ms a frame in minute 1
  and 94–98 from minute 3, GPU-bound ([swift-runtime](swift-runtime.md#device-test)). The trained
  6-bit release ran the same ([student-heads](student-heads.md#release)).
- **On the GPU the encode is off the frame's critical path**: the driving thread builds and submits
  it compiled (9.5–10.6 ms; 11.8 uncompiled), waits on the decoder while the GPU encodes
  (42.7–45.6 ms: the LM, then the decode, on the Neural Engine) and finds the codes ready (encode
  wait 0.0). The frame is the LM plus the decode, and the GPU costs the LM 3–5 ms: its host part
  1.2–2.0 → 5.0–5.9 ms (2.2–2.8 in minutes 5–6; the CPU sits idle while the GPU works, likely its
  clock drops) and the trunk 42.3 → 43.0. 2-frame steps would shrink only the encode, so they were
  not run on the GPU.
- **In Speech Live the screen shares the GPU with the encode** (iPhone 13 Pro Max, `ab-vi2en.wav`,
  2026-11-26, [onevoice PR #9](https://github.com/anthoai97/onevoice-ai-challenge/pull/9)). Liquid
  Glass under moving views (the wave strip, the orb, a card growing per word) had the render server
  (`backboardd`) take 192 ms of GPU a second, beside the app's own 357–377 (the encode, mostly);
  flat panels cut it to 23 (Metal System Trace, 10 s each). From cool the frame stays 52 ms, set by
  the Neural Engine. Hot, the encode outgrows the decode's window: three sessions back to back on
  the glass UI ran 51 → 54 → 66 ms p50, the third with encode wait p90 69 ms and 7.2 s of lag; on
  flat panels 52 → 54 → 56 ms, encode wait 0, lag 0.1 s. The UI split also took the main thread
  27–29% → 17–21% of a core. Raw: `/Volumes/data/hibiki-zero-evals/iphone/speechlive-ui/`.
- **Mimi on the CPU (a removed option) set the margin** (from cool, 2026-11-20): 4–6 ms faster
  than the GPU for 7 minutes, but its encode went 36.7 ms (minute 1) → 64.4 (10), so minute 10 ran
  at 74.6 ms; started hot, the frame passed 80 ms in minute 6 and the lag reached 17.6 s. The
  Neural Engine streams 738 MB of weights a frame (~17.5 GB/s), which likely slows the CPU's
  memory-bound encode.
- Run with the CPU's kernels and waited on before the decode, the GPU encode had taken 42 ms
  a frame and the frame 55–59 ms, then 70–74 from minute 7 (started hot); the fused kernels
  and the overlap are what took it off the critical path.
- 2-frame steps (a removed option; Mimi on the CPU, started hot) did worse: 45 ms a frame in
  minute 1, then 78–96 ms and 14–20 s of lag. Per frame, the encode went 25 → 49–64 ms, and the
  decode rose to 30 ms: a step's two decodes queue behind the LM on the Neural Engine. The LM
  itself held 49 ms.
- fp16 weights: the trunk took 61.7 ms a frame on the M4 Pro's Neural Engine against 11.2 at 6
  bits. It streams its weights every frame, so their size sets its speed.
- Raw results: `/Volumes/data/hibiki-zero-evals/iphone/ane/` (`heads6_ane_gpuenc_compiled_cool_vi_10min`,
  the headline, Mimi on the GPU from cool; `heads6_ane_default_vi_1min`, the same with the
  default options, minute 1 alike (53.3 ms p50); `heads6_ane_gpuenc_fused_cool_vi_10min`, the same
  uncompiled; `heads6_ane_cool_vi_10min`, Mimi on the CPU from cool; started hot:
  `heads6_ane_vi_{1,10}min`, `heads6_ane_gpuenc_vi_10min` (the GPU with the CPU's kernels),
  `heads6_ane_chunk2_vi_10min`), each `.jsonl` (a sample a step), `.txt` (summary and text) and
  `.wav`.

## Depformer slices

- **Why:** the heads student speaks in a voice unlike the speaker's, from codebook 1 on, at every
  checkpoint and precision, where the depformer student keeps it
  ([voice-scores](voice-scores.md)). `depformer_parallel`: a depformer for codebooks 0–7, one
  slice each, whose 9th slice reads codebook 7 and emits 8–15 at once (`parallel_codebooks: 8`;
  moshi's step schedule, codebook j → slice min(j, 8)), so the delays go back to the teacher's
  (max 2). Trained as the slices student ([student-slices](student-slices.md)), released as
  `archive/student_slices_coreml6` ([slices-runs](slices-runs.md#release)).
- **One Core ML model holds every slice** (`DepformerStep`, `lm-depformer.mlmodelc`): top-k Gumbel-max sampling
  and the embedding of each sampled token for the next slice run inside the graph, all on the Neural Engine.
  `reduce_argmax`, `gather` and, on the A15 though not the M4 Pro, `ios18.topk` split it onto the CPU (~0.85 ms a
  switch: [qat-3b](qat-3b.md#on-the-a15)), so `_topk_threshold` finds the k-th largest logit by counting, compared as
  `count - k >= 0`: the Neural Engine compares a tensor with a constant near 250 coarsely (`249 >= 250` held, M4 Pro).
  Exact fp16 integers `1..card` (exact for `card <= 2048`) break ties into a one-hot vector, `oh @ emb.T` embeds it,
  and the tokens come out as exact integers in fp16.
- **The math is moshi's:** `lm_step`'s slices, one at a time, against `inference.core.lm`'s
  `DepFormerSlice._step` on the depformer student (update 2,000 bf16, 8 slices, read as
  `parallel_codebooks: 1`), fp32, the same hidden states and tokens: logits within 5.4e-7 of the
  largest, argmax 32 of 32; `DepformerStep` greedy matched those slices on 80 of 80 codebooks.
- **The Core ML path keeps the voice:** that student exported at 6 bits
  (`/Volumes/data/models/hibiki/weights/student_dep10/g2000_ane6`, one Core ML model a slice,
  which the Swift runtime no longer loads),
  through the Swift CLI on the M4 Pro's Neural Engine, on the gate's 5 FLEURS dev rows each way,
  against the same model in MLX 6 bits: VI→EN chrF 44.8 (49.6), `speaker_sim` 0.27 (0.27),
  `hnr_db` 4.4 (4.7); EN→VI 39.8 (40.8), 0.18 (0.19), 7.6 (7.8). In one model, on the same 5×2
  rows in another run: VI→EN 38.61 chrF / sim 0.29 / HNR 5.7 dB, EN→VI 47.27 / 0.12 / 7.4, health
  pass (one model a slice: 40.65 / 0.30 / 5.3 and 36.28 / 0.20 / 8.4). The CLI feeds no direction
  primer, so on the user's mic clips the two-way model guessed EN→VI from the voice, where MLX
  primed with `speaking="vi"` translated to English.
- **One call, not one a slice:** a Core ML call costs the A15 ~1.8 ms even for a 512 × 1 slice
  (the Mac 0.2), so 9 slices in 9 models took 16–28 ms a frame (frame p50 66–78 ms; 1024 × 3
  missed the 80 ms frame), mostly in calls: doubling the layers added 1.2 ms. That export is
  removed. On the M4 Pro (`hibiki bench`) one model cut 512 × 2's frame 17.58 → 14.72 ms p50 (LM
  17.54 → 14.48, slices 2.65 → 1.80, host 2.50 → 1.35; the heads' LM 16.06) and 1024 × 3's
  15.83 → 14.63 (slices 5.86 → 3.62). Raw results: `/Volumes/data/hibiki-zero-evals/iphone/depformer/`,
  the Mac's in `/Volumes/data/hibiki-zero-evals/mac/depformer/`.
- The trained depformer student (10-layer trunk, 8 slices of 1024 × 3, GRPO update 2,000) exports
  as one trunk and one depformer model, all on the Neural Engine, 8.3 + 3.5 ms a call on the M4
  Pro (`release/student_grpo2000_coreml6`, [phone-student](phone-student.md#depformer-student));
  not yet timed on the A15.

## The 3B

The two-way 3B (GRPO update 1,400) whole on the Neural Engine, for phones past the A15: the user
will run it on an iPhone 18 Pro (2026-12-04). Release `release/twoway_grpo1400_coreml6` (3.20 GB,
with a card; on the Mac `weights/twoway_grpo1400/ane6`, its bf16 staging `bf16/`, the fp32
release `weights/release/twoway_grpo1400/`). Records: `/Volumes/data/hibiki-zero-evals/mac/coreml-3b/`.

- **Export** (6 bits, post-training: the 3B never trained against its tables): ~33 min on the M4
  Pro, one process, peak footprint 9.3 GB. `lm-trunk-0` 664 MB, `lm-trunk-1` 738 MB (the
  students' trunk exactly), the depformer as `lm-depformer-0` .. `-2`, slices 0–3, 4–7 and 8–15:
  324 + 324 + 102 MB (990M unique parameters of the staging's 1,759M; 8–15 share one weight set).
  Every op runs on the M4 Pro's Neural Engine.
- **fp16 is safe:** the residual streams peak at 76.5 (main) and 3.3 (depformer) over 4 FLEURS
  dev clips in MLX (`act_range.py`), under the 256 at which the RMS norm's square overflows.
- **Speed, M4 Pro** (`plan_speed.py`, zero inputs, median of 50 calls): trunk 10.6 + 11.4 ms,
  the depformer as one model 12.5 ms; through the Swift CLI (1.6x real time) trunk 22.8,
  depformer in three 13.7, host 3.5–5.8 ms. The first load compiles for ~70 s; cold and warm runs
  peak at 1.25 and 1.17 GB.
- **Gate** (first 20 FLEURS dev rows each way, seed 42; `swift_gate.py` and `gate.py`), chrF /
  BLEU / EOS / speaker_sim / HNR: Core ML through Swift VI→EN 48.13 / 17.52 / 16 of 20 / 0.43 /
  6.6 dB, EN→VI 36.49 / 16.27 / 16 of 20 / 0.30 / 8.3; the MLX 6-bit release 48.60 / 15.62 / 15 /
  0.49 / 5.3 and 38.06 / 17.39 / 16 / 0.30 / 7.4, the same within what 20 rows sampled by two
  runtimes can separate. Against the slices release on the same rows (chrF 49.01 / 34.69, sim
  0.37 / 0.16, HNR 4.3 / 6.1) the voice is the gain.
- **The A15 runs it at 123 ms a frame** (HibikiBench, 1 min paced at 12.5 frames/s; footprint
  ~1 GB, thermal 2), too slow for the 80 ms frame. Each model's load and median call on zero inputs
  (a scratch `--probe` mode, 2026-12-04): trunk chunks 36 s / 30.9 ms and 37 s / 29.8 ms, slices
  0–3 19 s / 12.9 ms, 8–15 11 s / 24.0 ms, all at an app footprint under 40 MB. Slices 0–7 as one
  model (8 weight sets x 6 layers, 618 MB) fell off the Neural Engine: 55 s, an 1.8 GB footprint
  after load, 2.9 GB after calls, 70.7 ms. The whole depformer as one model got the app killed
  while loading at its 4,096 MB `per-process-limit`. Size is not the limit (the 738 MB trunk
  chunk loads); its own weights are: so `DEPFORMER_CHUNK_LAYERS` = 24 counts layers of distinct
  weight sets. Records in `/Volumes/data/hibiki-zero-evals/iphone/coreml-3b/`.
- **Dropping codebooks 8–15 is not a lever** (`gate_cb8.py`, MLX 6 bits: slices 0–7 only, their
  input embeddings skipped, Mimi decoding 8 codebooks): the same 20 + 20 FLEURS rows scored chrF
  51.24 / 37.76, HNR 6.5 / 8.6 dB (+1.2 dB paired), speaker_sim 0.42 / 0.24 (−0.07 / −0.06
  paired, ~3 SE); on the user's mic clips (`listen_cb8/`) speaker_sim fell 0.08–0.20. It would take
  ~24 ms off the A15's frame, still past 80 ms.
- The 40k (GRPO update 1,800) ships the same way with the direction table: `release/upstream40k_grpo1800_coreml6`, its
  gate beside its MLX twin's in [mlx-releases](mlx-releases.md); at 4 bits after QAT the A15 takes 88–100 ms a frame
  ([qat-3b](qat-3b.md#on-the-a15)).

## Next

- Time `lm-depformer.mlmodelc` (`d512x2_fused`, staged in `Documents/d512x2_fused/`) on the A15
  in `HibikiBench`; the slices release's LM took 58–60 ms a frame in Speech Live
  ([slices-runs](slices-runs.md#speech-live)).
- A full-set gate of the Core ML LM against MLX 6 bits, in one runtime.
- Not a lever: Mimi GPU encode in fp16 or mixed fp16 failed the 20×2 FLEURS dev gate
  ([swift-runtime](swift-runtime.md#mimis-encoder)); the LM's host part beside the GPU encode
  (5–6 ms; CPU clock bound, 2026-11-26).
- 4 bits needs QAT (on a student, a 4-bit trunk under 6-bit heads lost 4.12 chrF and All-16 agreement 93.8% → 84.2%,
  all 4 bits 77.9%: [student-heads](student-heads.md#neural-engine-agreement)): the 3B's in [qat-3b](qat-3b.md), the students' in
  [04_phone_student](../upstream_3b_plan/04_phone_student.md#4-stage-4--4-bit-qat-plan-core-ml-ane--android-qnn).
