# The 3B at 4 bits on the Neural Engine

Read when touching `box.py`'s `QAT_3B` or `qat4_3b*` runs, `inference/coreml/coreml.py`'s palettization check, or
training, snapping, exporting or timing the 3B at 4 bits. Back to [CONTEXT.md](../../CONTEXT.md) · [Why](#why) ·
[Method](#method) · [Runs](#runs) · [Export](#export) · [On the A15](#on-the-a15) · [Not yet](#not-yet). The plan:
[05_3b_on_phone](../upstream_3b_plan/05_3b_on_phone.md) step 3, by
[04_phone_student](../upstream_3b_plan/04_phone_student.md#43-core-ml-4-bit-qat-training-recipe)'s recipe; the
palettizer: [phone-student](phone-student.md#palettization); the 3B's 6-bit Core ML builds: [lm-npu](lm-npu.md#the-3b).

## Why

The 3B in 6 bits takes ~123 ms a frame on the A15 ([lm-npu](lm-npu.md#the-3b)), past the 80 ms frame; 4 bits
cuts what each frame streams by a third. Plain 4 bits loses: on a student, untrained 4-bit tables on the trunk under
6-bit heads cost 4.12 chrF and dropped its Neural Engine agreement (all 16 codebooks) from 6 bits' 93.8% to 84.2%,
all 4 bits to 77.9% ([student-heads](student-heads.md#neural-engine-agreement)); MLX's 4 bits loses ~4 chrF VI→EN
([mlx-inference](mlx-inference.md)). So the 3B trains against the export's own 4-bit tables (user,
2026-12-13: "help me build 4b palletization and quantization aware train for the 3b").

## Method

- `train.py --palettize-bits 4` on the 3B itself (any model since #312): `Palettizer` takes 369 of the 3B's weights,
  2.850B of its 3.132B parameters, the export's set: the trunk's 113 (the 28 layers' 4 linears, `text_linear`; 1.860B)
  and the depformer's 256 (its 6 layers x 9 weight sets x 4, the 9 `depformer_in`, the 16 `linears`, the 15
  `depformer_emb` as the export holds them in the graph, [dim, card]; 0.990B, the export's unique 990M). The input
  tables (summed on the host), the norms and the direction table stay as they are.
- A 4-bit fit of the whole 3B on the M4 Pro's CPU: 91 s, 9.9 GB peak (`snap.py --device cpu`). A snap's error,
  RMS against the weight's RMS: 0.12 on a layer's `gating.linear_in`, 0.15 on `text_linear`, 0.12 on a depformer
  `in_projs`.
- Distilled from its own bf16 weights (the teacher is the start), so the loss starts at what the tables cost and
  QAT learns that back, keeping the 40k's timing, EOS and voice. fp32 AdamW, as the plan asks. The direction table
  stays as trained (`--condition-lr 0`; the export keeps it in fp16 on the host): the default 1e-4 would be 100x the
  QAT rate on a table nothing quantizes, and the toggle is a ship gate.
- Memory on an H200: the fp32 policy, gradients and moments 46.7 GiB, the palettized weights' full-precision copy
  10.6, the bf16 teacher 5.8, 8,192 frames' activations ~52 (the SFT's 75.2 GiB peak less its bf16 states): ~115 of
  its ~140 GiB. The launcher's floor (`h100.sh sizes`, 52.5 GiB) counts neither the copy nor activations, so an
  80 GB H100 passes it and would run out of memory at the first update: launch on HF Jobs' h200 (`hf_job.sh`), not
  Modal's `segment` (H100). An H100 or the G4 (96 GB) would need fewer frames with `--grad-checkpoint`, or bf16
  (unmeasured).

## Runs

- `QAT_3B` (`box.py`): from `release/40k` (`grpo_40k`'s update 1,800), its teacher the same file, on Tier 2
  (`curation_anneal.parquet`) and the 40k repeat rows, rooms in half the streams, a third one sentence, the tables
  refit every 100 updates, 8,192-frame updates, `--park-states`, validated on `box.EVALS`.
- The rate probe, `qat4_3b_lr5e-7`, `_lr1e-6`, `_lr2e-6` (05_3b_on_phone.md lever 2: the 3B's SFT ran at 3e-6, below
  the students' rates): 1,000 updates at a constant rate (5% warmup), a validation at 500 and 1,000, seed 70; the run
  takes the highest rate whose palettized losses and FLEURS dev chrF improve smoothly. A run validates first at its
  first `--val-every`, so the untrained 4-bit model's scores are not in it: the target is the 40k's own,
  `grpo_40k`'s validation at 1,800 ([cloud-sft](cloud-sft.md#runs)).
- Ran 2026-12-13 on HF Jobs' h200 at PR #317's `06abdada` (user: "go with your recommend"), 1e-6 first, 2e-6 once
  1e-6's first updates held, 5e-7 only had 1e-6 overshot: the setup ~24 min, 0.55 s an update (0.70 over a refit's
  ten), a validation 78-136 s; 1e-6's job 40 min (~$3.3). The memory held at 8,192 frames in fp32. The distillation
  loss (KL to the bf16 40k) 0.233 at update 10 to 0.057 at 500 and ~0.053 at 1,000, its text part flat at ~0.021 from
  600; gradient norms ~3 past warmup. Validations (chrF; every set healthy, at most 1 empty turn in 400):

  | | FLEURS dev VI→EN / EN→VI | Pair | 1–5 s turns VI→EN / EN→VI | Repeat sets VI / EN | Teacher-forced VI→EN / EN→VI |
  |---|---|---|---|---|---|
  | bf16 40k (`grpo_40k` 1,800) | 45.84 / 48.35 | 47.09 | 69.43 / 44.58 | 62.20 / 73.31 | |
  | 1e-6, 500 | 43.32 / 46.59 | 44.96 | 68.26 / 43.73 | 57.99 / 70.75 | 2.448 / 2.195 |
  | 1e-6, 1,000 | 44.13 / 47.01 | **45.57** | 68.77 / 44.03 | 62.79 / 70.05 | 2.451 / 2.191 |
  | 2e-6, 500 | 44.17 / 46.76 | 45.46 | 68.41 / 43.93 | 57.98 / 70.51 | 2.455 / 2.199 |
  | 2e-6, 1,000 | 43.88 / 47.13 | 45.51 | 68.49 / 43.97 | 59.78 / 67.38 | 2.471 / 2.199 |

  2e-6 stalled on the FLEURS pair, fell on VI→EN and both repeat sets, and its VI→EN teacher-forced loss rose, where
  1e-6 rose on every set: **1e-6**. Its speaker similarity 0.48 / 0.28 and HNR ~8 dB on FLEURS dev at 1,000. Logs:
  `/Volumes/data/hibiki-zero-evals/hf-qat4_3b-2026-12-13/`.
- `qat4_3b`, the run: from 1e-6's 1,000 pair (its moments; its first 1,000 updates kept), cosine from 1e-6 to 0 over
  7,000 more (8,000 in all), seed 71 (new streams), a validation and a pair every 1,000, the tables frozen from its
  update 5,000 (`--palettize-freeze-after`), so its last 2,000 settle on fixed entries and their pairs hold the
  tables for the snap's `--tables`. Ran 2026-12-14 00:21–02:17 on HF Jobs' h200 at main's `1a98961` (1.9 h, ~$9.7):
  the FLEURS pair held ~45.5 while the tables refit, then rose once they froze, the distillation loss 0.041 → 0.034;
  every set healthy (at most 4 empty turns in ~2,000), FLEURS end offsets 1.4–1.7 / 0.7–1.0 s throughout:

  | `qat4_3b` update (in all) | FLEURS pair | FLEURS dev VI→EN / EN→VI | 1–5 s turns | Repeat VI / EN | Speaker sim | Teacher-forced |
  |---|---|---|---|---|---|---|
  | 1,000 (2,000) | 45.27 | 43.87 / 46.68 | 68.90 / 43.54 | 58.86 / 70.85 | 0.48 / 0.28 | 2.448 / 2.191 |
  | 2,000 (3,000) | 45.66 | 45.13 / 46.19 | 69.42 / 44.05 | 64.07 / 70.09 | 0.48 / 0.26 | 2.447 / 2.192 |
  | 3,000 (4,000) | 45.52 | 43.95 / 47.08 | 68.65 / 43.60 | 59.62 / 70.86 | 0.49 / 0.30 | 2.461 / 2.185 |
  | 4,000 (5,000) | 45.60 | 44.50 / 46.70 | 69.22 / 43.10 | 65.51 / 69.99 | 0.49 / 0.28 | 2.451 / 2.179 |
  | 5,000 (6,000), frozen | 45.45 | 44.45 / 46.45 | 68.91 / 43.76 | 61.16 / 71.20 | 0.47 / 0.29 | 2.444 / 2.178 |
  | **6,000 (7,000)** | **46.06** | 44.96 / 47.16 | 69.61 / 43.51 | 65.23 / 70.78 | 0.50 / 0.29 | 2.443 / 2.167 |
  | 7,000 (8,000), final | 45.72 | 44.38 / 47.05 | 69.29 / 44.19 | 63.69 / 70.48 | 0.49 / 0.29 | 2.425 / 2.164 |
  | bf16 40k (`grpo_40k` 1,800) | 47.09 | 45.84 / 48.35 | 69.43 / 44.58 | 62.20 / 73.31 | 0.50 / 0.30 | |

  Its best, 6,000 (by the FLEURS pair, as every run picks), is 1.03 under bf16, most of it EN→VI; the 1–5 s VI→EN
  turns and the VI repeat set match or pass bf16. 6,000 and 7,000 trained at under 5e-8, so they differ by the sets'
  sampling noise. Pairs 6,000 and 7,000 and `best/best_step006000` are on the recovery repo under `qat4_3b/`; log in
  `/Volumes/data/hibiki-zero-evals/hf-qat4_3b-2026-12-13/qat4_3b.log`.

## Export

- `export_lm_coreml.py --bits 4` prints each model's palettization ([lm-npu](lm-npu.md#export)): a snapped model gives
  back every weight, value for value against the fp16 program (the bf16 staging's values, but under ~6e-5, where fp16
  is subnormal). It only prints: an export with other bits than the snap's says `0 exact` and still succeeds.
- Checked before any training (2026-12-13, on the Mac): `release/40k` snapped to 4-bit tables
  (`snap.py --bits 4 --device cpu`), staged in bf16 (`convert_mlx.py`) and exported at `--bits 4` gave back all
  369 weights exactly: `lm-trunk-0` 56, `lm-trunk-1` 57, `lm-depformer-0`/`-1` 108 each, `lm-depformer-2` 40, the
  `Palettizer`'s set weight for weight. So a QAT checkpoint snapped onto its tables reaches the Neural Engine as it
  trained, and the export palettizes nothing it did not train. The export took 5.5 min (17.3 GB peak RSS); the LM's
  models are 1.33 GiB against the 6-bit build's 2.00 (trunk 422 + 469 MiB, depformer 205 + 205 + 65). This
  untrained build is `weights/qat4_3b/ptq4/ane4` (its fp32 snap and bf16 staging beside it), not on the Hub; log in
  `/Volumes/data/hibiki-zero-evals/mac/qat4-3b-ptq-2026-12-13/`.
- The run's build (2026-12-14, the check above's steps): `qat4_3b`'s pair 6,000 snapped onto its frozen
  tables (`snap.py --bits 4 --tables trainer_step006000.pt`, 59 s), staged (`convert_mlx.py`, 7.70 GB bf16) and
  exported at `--bits 4` (5.0 min, 17.5 GB peak): all 369 weights exact, the same 1.33 GiB of models. It is
  `weights/qat4_3b/qat4_step006000/ane4` (with the 6-bit release's `mimi-decoder.mlmodelc` and tokenizer copied in),
  not on the Hub. Gate as the 6-bit build's ([mlx-releases](mlx-releases.md)): the first 20 FLEURS dev rows each
  way, seed 42, each row's direction, through `swift_gate.py --direction` (the Swift CLI on the M4 Pro's Neural
  Engine), chrF / BLEU / EOS / speaker_sim / HNR: VI→EN 52.95 / 20.68 / 20 of 20 / 0.52 / 8.1 dB, EN→VI 50.04 /
  29.00 / 20 of 20 / 0.25 / 9.3 dB, health passing, against the 6-bit build's 53.42 / 19.57 and 48.97 / 28.62: the
  same within 20 rows. The M4 Pro runs both alike (trunk 23.1 against 23.2 ms a frame, depformer 13.0 against
  13.1): the gain is the phone's, whose frame time the weights' reads bound. Records in
  `/Volumes/data/hibiki-zero-evals/mac/qat4-3b-export-2026-12-14/`.
- **The release candidate is `ane4_ctx750_cnt`** (2026-12-15): `ane4_ctx750` with its depformer chunks exported again
  with the counting top-k ([lm-npu](lm-npu.md#depformer-slices)), 108 / 108 / 40 weights exact. On the Mac gate's 40
  rows its texts and voices are byte-identical to `ane4_ctx750`'s, `lm-depformer-0` sampled 6,000 of 6,000 tokens
  alike on shared inputs, and slice 0's threshold on the Neural Engine equalled the exact 250th logit in 2,000 of
  2,000 probes. The phone timed its first version (`ane4_ctx750_cnt_v1`), whose range started at each row's minimum:
  its steps then rounded in fp16 and kept a few extra tokens in ~0.1% of random rows (none of the real ones checked);
  it had 24–48 more ops a chunk. Dropping top-k instead (`ane4_ctx750_nok`, `depformer_top_k: null`, which Swift
  runs) cost voice: HNR −0.19 (SE 0.19) and −0.37 (SE 0.18) dB, VI→EN speaker_sim −0.021 (SE 0.010) and chrF 49.82
  against 52.95. Records: `export_cnt2.log`, `cnt750v2_swift_fleurs20/` (the first version's without the 2),
  `nok750_swift_fleurs20/` in
  `/Volumes/data/hibiki-zero-evals/mac/qat4-3b-ctx-2026-12-14/`.
- **Released** (user, 2026-12-16: "push the 4-bit 40k qat to the hub too"): `ane4_ctx750_cnt` is the recovery repo's
  `release/upstream40k_qat6000_coreml4/` (2.48 GB, 31 files, each checked by hash against the Mac's), with a card
  (the training, the validation and gate tables, the A15's timing and its throttling). Speech Live lists it.

## On the A15

- Speech Live on the iPhone 13 Pro Max (2026-12-14), a file session of `ab-vi2en.wav` (147 s, 10 FLEURS dev
  sentences), speak aloud off. The first three rows ran on the app before #329, the rest on #329's build, which runs
  alike (88.0 against 89.0 ms on the 750-slot build). Hot rows reached thermal "serious" within ~7 s; rested rows,
  after hours off, peaked at "fair". chrF is the clip's corpus chrF (sampling moves it ±2):

  | Build | Frame p50 / p90 ms | Trunk / depformer / host | Footprint | chrF |
  |---|---|---|---|---|
  | 6-bit `upstream40k_grpo1800_coreml6`, hot | 129.6 / 133.7 | 71.0 / 55.1 / 3.5 | 1.06 GB | 33.9, 37.0 |
  | 4-bit `ane4` (3,000 slots), hot | 100.4 / 103.4 | 56.4 / 41.0 / 2.9 | 1.06 GB | 37.1, 33.8 |
  | 4-bit `ane4_ctx750`, hot | 89.0 / 120.2 | 46.9 / 41.2 / 0.8 | 567 MB | 37.6 |
  | 4-bit `ane4_ctx750`, rested | 87.4–88.0 / 96–114 | 45.5–45.8 / 40.0–40.2 / 1.3–2.3 | 563 MB | 34.7–35.0 |
  | `ane4_par750` (parallel 8–15, untrained), rested | 88–90 / 90–93 | 47.9 / 38.7 / 3.6 | 562 MB | 33.1–33.7 |
  | 4-bit `ane4_ctx750`, hot (2026-12-15) | 88.7–88.9 / 99.5–106.1 | 45.6–45.8 / 40.5–40.7 / 2.4–2.6 | 561–568 MB | 37.9, 35.4 |
  | 4-bit `ane4_ctx750_cnt` (counting top-k), hot | 84.9 / 88.0 | 47.6 / 32.9 / 3.8 | 558 MB | 37.3 |
  | the same, its two runs around B's (2026-12-16) | 84.8–85.1 / 86.8–87.4 | 47.7–47.8 / 33.0 / 3.7–4.1 | 558–561 MB | 36.9, 36.1 |
  | B: the same on #332's runtime, decoder on the GPU | **77.3–77.7 / 79.4–80.7** | 45.9–46.2 / 30.3–30.5 / 0.8–0.9 | 501–504 MB | 37.5, 36.8 |

- **750 slots** (`config.json`'s `context`; the export's state, the runtimes' ring): the KV state 688 → 172 MB and
  the trunk 9.5 ms faster, with output unchanged. Speech Live resets each turn, so a turn under 60 s never slides the
  window. On the Mac gate's 40 FLEURS rows its texts and voices are byte-identical to 3,000 slots'. Its voice on the
  phone, speak aloud on, each turn through `voice_scores.score`: speaker_sim 0.446, HNR 8.93 dB over 9 turns.
  250 slots (`ane4_ctx250`, exported, not timed) would add ~2 ms: 3,000 → 750 gave 9.5 ms of the 16 estimated.
- **The parallel depformer is not a lever on the A15** (slice 8 emitting codebooks 8–15 at once on the same weights,
  `audio_heads: depformer_parallel`, `parallel_codebooks: 8`; 05_3b_on_phone.md lever 1). Depformer 38.7 against
  40.0 ms, so the 6-bit probe's 24.0 ms for slices 8–15 alone never showed in a frame. Untrained it roughens the
  voice: Mac gate VI→EN chrF / speaker_sim / HNR 51.34 / 0.47 / 6.9 dB against 52.95 / 0.52 / 8.1, EN→VI
  48.03 / 0.28 / 7.7 against 50.04 / 0.25 / 9.3. On the phone, HNR fell 1.93 dB (SE 0.44) over 9 paired turns. So no
  refit. Its export needed a fix: `lm_step` holds each codebook's output rows as their own buffer, since rows sliced
  from one fold into constants `coreml.palettize` cannot match (the check printed 362 of 362 exact once fixed).
- **The depformer's `topk` ran on the A15's CPU** (2026-12-15), where the M4 Pro's compute plan puts it on the Neural
  Engine. A trace (`xctrace record --instrument "Core ML" --instrument "Neural Engine"`, tables `coreml-os-signpost`
  and `ane-hw-intervals`) showed one CPU call a slice, 16 a frame, each splitting its chunk's Neural Engine work at a
  ~0.85 ms switch: the depformer's calls took 40.9 ms a frame for 28.8 ms on the Neural Engine. The counting top-k
  gives one interval a chunk and no CPU call: 29.1 ms a frame (chunks 10.2 / 10.8 / 19.9 → 7.7 / 7.6 / 14.2 ms p50).
  In the app's log its first 30 s ran at 76.8 / 84.7 ms a frame (p50 / p90; depformer 28.2, trunk 45.2) against the
  `topk` build's 89.7 / 100.2 (41.0, 45.3). From ~30 s on it ran at 85.0 / 87.9 (depformer 33.0, trunk 47.8), as the
  GPU's Mimi encode went 1.2 → 9.6 ms at the same moment: a state of the whole chip, not heat (the phone turned
  "fair" only at 62 s), which the `topk` build's runs showed for 10 s at most. Whether the counting build brings it
  on needs an ABBA pass. Over the whole session: p90 106 → 88 ms, and 0.4 s behind the input (p90 0.7) against 1.0
  (2.5). The Neural Engine is busy ~73 ms a frame (trunk 40, depformer 27, decoder 5).
- The Mimi decoder (the 6-bit release's) takes ~2.4 ms of CPU and two Neural Engine intervals (~5 ms) a frame; the
  rest of its 31–42 ms call waits for the Neural Engine (a Time Profiler's 328 BNNS samples of its 439 were most of
  its CPU, not of its time). It runs beside the LM, off the frame's critical path.
- **The vocabulary cut is not a lever** (05_3b_on_phone.md lever 4, 2026-12-15): the training texts use 40,075 of the
  48,000 tokens (English only 10,452, Vietnamese only 4,303, both 25,320). Kept to those and the control and byte
  pieces (40,291) it saves an estimated ~0.4 ms a frame (by the rows' share of `text_linear`'s reads); at 24,341 ~1.1
  ms, losing 1.7% of the test references' tokens; at the plan's ~12k (12,445) ~1.7 ms, losing 1.9% of the model's own
  output tokens and 6.3% of the references'. `text_linear` is palettized in groups of 16 rows, so a cut also needs
  per-row tables. Records: `/Volumes/data/hibiki-zero-evals/mac/vocab-cut-2026-12-15/`.
- A phone with little free storage (1.5 GB of 111 GB) cannot compile the 3B for the Neural Engine after an install.
  Its loads stall or get killed, `ANECompilerService` logging a disk-writes report.
- Records: `/Volumes/data/hibiki-zero-evals/iphone/qat4-3b-2026-12-14/` (consoles, session logs, recordings and
  voice scores in `audio/`, the run scripts in `scripts/`, a run overlapped by the user's own use of the phone in
  `invalid/`); the Mac gates and exports in `/Volumes/data/hibiki-zero-evals/mac/qat4-3b-ctx-2026-12-14/`; the
  depformer's traces, session logs and recordings in `/Volumes/data/hibiki-zero-evals/iphone/depformer-chunks-2026-12-15/`.

- **Runtime bottlenecks isolated from the `vi_cnt` trace and fixed in Swift** (2026-12-15):
  `vi_cnt.ane-hw-intervals.xml` showed all five LM chunks are LPDDR4X-bound at 31–34 GB/s (1,965
  MB total ≈ 59.2 ms ANE). `lm-trunk-0` took 22.6 ms against `lm-trunk-1`'s 17.4 ms despite being
  smaller because Mimi's GPU encoder read 190 MB of fp32 weights concurrently (at warmup step 0,
  when shader compile delayed the GPU encode into `lm-trunk-1`, `trunk-0` dropped to 18.1 ms /
  15.7 ms min while `trunk-1` jumped to 24.8 ms); `mimi-decoder` stole another 4.9–5.6 ms of
  serialized ANE time right ahead of the trunk; and `lmHost` added 3.8 ms. Moving `NeuralDecoder`
  to `.cpuAndGPU` beside an ANE LM, quantizing Mimi's GPU `encoderTransformer` to 8-bit affine
  (−72.5 MB/frame GPU DRAM), and overlapping `NeuralLM`'s host prep cut M4 Pro `lmHost` 5.4 → 0.1
  ms and unpaced frame p50 to 28.6 ms ([swift-runtime](swift-runtime.md#mimis-encoder)). On the A15
  (2026-12-16, the table's last rows: the app before #332, #332's, #332's, before, 4 min apart from rested): 85 →
  77.5 ms a frame, 0.1 s behind the input, chrF alike; host 4 → 0.8 ms, depformer 33 → 30.4, trunk 47.8 → 46, and
  no step at ~30 s (the old build's encode 1.2 → 9.6 ms there; #332's holds ~5.8). The thermal state followed the
  runs' order, not the build. Mimi's decoder then went back to the Neural Engine (user's call: heat), ~1 ms
  slower ([mimi-npu](mimi-npu.md#core-ml)).
- **A hot phone throttles the Neural Engine** (2026-12-16, HibikiBench, 3 paced minutes a run from a warm phone at
  midday, six runs 4 min apart): every run held 75–78 ms a frame until the phone had stayed "serious" a minute or
  two, then the trunk took 6–8 ms more and the depformer 10–12 (~20%) and the frame 88–99 ms, lag growing 8–24 s.
  When depends on the heat already in the phone (35 s into a run that started "fair", ~100 s from "nominal"), not
  on where Mimi's decoder runs. So sustained real time needs ~65 ms a frame rested. The 150 s Speech Live sessions
  above, from rested, ended before it.

## Not yet

- The A15 at ~78 ms a frame rested but 88–99 once throttled (above): sustained real time needs ~65.
- **3-bit feed-forward QAT is dropped** (user, 2026-12-16: "dont need to do 3 bit can stop here"). Planned as the
  trunk's and the depformer's SwiGLU weights (2,088M of the 2,850M palettized) at 3 bits, the rest at 4: an
  estimated −10 ms a frame (~176 MB fewer a frame in the trunk, ~151 in the depformer, whose shared slice weights are
  read again each slice, at ~33 MB a ms; the LM's models 1,365 → 1,115 MiB). Untrained (`ane4_ctx750_cnt`'s staging
  exported with 3-bit k-means on those weights) it broke: Mac gate VI→EN / EN→VI chrF 16.59 / 6.41, speaker_sim
  0.00 / 0.07, EOS 17 / 15 of 20, against ~52 / ~50, so QAT would have had far more to win back than at 4 bits.
  The run (`qat3ffn_3b` at 1e-6 from `qat4_3b`'s 6,000 pair, PR #333's code) was cancelled in its setup (~$1) and
  the code removed. Records: `/Volumes/data/hibiki-zero-evals/mac/qat3ffn-2026-12-16/`,
  `/Volumes/data/hibiki-zero-evals/hf-qat3ffn_3b-2026-12-16/`.
- The run's ship gates on the test sets (`box.py score` on its 6,000 against the 40k), its frame time on the user's
  iPhone 18 Pro, and Neural Engine agreement (`npu_agree.py`, not in the repo).
