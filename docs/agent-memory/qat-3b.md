# The 3B at 4 bits on the Neural Engine

Read when touching `box.py`'s `QAT_3B` or `qat4_3b*` runs, `inference/coreml/coreml.py`'s palettization check, or
training, snapping or exporting the 3B at 4 bits. Back to [CONTEXT.md](../../CONTEXT.md) · [Why](#why) ·
[Method](#method) · [Runs](#runs) · [Export](#export) · [Not yet](#not-yet). The plan:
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
- A 4-bit fit of the whole 3B on the M4 Pro's CPU: 91 s, 9.9 GB peak (`palettize.py --device cpu`). A snap's error,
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
  (`palettize.py --bits 4 --device cpu`), staged in bf16 (`convert_mlx.py`) and exported at `--bits 4` gave back all
  369 weights exactly: `lm-trunk-0` 56, `lm-trunk-1` 57, `lm-depformer-0`/`-1` 108 each, `lm-depformer-2` 40, the
  `Palettizer`'s set weight for weight. So a QAT checkpoint snapped onto its tables reaches the Neural Engine as it
  trained, and the export palettizes nothing it did not train. The export took 5.5 min (17.3 GB peak RSS); the LM's
  models are 1.33 GiB against the 6-bit build's 2.00 (trunk 422 + 469 MiB, depformer 205 + 205 + 65). This
  untrained build is `weights/qat4_3b/ptq4/ane4` (its fp32 snap and bf16 staging beside it), not on the Hub; log in
  `/Volumes/data/hibiki-zero-evals/mac/qat4-3b-ptq-2026-12-13/`.
- The run's build (2026-12-14, the check above's steps): `qat4_3b`'s pair 6,000 snapped onto its frozen
  tables (`palettize.py --bits 4 --tables trainer_step006000.pt`, 59 s), staged (`convert_mlx.py`, 7.70 GB bf16) and
  exported at `--bits 4` (5.0 min, 17.5 GB peak): all 369 weights exact, the same 1.33 GiB of models. It is
  `weights/qat4_3b/qat4_step006000/ane4` (with the 6-bit release's `mimi-decoder.mlmodelc` and tokenizer copied in),
  not on the Hub. Gate as the 6-bit build's ([mlx-releases](mlx-releases.md)): the first 20 FLEURS dev rows each
  way, seed 42, each row's direction, through `swift_gate.py --direction` (the Swift CLI on the M4 Pro's Neural
  Engine), chrF / BLEU / EOS / speaker_sim / HNR: VI→EN 52.95 / 20.68 / 20 of 20 / 0.52 / 8.1 dB, EN→VI 50.04 /
  29.00 / 20 of 20 / 0.25 / 9.3 dB, health passing, against the 6-bit build's 53.42 / 19.57 and 48.97 / 28.62: the
  same within 20 rows. The M4 Pro runs both alike (trunk 23.1 against 23.2 ms a frame, depformer 13.0 against
  13.1): the gain is the phone's, whose frame time the weights' reads bound. Records in
  `/Volumes/data/hibiki-zero-evals/mac/qat4-3b-export-2026-12-14/`.

## Not yet

- `ptq4/ane4`'s frame time on the A15 and an A17+ (05_3b_on_phone.md step 1), and the untrained 4-bit model's
  scores (its fp32 snap through `box.py score`, once on the recovery repo).
- The run's ship gates on the test sets (`box.py score` on its 6,000 against the 40k), a release on the Hub for
  Speech Live, and its frame time on the user's iPhone 18 Pro and the A15 against the 6-bit build's 123 ms.
- The fused 9-step depformer (step 2), 3-bit FFN for the A15, the vocabulary cut (step 4), and Neural Engine
  agreement (`npu_agree.py`, not in the repo).
