# The 3B at 4 bits on the Neural Engine

Read when touching `box.py`'s `QAT_3B` or `qat4_3b*` runs, `inference/tools/coreml.py`'s palettization check, or
training, snapping or exporting the 3B at 4 bits. Back to [CONTEXT.md](../../CONTEXT.md) · [Why](#why) ·
[Method](#method) · [Runs](#runs) · [Export](#export) · [Not yet](#not-yet). The plan:
[05_3b_on_phone](../upstream_3b_plan/05_3b_on_phone.md) step 3, by
[04_phone_student](../upstream_3b_plan/04_phone_student.md#43-core-ml-4-bit-qat-training-recipe)'s recipe; the
palettizer: [phone-student](phone-student.md#palettization); the 3B's 6-bit Core ML builds: [lm-npu](lm-npu.md#the-3b).

## Why

The 3B in 6 bits takes ~123 ms a frame on the A15 ([lm-npu](lm-npu.md#the-3b)), past the 80 ms frame; 4 bits
halves what each frame streams. Plain 4 bits loses: 4-bit tables after training cost a student −4.1 chrF and −9.6%
of its Neural Engine agreement ([student-heads](student-heads.md#neural-engine-agreement)), and MLX's 4 bits loses
~4 chrF VI→EN ([mlx-inference](mlx-inference.md)). So the 3B trains against the export's own 4-bit tables (user,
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
  QAT learns that back, keeping the 40k's timing, EOS and voice. fp32 AdamW, as the plan asks.
- Memory on an H200: the fp32 policy, gradients and moments 46.7 GiB, the palettized weights' full-precision copy
  10.6, the bf16 teacher 5.8, 8,192 frames' activations ~52 (the SFT's 75.2 GiB peak less its bf16 states): ~115 of
  its ~131 GiB. An H100 (80 GB) or the G4 (96 GB) holds it only in bf16 (`--bf16-adamw`) at fewer frames.

## Runs

- `QAT_3B` (`box.py`): from `release/40k` (`grpo_40k`'s update 1,800), its teacher the same file, on Tier 2
  (`curation_anneal.parquet`) and the 40k repeat rows, rooms in half the streams, a third one sentence, the tables
  refit every 100 updates, 8,192-frame updates, `--park-states`, validated on `box.EVALS`.
- The rate probe, `qat4_3b_lr1e-6`, `_lr2e-6`, `_lr5e-6`: 1,500 updates at a constant rate (5% warmup), a validation
  every 500, seed 70; the run takes the highest rate whose palettized losses and FLEURS dev chrF improve smoothly.
  Not launched. Estimated from the 3B's runs (~0.6 s an update with the teacher and the snap, ~5 min a validation,
  ~40 min of setup a VM): ~1.2 h of H200 a probe, ~$6 on HF Jobs.
- Then the run: cosine from the chosen rate over 8,000 updates (5% warmup), a validation every 2,000, the tables
  frozen from 6,000 (`--palettize-freeze-after`), snapped with `--tables`, then `convert_mlx.py` and
  `export_lm_coreml.py --bits 4`.

## Export

- `export_lm_coreml.py --bits 4` prints each model's palettization ([lm-npu](lm-npu.md#export)): a snapped model gives
  back every weight.
- Checked before any training (2026-12-13, on the Mac): `release/40k` snapped to 4-bit tables
  (`palettize.py --bits 4 --device cpu`), staged in bf16 (`convert_mlx.py`) and exported at `--bits 4` gave back all
  369 weights exactly: `lm-trunk-0` 56, `lm-trunk-1` 57, `lm-depformer-0`/`-1` 108 each, `lm-depformer-2` 40, the
  `Palettizer`'s set weight for weight. So a QAT checkpoint snapped onto its tables reaches the Neural Engine as it
  trained, and the export palettizes nothing it did not train. The export took 5.5 min (17.3 GB peak RSS); the LM's
  models are 1.37 GiB against the 6-bit build's 2.05 (trunk 422 + 469 MiB, depformer 205 + 205 + 65). This
  untrained build is `weights/qat4_3b/ptq4/ane4` (its fp32 snap and bf16 staging beside it), not on the Hub; log in
  `/Volumes/data/hibiki-zero-evals/mac/qat4-3b-ptq-2026-12-13/`.

## Not yet

- `ptq4/ane4`'s frame time on the A15 and an A17+ (05_3b_on_phone.md step 1), and its scores before QAT.
- The rate probe, the run, its ship gates against the 40k in bf16 and its 6-bit Core ML build.
- The fused 9-step depformer (step 2), 3-bit FFN for the A15, the vocabulary cut (step 4), and Neural Engine
  agreement (`npu_agree.py`, not in the repo).
