# Slices student

Read when touching `training/core/model/slices.py`, `restart.sh student-slices*`, `train.py
--freeze-trunk` or `--acoustic-ar-weight`, or `inference.core.lm`'s `parallel_codebooks`,
or when changing, training or timing the phone student whose audio part is depformer slices.
Back to [CONTEXT.md](../../CONTEXT.md) · [Design](#design) · [Why this shape](#why-this-shape) ·
[Making it](#making-it) · [Training](#training) · [Speed](#speed) · [On the Mac](#on-the-mac) ·
[The plans](#the-plans) · [Not yet](#not-yet). Its runs, tests and phone model are in
[slices-runs](slices-runs.md); what every student shares in [phone-student](phone-student.md); the
Core ML side in [lm-npu](lm-npu.md#depformer-slices).

## Design

The heads student's 14-layer trunk ([student-heads](student-heads.md)) with a small depformer in
place of its 16 parallel heads, which lost the speaker's voice ([student-heads](student-heads.md#voice)):

```text
trunk out ─► slice 0 (reads text) ─► cb 0 ─► slice 1 ─► cb 1 ─► ... ─► slice 8 (reads cb 7) ─► cb 8..15
```

1.346B parameters, 134.7M of them in the 512 × 2 slices; the wide student (1024 × 3) has 1.783B, 571.4M in
its slices.

- 9 slices (moshi's depformer layers: RMS norms, SiLU gating, no positional embedding), each with its
  own weights, input linear from the trunk, input embedding of the token before it and output
  LayerNorm; 16 output linears, the last slice's 8 reading its one output. Slice k reads codebook
  k − 1, as moshi's steps do; codebooks 8–15 each read 0–7 of their frame, not each other. The
  release's are 512 × 2 (8 heads); the wide ones 1024 × 3 (16 heads).
- Delays are the teacher's: codebook 0 at the text's, 1–15 two frames later, so a step's codebooks
  1–15 are one frame and the slices follow its residual quantizer as the teacher's depformer does.
  A frame's speech completes 2 frames (160 ms) after its first codebook, not the heads' 8 (640 ms).
  Distillation's targets line up codebook for codebook, but for 9–15, which the teacher reads
  8..j − 1 for.
- Config: `"audio_heads": "depformer_parallel"`, `"parallel_codebooks": 8`, and moshi's own
  depformer keys, the step schedule codebook j → slice min(j, 8) (`slices.schedule`). moshi builds
  the slices' weights from them; `slices.install` drops the codebooks' input embeddings and norms
  past the slices' and runs the steps: `_forward_training` (teacher-forced, through
  `lm_training.run_depformer`) and `LMGen.depformer_step` (slice by slice, the last slice's 8 at
  once). `model.load_checkpoint_info` takes both keys out before moshi reads the config;
  `model.build_lm` installs the slices.
- Checked on a tiny CPU model (4 codebooks, 3 slices): greedy `depformer_step`'s tokens are the
  argmax of the teacher-forced logits fed those tokens, on every codebook.

## Why this shape

- **The A15's frame**: 80 ms. The 14-layer 6-bit trunk streams 738 MB a frame at ~17.5 GB/s (42.6–44.3
  ms); Mimi's decode on the Neural Engine (~6.9 ms) and the host (~4–5 ms) take most of the rest
  ([lm-npu](lm-npu.md#speed)). A Core ML call costs ~1.8 ms whatever its size, so the step count set
  the cost while each slice was its own model: 9 of 512 × 2 held 67 ms a frame for 10 minutes, 1024 ×
  3 missed (78 ms, p90 80), 16 sequential steps (the teacher's) would cost ~29 ms of calls alone
  ([lm-npu](lm-npu.md#depformer-slices)).
- The export now runs every slice in one model with the sampling inside (`lm-depformer.mlmodelc`),
  which fits 1024 × 3: the depformer student's fused 8 slices of 1024 × 3 took 18.6 ms a frame (p90
  21.2) in Speech Live on the A15, against 11.1–11.8 for the release's 9 of 512 × 2 beside its 44 ms
  trunk: about 69 ms a frame of 80 for 9 wide slices (records:
  `/Volumes/data/hibiki-zero-evals/mac/slices-voice-fix/phone/`).
- The trunk stays the heads student's, whose text matched the depformer student's before its own
  on-policy stage (test chrF 39.87 against 39.48, [student-heads](student-heads.md#sft-run)).

## Making it

`python -m training.student.cut_slices --weight W --config-path C --out-dir D` writes `D/config.json` and
`D/model.safetensors`: the parent student's trunk, text and input embeddings copied whole, its audio
part (heads or depformer) dropped, its target delays set to its source stream's (the teacher's), the
slices initialized as moshi initializes a depformer (`--seed`); `--dim`, `--num-heads`, `--layers`,
`--parallel` (defaults 512, 8, 2, 8). `--audio-from W2 --audio-layers 0,2,5` copies the slices from
a model of the same slice shape instead: at 1024 × 3 every audio tensor has the teacher's shape, so
slices 0–8 are its depformer cut to those layers (as `student_dep10`'s) and its 16 output linears
whole (exact on a tiny CPU model: max diff 1.9e-9). The weight's metadata keeps the parent's (its
tokenizer among it) with `student_of` and a `student` record (sizes, seed, the parent's record), so
the dir recuts exactly; a tiny heads parent's trunk comes back bit for bit.

## Training

Off-policy, the trunk frozen (`--freeze-trunk`): a trunk trained on the SFT data loses the text
on-policy training gave it ([slices-runs](slices-runs.md#off-policy-stages)), so `train.py` has one
learning rate and the trunk changes only on-policy. Each job is a `restart.sh` case on the RTX 5090,
all on the same caches and seven validation sets; all but the finish distil from the 3B
(`weights/grpo_twoway_best1400.safetensors`) with `--bf16-adamw --freeze-trunk --fp8 --fp8-teacher
all --batch-frames 12288 --park-states --first-codebook-weight 10 --acoustic-ar-weight 3`:

| Job | Run | From | Rate, schedule |
|---|---|---|---|
| `student-slices-5090` | `student_slices14_stage1` | cut from `weights/both_heads_z_best1200.safetensors` (512 × 2, seed 47) | 2e-4 constant, 5% warmup, 16,000 updates, validating every 8,000 |
| `student-slices-decay-5090` | `student_slices14_stage1_decay` | Stage 1's 16,000 pair (`weights/student_slices14_stage1_step016000/`, AdamW continued) | 2e-4 → 0 as 1 − sqrt over 8,000, seed 49 |
| `student-slices-refit-5090` | `slices_z<best>_refit` | `runs/both_slices_z/best.json`'s best (the on-policy trunk) | 5e-5 cosine over 2,000, fresh AdamW, seed 51 |
| `student-slices-pal6-5090` | `pal6_slices_z` | the refit's final (`weights/both_slices_z_refit.safetensors`) | the 6-bit finish ([phone-student](phone-student.md#palettization)) |
| `student-slices-wide-5090` / `-warm-5090` | `student_slices14_wide[_warm]_stage1` | cut from the release's snap `weights/pal6_slices_z4000_snap6.safetensors` (1024 × 3; random, or `--audio-from` the teacher's layers 0,2,5) | 2e-4 random, 1e-4 warm (not to scramble the teacher's), validating every 4,000 |
| `student-slices-wide[-warm]-decay-5090` | `..._stage1_decay` | its Stage 1's 16,000 pair, hard-linked first | as Stage 1's decay |

- Stage 1 needs `weights/student_heads14_cb16/config.json` (only the config is read): on a new box,
  cut it (`cut.py --num-layers 14 --codebooks 16`, [phone-student](phone-student.md#cut)).
- **The acoustic weights**: at the default `--first-codebook-weight 100` codebook 0 takes 87% of
  the audio loss and each acoustic codebook 0.87%; at 10 with `--acoustic-ar-weight 3` on codebooks
  1–7 those take 54% of it instead of 6.1%. `validate.py --acoustic-ar-weight` reproduces a stage's
  teacher-forced `loss`.
- A frozen trunk reads the new `[0, 0, 2, ..., 2]` delays at once (text KL 0.114 against 0.088).
  Stage 1's training log has text losses of 0 and `loss` = `audio` (its frozen trunk's text is not
  computed); its validation's `loss` still includes text.
- `train_log.jsonl` and `val_log.jsonl` log `acoustic_ar_loss` (codebooks 1–7) and
  `acoustic_par_loss` (8–15) apart, plus `trunk_grad_norm`, `audio_grad_norm` and `clipped_frac`
  (no extra GPU syncs). The voice decides a stage: `mean_speaker_sim` and `mean_hnr_db` against the
  release's and the teacher's on the same sets ([slices-runs](slices-runs.md#off-policy-stages)).
- The on-policy run and its finish are in [slices-runs](slices-runs.md#on-policy-run).

## Speed

The kernels (chunked KL, FP8, batched steps, cuDNN and explicit attention) are in
[sft-speed-5090](sft-speed-5090.md#slices-distillation-kernels). By FLOPs at 512 × 2, the frozen
teacher's forward is 52.1% of an update's matmuls, the student's trunk and text head 43.4%, the
slices 4.5%: hence the frozen trunk and the FP8 teacher. Measured on box 62513802 (RTX 5090,
`pho` + `en-vi/pho` 12,288-frame batches, warm updates 20–50; the baseline `db0de25`):

| Recipe (`--bf16-adamw`) | s/update | frames/s | Peak (`nvidia-smi`) | Step-50 loss |
|---|---:|---:|---:|---|
| Joint (trunk training), baseline, 3 accumulated pieces | 0.985 | 12,475 | 25.9 GiB | `step40=2.6602` |
| Joint, optimized, `--fp8 --fp8-teacher all`, 2 pieces | 0.698 | 17,604 | 25.5 GiB | `2.2785` (`+0.0001` on exact bf16) |
| Frozen, baseline | 0.699 | 17,579 | 25.2 GiB | `audio=3.7827` |
| Frozen, optimized, exact bf16 | 0.620 | 19,819 | 16.7 GiB | `audio=3.7823` |
| Frozen, `--fp8-teacher all` | 0.472 | 26,034 | 15.1 GiB | `audio=3.7763` |
| **Frozen, `--fp8 --fp8-teacher all`** (Stage 1) | **0.428** | **28,710** | **15.8 GiB** | **`audio=3.7741`** |
| Wide 1024 × 3, frozen, the same (2026-11-28) | 0.563 | 21,826 | 27.0 GiB | 1.9859 at update 60 (base code 1.9864) |

- Stage 1's kernels (`torch.profiler`, updates 26–28): 96.4% GPU busy, 52.1% FP8 `_scaled_mm`, 7.5%
  bf16 `mm`, 5.2% the 1-pass quantize, 13.72 GiB peak allocated. A validation (7 sets, free-running,
  voice scored, `--park-states`) took 291 s at 26.1 GiB.
- **The FP8 teacher moves the targets** (5 real batches, KL(bf16 ‖ fp8) / argmax flips), `all`:
  text 0.00197 (0.89%), codebook 0 0.00482 (3.37%), 1–7 0.02270 (11.65%), 8–15 0.03674 (16.56%),
  under ~0.3–1.1% of the student's acoustic KL. On its trunk alone (0.00957 / 0.00745 on 1–7 / 8–15)
  it ran slower (0.534 s frozen) and is not in `train.py`; the planned 2k-update A/B against the bf16
  teacher was not run.
- **The wide slices**: the base code 0.605 s an update at 27.9 GiB; with the slices' linears and
  `depformer_in` in FP8 (`--fp8` covers them) and the split transpose-quantize 0.571; with the
  explicit K=9 attention 0.563. Kernels before the attention change: FP8 GEMMs 54%, activation
  quantization 6%, the backward's transposes 3.4%, the student's attention 5%. Stage 1 and its decay
  (24,000 updates, 6 validations): ~4.2 h. Records:
  `/Volumes/data/hibiki-zero-evals/box-62513802/wide-slices-opt-2026-11-28/`.

## On the Mac

The vendored LM (`inference/core/lm/`) reads the config (`DepFormerConfig.parallel_codebooks`;
the slice count dep_q − P + 1, `generated_codebooks` still dep_q) and the weights (the last slice's
`linear_out` is `linears.8`..`15` stacked), and samples the last slice's codebooks at once, so
`convert_mlx.py` stages a checkpoint, the gate runs it through `LmGen` and `export_lm_coreml.py`
exports the staging. On tiny students MLX's greedy `DepFormer.sample` equals PyTorch's
`depformer_step` on every codebook (16, the last 8 at once: logits within 1.9e-6), and `lm_step`'s
slices match PyTorch's logits on all 16. The trained path, MLX to the Swift CLI on the Neural
Engine: [slices-runs](slices-runs.md#mac-and-swift-gate).

## The plans

The two plans of 2026-11-27 (`docs/student_architecture_plan.md`, `docs/student_slices_optimization_plan.md`,
both removed; in git at 4fb389e) are carried out but for the items in [Not yet](#not-yet):

- **Architecture**: its Candidate 2's step layout (codebooks 0–7 one step each, 8–15 from one
  parallel step, the teacher's delays) at Candidate 1's width is this student; the wide slices
  warm-started from the teacher are Candidate 2's warm start at 3 layers. Its de-risking ran: the A15
  timings ([lm-npu](lm-npu.md#depformer-slices)), the voice scores in every validation (reported, not
  gated: compare models on the same sets, since validation's sets score lower than mic clips), a
  16,000-update probe (Stage 1), the on-policy stage, the 6-bit finish, the export and the 13-set
  tests ([slices-runs](slices-runs.md)).
- **Training speed**: built and measured S1–S4 (chunked KL, batched teacher steps, fused
  `depformer_in` and `linears[8..15]`, cuDNN and explicit attention, cached RoPE), F1 (fused Triton
  FP8), F2 as `--fp8-teacher all` only, R1 (`--freeze-trunk`) and R3 (the acoustic weights and split
  logs). R2's `--trunk-lr` joint stage lost text and was removed. Stage 1 ran 0.428 s an update
  against the 0.30–0.38 projected. Parity was checked on the box (losses at updates 40–50 against
  `db0de25`, a resume at update 10, a frozen trunk bit for bit against the cut), not by unit tests.

## Not yet

- **S5**: a multi-tensor AdamW launch (~305 Triton launches a step, 49 ms over 3 updates at the
  baseline) and one batched lookup of the 32 audio input embeddings (459 ms of CPU and 27 ms of CUDA
  over 3 updates), estimated 2–3% faster.
- **Grouped depformer** (the architecture plan's Candidate 1), a lever if the frame needs room:
  6 steps `[0], [1], [2], [3, 4], [5, 6, 7], [8..15]` at 512 × 3 (~85M parameters, ~64 MB at 6
  bits), estimated 61–63 ms a frame on the 14-layer trunk. Not built: a 16-step shared narrow
  depformer (~76 ms estimated on a 12-layer trunk, misses the frame) and a flow-matching head on Mimi's continuous latent
  (one call, but a new loss and decoder path).
