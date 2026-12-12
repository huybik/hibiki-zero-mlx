# Slices student: runs and phone model

Read when touching `runs/student_slices14*`, `runs/both_slices_z`, `runs/slices_tests` or
`archive/student_slices_coreml6`, or running, scoring or shipping the slices student: its
off-policy stages, its on-policy run, the refit and 6-bit finish, the tests, Speech Live, its voice
and the wide slices on trial. Back to [CONTEXT.md](../../CONTEXT.md) ·
[Off-policy stages](#off-policy-stages) · [On-policy run](#on-policy-run) · [Refit](#refit) ·
[Phone finish](#phone-finish) · [Tests](#tests) · [Mac and Swift gate](#mac-and-swift-gate) ·
[Release](#release) · [Speech Live](#speech-live) · [Voice](#voice) · [Wide slices](#wide-slices) ·
[Not yet](#not-yet). The student, its jobs and speed: [student-slices](student-slices.md); the
shared recipe: [phone-student](phone-student.md). All on box 62513802 (RTX 5090), raw outputs in
`/Volumes/data/hibiki-zero-evals/box-62513802/<run>/`; off-policy validations on the seven sets at
each run's `--seed` (Stage 1 47, its decay 49, the refit 51, the 6-bit finish 50; the on-policy run's on its 10 default sets).

## Off-policy stages

Means of the seven validation sets (selecting = FLEURS dev both ways; speaker_sim and HNR dB from
[voice-scores](voice-scores.md)):

| Run (commit) | Update | Selecting | chrF of 7 | speaker_sim | HNR |
|---|---|---|---|---|---|
| `student_slices14_5090`, the trunk training at 5e-5 (35e35d9) | 8,000 | 30.50 | 34.74 | | |
| `student_slices14_stage1`, Stage 1 (65f6b51) | 8,000 | 38.33 | 40.65 | 0.259 | 4.30 |
| | 16,000 | 38.41 | 40.55 | 0.280 | 4.89 |
| `student_slices14_stage2`, the joint stage, trunk at 1e-5 (d015ab6) | 8,000 | 33.58 | 37.81 | 0.329 | 4.94 |
| `student_slices14_stage1_decay` (e9e6e81) | 4,000 | 38.04 | 40.70 | 0.296 | 4.89 |
| | **8,000** | 38.32 | 40.54 | 0.293 | 4.94 |
| The heads student's final (190,126), same validation | | 36.92 | 37.72 | | |
| The teacher (`grpo_twoway_best1400`, bf16, `eval.py` as validation) | | 41.00 | 43.27 | 0.389 | 6.50 |

- **The trunk must not train off-policy.** The first run's text KL fell to 0.096 (updates
  2,000–3,000) and rose to 0.136 once the rate reached 5e-5, and its outputs ran past the
  translation; it was stopped at 8,520 (user, 2026-11-27: "start the slice training only"). The joint
  stage at 1e-5 trades text for voice: every set's chrF fell (FLEURS EN→VI −7.48, 77 of its 392 rows
  answered in English) though the teacher-forced text improved (content loss 1.885 → 1.816); stopped
  at 9,230 (user, 2026-11-27: "stop stage 2 now and start the decay"). The trunk's text came from
  `both_heads_z`'s on-policy run, and teacher-forced distillation undoes it.
- **Stage 1** (0.43 s an update, 15 GiB, ~535 W; 2 h 06 min, ~$1.07): a 20-update frozen check first
  saved a trunk equal to the cut's on all 119 tensors (bf16, text_emb's row 2 set to row 3 as
  `build_lm` loads it) with all 128 slice tensors moved. 8,000 → 16,000 the text held and the voice
  rose; training losses cb 0 0.209 → 0.184, 1–7 1.105 → 0.940, 8–15 1.368 → 1.209.
- **The decay** (~70 min) gained by 4,000 (teacher-forced semantic / cb 1–7 / cb 8–15 on
  `en-vi-grounded-v2/validation` 1.929 / 3.938 / 4.866 → 1.906 / 3.867 / 4.803 at 8,000). Its
  8,000 (`weights/student_slices14_decay8000.safetensors`) starts the on-policy run.
- The teacher ends most rows with text EOS (FLEURS-vi 312 of 361, the student 79). Its outputs with
  the speech: `teacher_eval/`.

Per set (chrF / BLEU / length ratio / end offset s / speaker_sim / HNR dB):

| Model | fleurs-vi/dev | fleurs-en/dev | multimed-vi/select | en-vi-val cv27 | en-vi-val libriheavy | en-vi-val-en cv27 | en-vi-val-en libriheavy |
|---|---|---|---|---|---|---|---|
| Teacher | 44.33 / 12.90 / 1.24 / 1.0 / 0.47 / 6.0 | 37.66 / 17.86 / 1.02 / 1.6 / 0.29 / 7.2 | 40.49 / 13.14 / 1.26 / 2.3 / 0.41 / 7.1 | 48.44 / 20.60 / 1.13 / 2.0 / 0.38 / 5.8 | 48.32 / 22.01 / 1.06 / 2.0 / 0.46 / 5.8 | 38.14 / 18.32 / 1.16 / 0.7 / 0.33 / 6.8 | 45.51 / 24.00 / 1.08 / 2.0 / 0.38 / 6.8 |
| Decay 8,000 (on-policy start) | 41.15 / 9.74 / 1.39 / 1.5 / 0.34 / 4.5 | 35.49 / 16.47 / 1.01 / 1.9 / 0.16 / 5.4 | 37.98 / 10.29 / 1.48 / 3.4 / 0.27 / 6.0 | 45.93 / 17.93 / 1.18 / 2.1 / 0.32 / 4.1 | 44.98 / 17.89 / 1.11 / 2.1 / 0.41 / 4.4 | 34.36 / 17.19 / 1.11 / 1.1 / 0.26 / 5.0 | 43.92 / 22.29 / 1.07 / 1.6 / 0.29 / 5.2 |
| `both_slices_z` 200 | 41.18 / 10.21 / 1.33 / 1.7 / 0.33 / 3.7 | 35.81 / 16.37 / 1.00 / 2.0 / 0.16 / 4.6 | 38.41 / 10.99 / 1.41 / 3.4 / 0.28 / 5.3 | 45.49 / 17.75 / 1.15 / 2.5 / 0.33 / 3.5 | 46.09 / 20.40 / 1.06 / 2.1 / 0.42 / 3.4 | 35.45 / 16.91 / 1.15 / 1.0 / 0.27 / 4.1 | 44.12 / 22.95 / 1.07 / 2.0 / 0.27 / 4.2 |
| z400 refit 2,000 (the finish's start) | 41.08 / 9.87 / 1.36 / 1.9 / 0.36 / 4.4 | 36.35 / 17.11 / 1.01 / 2.0 / 0.17 / 5.6 | 38.40 / 10.92 / 1.43 / 3.5 / 0.28 / 6.0 | 45.94 / 18.09 / 1.15 / 2.4 / 0.33 / 4.1 | 45.32 / 19.42 / 1.07 / 2.6 / 0.42 / 4.2 | 34.82 / 16.17 / 1.14 / 1.4 / 0.28 / 5.0 | 44.34 / 23.11 / 1.06 / 2.1 / 0.31 / 5.2 |
| 6-bit finish 4,000 (the release) | 41.19 / 9.96 / 1.33 / 1.9 / 0.36 / 4.5 | 36.18 / 16.53 / 1.01 / 2.0 / 0.17 / 5.5 | 38.29 / 10.94 / 1.42 / 3.4 / 0.29 / 5.9 | 44.93 / 16.35 / 1.18 / 2.3 / 0.33 / 4.2 | 46.14 / 20.55 / 1.05 / 2.4 / 0.42 / 4.3 | 34.28 / 16.21 / 1.13 / 1.3 / 0.29 / 5.0 | 44.34 / 23.48 / 1.05 / 2.1 / 0.30 / 5.2 |

## On-policy run

The trunk changes only on-policy, with `both_heads_z`'s recipe ([phone-student](phone-student.md#on-policy-stage)),
which also distils the audio on the student's own rollouts.

- **Profile** (`grpo_profile --teacher-weight --park-states` from the decay's 8,000; raw
  `grpo_profile_slices/`): generation at 192 / 320 / 384 rows 14.5 / 20.2 / 23.2 ms a step (peaks 15.1 /
  23.4 / 27.6 GiB); π_old's pass and the update at micro-batch 1 / 2 / 4 1.36 / 1.26 / 1.18 s and
  8.14 / 7.72 / 7.35 s (peaks 20.9 / 23.9 / 28.0 GiB). The start's `kl_text` 0.13–0.14 and `kl_audio`
  0.76–0.90 (the heads' 1.3–1.4). The step attention (`fmha_cutlassF`) was 49% of the CUDA time; a
  Triton kernel replaced it since (1.6× at 320 rows, [sft-speed](sft-speed.md#fast-path)), and GRPO is
  not re-profiled on it. Left out: FP8 in the update (~12%, but it moves the teacher's targets and the
  policy's log-probabilities), `--bf16-adamw` (cannot hold a 1e-6 step in bf16 weights), 384 rows and
  micro-batch 4 (~1% and ~2%, peaking within 4 GiB of 32).
**The run** (commit 7a71224, HF prefix `both_slices_z`; ~16 s an update with its window's
generation, 176 s a validation on the 10 default sets, 2,193 rows) on `both_heads_z`'s caches (they
won over `both_heads_z2`'s noisy EN→VI copies; the launcher's `--pair-cache-dir` times the
`en_speech` rows), seed 45 for streams the trunk's run did not see:

```bash
T=/workspace/tranche/repo/cache
HF_HUB_DISABLE_XET=1 ./training/tranche/box/grpo_launch.sh both_slices_z \
  weights/student_slices14_decay8000.safetensors \
  --cache-dir $T/pho $T/vivoice $T/giga $T/en-vi/pho $T/en-vi/vivoice $T/en-vi/giga \
    data/cache/en-vi/en-vi-grounded-v2/train \
  --config-path weights/student_slices14/config.json --save-every 100 --keep-checkpoints 1 \
  --teacher-weight weights/grpo_twoway_best1400.safetensors --lr 1e-6 \
  --gen-frames 384000 --micro-batch 2 --park-states --seed 45
```

| Update | Selecting | chrF of 10 | speaker_sim | HNR dB |
|---|---|---|---|---|
| 0 | 37.94 | 39.22 | 0.290 | 4.59 |
| 200 | 38.74 | 39.78 | 0.289 | 3.73 |
| **400** (best) | 39.39 | 39.47 | 0.290 | 3.60 |
| 600 | 38.95 | 39.46 | | 3.51 |
| 800 | 38.88 | 39.69 | 0.292 | 3.48 |

- The text rose and HNR fell on every set: the GRPO term's BLEU advantages also move the audio
  tokens. Stopped at 800 by the rule (two validations without a new best); a refit gives the clarity
  back ([Refit](#refit)).
- **Distillation alone** (`opd_slices`, `--reward-coef 0`, the same streams, to 200) lost on every
  count: selecting 37.94 → 37.47, chrF of 10 39.22 → 38.46, speaker_sim 0.290 → 0.286, HNR 4.59 →
  3.42 dB, FLEURS-vi's end offset 1.3 → 2.2 s. This student starts close to the teacher (`kl_text`
  0.09, `kl_audio` 0.84 against the heads' 0.10 / 2.12), so the teacher's pull adds little and its
  leaning on the student's own audio ([on-policy-distillation](on-policy-distillation.md)) costs clarity.

## Refit

The text is the trunk's and the speech the slices': so after the on-policy updates the slices are
distilled again on the new trunk, off-policy, as Stage 1 trained them (`restart.sh
student-slices-refit-5090`, [student-slices](student-slices.md#training)).

- The probe from update 200 (`slices_z200_refit`, 0.43 s an update) gave the clarity back by 1,000:
  at 2,000 it beats the on-policy start on every count (selecting +0.24, mean +0.35, speaker_sim
  +0.012, HNR +0.05 dB), the trunk's teacher-forced text loss unchanged (0.8555).
- On the run's best (`slices_z400_refit`, d5a9ec4, seed 51): selecting / mean / speaker_sim / HNR
  39.02 / 41.13 / 0.303 / 4.86 at 1,000, 38.72 / 40.89 / 0.307 / 4.93 at 2,000. Against the on-policy
  start +0.40 selecting, +0.35 mean, +0.014 speaker_sim at the same clarity; it ties the z200 refit's
  2,000, so the extra 200 on-policy updates bought nothing these sets see. The finish starts from
  its 2,000 (`weights/both_slices_z_refit.safetensors`).

## Phone finish

`pal6_slices_z` (`restart.sh student-slices-pal6-5090`, commit 04ccd80): the finish's recipe
([phone-student](phone-student.md#palettization)) from the z400 refit's 2,000. 0.21 s an update,
~4.5 min a validation, the GPU at 31.9 of 32 GB (a few recovered `expandable_segments` mapping
warnings); training KL 0.0022 at 130 (the heads finish's 0.0030 at 200). Validations of the 6-bit
model (seed 50), selecting / mean / speaker_sim / HNR: 38.71 / 40.87 / 0.306 / 4.97 at 1,000, 38.45 / 40.90 /
0.306 / 4.91 at 2,000, 38.75 / 40.92 / 0.306 / 4.94 at 3,000, 38.69 / 40.76 / 0.309 / 4.94 at 4,000:
within noise of its bf16 start. Update 4,000 snapped is the Hub's
`phone/pal6_slices_z4000_snap6.safetensors` (fp32, 5.39 GB; 2.69 GB in MLX bf16).

`finish_slices.sh` (a one-off, in git at 491422c) chained the refit on the best, the finish, the
snaps of both onto their 6-bit tables, their upload to the Hub's `phone/` and the test calls: each
step whose output exists skipped, a job without its final model stopping the chain, one copy at a
time, the outputs tied to the best they started from (`runs/slices_finish_best.txt`).

## Tests

`test_sets.sh` (13 sets, seed 43, batch 64, LAAL, voice scored; ~8.5 min a model; `slices_tests/`
with `table.md` and `paired.txt`). Every set healthy. chrF, and for the finish chrF / BLEU / length
ratio / median End Offset (s) / mean LAAL (s) / speaker_sim / HNR dB:

| Set | Decay 8,000 | z400 refit 2,000 | its snap | 6-bit finish 4,000, snapped (the release) |
|---|---|---|---|---|
| fleurs-vi/test | 39.97 | 40.18 | 39.97 | 39.96 / 10.40 / 1.31 / 1.7 / 2.85 / 0.35 / 4.5 |
| fleurs-en/test | 34.62 | 35.98 | 35.39 | 35.58 / 16.13 / 1.02 / 2.3 / 3.38 / 0.17 / 5.6 |
| multimed-vi/select | 38.37 | 38.52 | 38.16 | 38.25 / 10.83 / 1.43 / 3.6 / 2.74 / 0.29 / 5.9 |
| multimed-vi/final | 38.53 | 38.34 | 38.21 | 38.43 / 10.83 / 1.40 / 3.6 / 2.76 / 0.29 / 6.0 |
| giga-heldout/test | 66.36 | 66.19 | 65.96 | 66.44 / 40.67 / 1.24 / 2.4 / 2.07 / 0.36 / 5.1 |
| en-vi-val/cv27 | 44.95 | 44.81 | 45.31 | 45.68 / 17.86 / 1.19 / 2.5 / 2.64 / 0.33 / 4.2 |
| en-vi-val/libriheavy | 45.78 | 46.17 | 45.69 | 45.82 / 19.58 / 1.07 / 2.6 / 2.85 / 0.42 / 4.2 |
| en-vi-val-noisy/cv27 | 43.57 | 42.77 | 42.65 | 42.80 / 14.77 / 1.23 / 2.6 / 2.60 / 0.27 / 4.0 |
| en-vi-val-noisy/libriheavy | 43.70 | 43.92 | 43.80 | 44.20 / 18.34 / 1.08 / 2.7 / 2.85 / 0.36 / 4.1 |
| en-vi-val-en/cv27 | 35.35 | 34.85 | 35.21 | 35.22 / 17.10 / 1.12 / 1.2 / 2.16 / 0.29 / 5.1 |
| en-vi-val-en/libriheavy | 44.34 | 43.54 | 43.79 | 44.08 / 22.53 / 1.06 / 2.1 / 2.71 / 0.30 / 5.2 |
| en-vi-val-en-noisy/cv27 | 23.69 | 25.19 | 24.10 | 24.28 / 10.48 / 0.97 / 2.3 / 3.47 / 0.25 / 4.3 |
| en-vi-val-en-noisy/libriheavy | 35.84 | 36.08 | 35.84 | 36.42 / 17.94 / 0.98 / 3.1 / 3.48 / 0.27 / 4.9 |

| Model | chrF of 11 (no `-en-noisy`) | of 13 | BLEU of 11 | LAAL of 11 | speaker_sim of 11 | HNR of 11 |
|---|---|---|---|---|---|---|
| Decay 8,000 (on-policy start) | 43.23 | 41.16 | 17.33 | 2.54 | 0.298 | 4.93 |
| z400 refit 2,000 (bf16) | 43.21 | 41.27 | 17.98 | 2.64 | 0.309 | 4.95 |
| z400 refit 2,000, snapped | 43.10 | 41.08 | 17.63 | 2.64 | 0.311 | 4.95 |
| **6-bit finish 4,000, snapped** | **43.32** | **41.32** | **18.10** | 2.69 | **0.312** | 4.90 |
| Heads 6-bit finish ([student-heads](student-heads.md#tests), text only) | 42.48 | 40.90 | 17.81 | 2.87 | | |

Paired bootstrap of chrF (500 draws of the same rows):
- **Slices finish − heads finish**: of 11 +0.83 [+0.44, +1.21], of 13 +0.42 [+0.08, +0.78]. Better
  from Vietnamese (`en-vi-val/cv27` +4.53 [+2.15, +6.96], libriheavy +1.52 [+0.30, +2.85], MultiMed-ST
  select +0.86 [+0.44, +1.31], final +1.04 [+0.58, +1.48]); worse from English (FLEURS-en −2.47 [−3.29,
  −1.70], `en-vi-val-en-noisy` cv27 −1.96 [−3.87, −0.40], libriheavy −1.68 [−3.03, −0.58]).
- **Against the on-policy start**: the refit −0.02 [−0.36, +0.28], its snap −0.13 [−0.46, +0.18], the
  finish +0.09 [−0.25, +0.38]; FLEURS-en is the one gain past noise (+1.36, +0.77, +0.96).

The on-policy stage and its refit bought FLEURS-en (+1 chrF), BLEU (+0.8) and speaker similarity
(+0.014) for 0.15 s of LAAL, and the 6-bit finish keeps it all. Against the heads release the slices
finish translates better from Vietnamese, worse from real and noisy English, waits 0.18 s less
(LAAL) and sounds more like the speaker (the gate's 5 FLEURS rows each way: 0.34 / 0.27 against
0.21 / 0.13, HNR 3.8 / 6.3 dB against 3.2 / 4.8).

## Mac and Swift gate

The Mac path ([phone-student](phone-student.md#to-the-phone)) on 5 FLEURS dev rows each way, seed 42,
through an export of one Core ML model a slice (since replaced by the fused one; records in
`/Volumes/data/hibiki-zero-evals/mac/slices-gate/`, models in
`/Volumes/data/models/hibiki/weights/student_slices14/`). Five sampled rows check that the path runs
and the tables survive; the 13-set tests compare the models.

| Model | VI→EN chrF / BLEU / EOS / speaker_sim / HNR | EN→VI chrF / BLEU / EOS / speaker_sim / HNR |
|---|---|---|
| z200, MLX bf16 | 54.32 / 22.56 / 1 of 5 / 0.32 / 2.1 | 52.85 / 27.21 / 0 of 5 / 0.19 / 5.1 |
| z200, Core ML 6-bit (plain export) | 49.15 / 16.46 / 0 of 5 / 0.31 / 3.2 | 45.70 / 23.70 / 3 of 5 / 0.13 / 5.4 |
| refit snap, MLX bf16 (`refit_snap6_bf16`) | 54.22 / 18.97 / 3 of 5 / 0.38 / 3.9 | 45.33 / 25.33 / 2 of 5 / 0.21 / 6.0 |
| refit snap, Core ML 6-bit (`refit_snap6_ane6`) | 55.98 / 26.15 / 4 of 5 / 0.31 / 3.8 | 46.42 / 22.92 / 1 of 5 / 0.24 / 6.7 |
| finish 4,000 snap, MLX bf16 (`pal6_snap6_bf16`) | 42.74 / 12.85 / 2 of 5 / 0.41 / 3.0 | 45.58 / 22.17 / 1 of 5 / 0.16 / 5.6 |
| finish 4,000 snap, Core ML 6-bit (`pal6_snap6_ane6`) | 55.59 / 23.69 / 3 of 5 / 0.34 / 3.8 | 48.68 / 25.87 / 1 of 5 / 0.27 / 6.3 |

- The snapped weights reach the Neural Engine as MLX runs them: the plain export's 5–7 chrF loss is
  gone. The finish's MLX VI→EN 12 chrF under its Core ML is sampling (row by row the models make the
  same errors; the gap sits in two rows whose samples took other words).
- Through the Swift CLI on the M4 Pro: trunk 11.8, slices 3.4, host 2.0 ms a frame (the finish).

## Release

`release/student_slices_coreml6/` (2026-11-28; moved to the Hub's `archive/` 2026-12-05): the finish's snap staged in bf16 (`pal6_snap6_bf16`)
and exported by `export_lm_coreml.py --bits 6`: `lm-trunk.mlmodelc` 704 MB, `lm-depformer.mlmodelc`
80 MB (9 slices, top-k 250 Gumbel-max sampling, `lm_coreml.depformer_top_k` 250), slice 0's table 49
MB and the 16-codebook Mimi decoder; 1.82 GB in 17 files, ~6 min on the M4 Pro (peak 10.6 GB). On
the Mac `/Volumes/data/models/hibiki/weights/student_slices14/pal6_snap6_ane6f/` (with the card). On
the first 20 FLEURS dev rows each way through the Swift CLI against the one-model-a-slice export
(`swift_gate.py`, seed 42, `mac/slices-gate/*_swift20/`): VI→EN chrF 49.01 / 49.49, EN→VI 34.69 /
32.20, speaker_sim 0.37 / 0.38 and 0.16 / 0.17, HNR 4.3 / 4.4 and 6.1 / 5.8 dB: the same model
within sampling noise.

## Speech Live

The app ([speech-live](speech-live.md)) counts a `depformer_parallel` folder complete
with `lm-depformer.mlmodelc` and `lm-depformer-embeddings.bin` (reading both mapped tables through at
load). iPhone 13 Pro Max, `--file two-turns-vi.wav`, wired, thermal fair or nominal, two runs: 60 and
58 ms a frame (p50; p90 67 / 62, max 95 / 84), the Core ML LM all of it, ≤ 0.6 s behind, first words
3.3–3.4 s into the turn, peak footprint 716–721 MB; the heads release between them 53 ms (p90 60),
4.7 s, 719 MB. Files: `/Volumes/data/hibiki-zero-evals/mac/slices-phone/speechlive-2026-11-28/`.

## Voice

The user heard the voice on the phone as fragile, "an old man" (2026-11-28). HNR dB per run, the same
inputs through the Swift CLI on the Mac at the app's input level (−20 dBFS peak) and main's (−6),
seeds 1 and 2, against the phone's own `translation.wav` (what the app hands the speaker) and the 3B
teacher (`twoway_grpo1400_mlx_q6`, MLX); `voice_ab.py` in `/Volumes/data/hibiki-zero-evals/mac/slices-phone/`:

| Input (its own HNR) | Slices, phone | Slices, Mac, app level | Slices, Mac, main level | Heads, Mac | Teacher, Mac |
|---|---|---|---|---|---|
| FLEURS clip (8.0) | 4.9, 4.6 | 4.5, 4.6 | 4.6, 4.2 | 2.9–4.2 | 3.1, 5.6, 6.7 |
| The user's mic, turn 1 (6.7) | | 4.0, 4.6 | 4.0, 3.2 | 0.8–5.3 | 8.7, 9.9, 8.9 |
| The user's mic, turn 2 (6.3) | 5.7 | 5.3, 4.5 | 6.4, 7.2 | 2.9–6.5 | 10.1, 8.5, 10.0 |

- **The app does not thin the voice; the model does**: the phone scores as the Mac with the same
  model at either level; on the user's speech the teacher keeps 8.5–10.1 dB and the student 3.2–7.2.
  The slices keep more than the heads (speaker_sim on the clip 0.35–0.41 against 0.01–0.20; the
  teacher 0.39–0.51). Not measured: the speaker and Apple's voice processing on the playback path.
- On the user's 7 mic clips (seeds 1 and 2, HNR dB / speaker_sim; files to listen to in `listen/` of
  `/Volumes/data/hibiki-zero-evals/mac/slices-voice-fix/`):
  - **Not the sampling** (`sweep.py`): audio 0.8 / 250 down to 0.2 / 25 score 4.2–4.8 dB, the teacher 8.4.
  - **Codebooks 8–15, the last slice's, add noise** (`decoder_ab.py`): decoded from 0–7 alone 3.78 →
    4.55 dB in the Swift CLI (higher in 13 of 14 pairs, the same texts), 5.26 → 6.35 in MLX, where the
    teacher's 8–15 cost nothing. The Swift runtime takes a decoder of fewer codebooks than `dep_q`
    (`export_mimi_coreml.py --decoder-codebooks 8`): `pal6_snap6_ane6f_cb8/` on the Mac,
    `student_slices_coreml6_cb8` on the phone. The user: clearer, not enough.
  - **The slices are too small** (`arch_ab.py`, MLX, primed `speaking="vi"`): the slices 3.91 / 0.226
    (decoded from 8: 4.62 / 0.225), the depformer student (8 slices of 1024 × 3, its own 10-layer
    trunk) 5.97 / 0.285, the teacher 7.67 / 0.249; on two clips the slices fall to noise (−4.5 to 0.7
    dB) where it holds 3–8. The user heard it clearer: hence the wide slices. The primer is a stranger's
    voice, which the teacher keeps far more than the students: unprimed, the teacher scores 0.401 against
    the depformer student's 0.279 ([speech-live](speech-live.md#voice-in-a-live-turn)).

## Wide slices

9 slices of 1024 × 3 on the release's frozen trunk ([student-slices](student-slices.md#training)). They
win if their validations' voice passes the release's on the seven sets (`runs/pal6_slices_z/val_log.jsonl`,
update 4,000), then if their Core ML export, decoded from 16 codebooks and from 8, sounds clearer on
the user's clips (`arch_ab.py`).

- `student_slices14_wide_warm_stage1` (the teacher's start; commit 1b642ef, 0.568 s an update, 27.8 GiB)
  passed the first, so the random start is not run; stopped at 12,000 for the phone (that pair on the
  Hub's `checkpoints/`). Means of the seven, HNR above the release's on every set from 8,000 (a rerun of
  the release moved HNR 0.1–0.15 dB a set, speaker_sim ±0.01); teacher-forced on `en-vi-grounded-v2/validation`:

  | Update | HNR dB | speaker_sim | chrF | semantic / cb 1–7 / cb 8–15 |
  |---|---|---|---|---|
  | release (`pal6_slices_z` 4,000) | 4.93 | 0.308 | 40.8 | 1.900 / 3.861 / 4.799 |
  | 4,000 / 8,000 / 12,000 | 5.39 / 5.54 / 5.66 | 0.311 / 0.310 / 0.317 | 41.2 / 41.0 / 40.7 | 1.882 / 3.641 / 4.570 at 12,000 |

  Records (`compare_val.py` among them): `student_slices14_wide_warm_stage1/`.
- **On trial** (not released): update 12,000 staged as `student_slices14_wide/wide12k_bf16` and exported
  the same way in 9 min (peak 12.8 GB), its slices palettized as trained, not snapped:
  `lm-depformer.mlmodelc` 377 MB, slice 0's table 94 MB. `wide12k_ane6f/` has the 16-codebook decoder,
  `wide12k_ane6f_cb8/` the 8-codebook one (2.0 GB each, `/Volumes/data/models/hibiki/weights/student_slices14_wide/`).
  Swift CLI on the M4 Pro, one row: trunk 12.0, slices 4.4, host 3.6 ms a frame. Both are in Speech
  Live's Documents on the user's iPhone as `student_slices_wide12k_coreml6` and `_cb8`.
- **On the user's mic clips** (`arch_ab_wide.py` as `arch_ab.py`, 14 runs a model; `mac/slices-wide12k/`): HNR /
  speaker_sim 5.66 / 0.204 from codebooks 0–7, 5.21 / 0.205 from all 16, against the depformer student's 5.97 /
  0.285, the release's 4.62 / 0.224 and the teacher's 7.83 / 0.232. Paired with the depformer student: HNR −0.31 dB
  (higher in 7 of 14, standard error 0.57), speaker_sim −0.081 (lower in 12 of 14, standard error 0.025). Width
  fixed the clarity, not the likeness: the frozen trunk is the heads student's (a reading, not tested).
- **The finish with the trunk training** (`student_slices14_wide_joint`; user: "unfreeze the trunk and do a short
  finish with low learning rate"; its arguments in the records' `train_args.json`): from 12,000, the whole model
  distilled from the 3B at 5e-6, the text loss at full weight, every layer checkpointed (whole batches and 7
  checkpointed layers ran out of the 32 GB; 0.89 s an update at 22.8 GB). Stopped after update 500 against 12,000
  rescored at the same commit and seed (`base12k_s52/`): chrF 40.8 → 38.4 (FLEURS EN→VI 35.7 → 31.0, its rows in
  English 19 → 38 of 392, rows ending with text EOS 135 → 234 a set), speaker_sim 0.316 → 0.333, HNR 5.63 → 5.64:
  the joint stage's drift within 400 updates at the full rate, so likely the 3B's teacher-forced text rather than
  the step size (`--text-loss-weight 0` untested). Records: `box-62513802/student_slices14_wide_joint/`.

## Not yet

- The user's listening to the wide slices on the phone; if they win, their decay
  (`restart.sh student-slices-wide-warm-decay-5090`, which branches from update 16,000: wide Stage 1
  stopped at 12,000, so point it at that pair first), the 6-bit finish and a release.
- The iPhone 13 Pro Max gate of the finished model (10 minutes in HibikiBench), the user's
  ([lm-npu](lm-npu.md#next)).
