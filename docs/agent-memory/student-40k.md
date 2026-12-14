# The 40k phone student

Read when touching `box.py`'s `STUDENT_40K`, `STUDENT_STAGE1` or `student_40k*` runs, the recovery repo's
`student_slices14_40k/`, or running, scoring or shipping the clean-start phone student of the 40k teacher. Back to
[CONTEXT.md](../../CONTEXT.md) · [Start](#start) · [Stage 1](#stage-1) · [Not yet](#not-yet). The plan:
[04_phone_student](../upstream_3b_plan/04_phone_student.md#3-clean-start-training-recipe-stages-13); the slices'
design and speed: [student-slices](student-slices.md); what every student shares: [phone-student](phone-student.md);
Colab: [cloud-sft](cloud-sft.md#colab).

## Start

The teacher is `release/40k/` of the recovery repo (user, 2026-12-12: "name this check point model 40k"): `grpo_40k`'s
update 1,800 ([cloud-sft](cloud-sft.md#runs)), fp32, its config the direction toggle's
(`upstream_3b_vi6k_direction`'s, naming `model.safetensors`), with the tokenizer, Mimi and a card.

The student is cut from it on the Mac before any training, so its trunk, its slices and its delays are all the
teacher's:

```bash
python -m training.student.cut --weight weights/release/40k/model.safetensors \
    --config-path weights/release/40k/config.json --num-layers 14 --codebooks 16 --out-dir weights/student_tmp_heads14
python -m training.student.cut_slices --weight weights/student_tmp_heads14/model.safetensors \
    --config-path weights/student_tmp_heads14/config.json --dim 1024 --num-heads 16 --layers 3 --parallel 8 \
    --audio-from weights/release/40k/model.safetensors --audio-layers 0,2,5 --out-dir weights/student_slices14_40k
```

- The release's config is the toggle's: `cut.py` and `cut_slices.py` name their own weight and tokenizer, so the
  student keeps the `direction` table.
- Cut 2026-12-12 (8 s, then 80 s at 11 GB of RAM): main layers 0, 2, 4, 6, 8, 10, 12, 15, 17, 19, 21, 23, 25, 27,
  16 codebooks a stream, delays `[0, 0, 2 × 15]` each stream; 288 tensors, **1.783B parameters** in fp32 (571.4M in
  the 9 slices), 7.1 GB.
- Checked before training, as the plan asks: the config's `direction` table (`direction.toggled`), all 288 tensors
  loaded strictly at the file's shapes, and one CPU forward of 12 frames under each direction: finite logits, the
  two directions' text logits apart (max 3.16). On the Mac's conda torch that forward loads a second libomp: run it
  with `OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE`.
- `student_slices14_40k/{config.json,model.safetensors}` are in the recovery repo, where `box.py`'s `fetch_start`
  gets them; `student_tmp_heads14` is deleted.

## Stage 1

`box.py`'s `STUDENT_STAGE1`: the whole student distilled from the 40k teacher (KL, `--teacher-weight
weights/release/40k/model.safetensors --teacher-config` the toggle's) on Tier 1 and its repeat rows
(`DATA_40K + REPEAT_40K`, rooms in half the streams), `--first-codebook-weight 10 --acoustic-ar-weight 3`,
validated on `box.EVALS`. On Colab's A100 (40 GB, bf16 only): `--bf16-adamw`, 8,192-frame updates and `--park-states`.
On the RTX 5090 the narrow slices' joint stage peaked at 25.9 GiB at 12,288 frames in bf16, and the wide slices
added ~11 GiB frozen ([student-slices](student-slices.md#speed)): 12,288 would not fit the A100's 40 GB. At 8,192 the
estimate is ~29 GiB: the student's bf16 weights, gradients and AdamW moments 13.3 GiB, the teacher in bf16 5.8 GiB,
activations ~10.

- **Rate probe** (`student_40k_lr1e-5`, `_lr3e-5`, `_lr5e-5`): 1,500 updates each at a constant rate, 5% warmup,
  a validation every 750, seed 60 (the same batches each). The run takes the highest rate whose text and acoustic
  losses fall cleanly and whose FLEURS dev chrF rises, short of overshooting the warm trunk. Colab gives the account
  one A100 at a time (a second `colab new` is refused, "precondition failed"), so the probes ran in turn, 3e-5 first;
  being clean, 5e-5 next; 1e-5 would have run only had 3e-5 overshot.
- On the A100 (2026-12-12, `cd2ed84a`): 0.72 s an update at 8,192 frames (~11,400 frames/s, no data wait); a
  validation (the 4 sets and the repeat sets, voice scored, `--park-states`) 128–205 s; no OOM. A probe costs ~12
  units with its VM's setup. Raw: `/Volumes/data/hibiki-zero-evals/colab-student_40k-2026-12-12/`.

| At update 1,500 | 3e-5 | 5e-5 |
|---|---|---|
| Training loss (text / audio) | 1.403 (0.722 / 0.681) | 1.458 (0.782 / 0.676) |
| Teacher-forced validation, VI→EN / EN→VI | **4.776 / 3.920** | 4.849 / 3.969 |
| FLEURS dev chrF, VI→EN / EN→VI (750 → 1,500) | 19.45 / 19.21 → **20.92 / 20.10** | 19.35 / 18.40 → 19.97 / 19.09 |
| 1–5 s turns chrF, VI→EN / EN→VI | **23.77 / 20.56** | 21.18 / 19.21 |
| Repeat sets chrF, VI / EN | **19.95 / 32.62** | 16.97 / 25.42 |
| FLEURS end offset, VI→EN / EN→VI | 2.7 / 1.9 s | 2.9 / 2.7 s |
| FLEURS speaker similarity / HNR, VI→EN | 0.36 / 6.5 dB | 0.35 / 7.3 dB |

- Both rates' losses fell cleanly (gradient norms 5–8 past warmup); 5e-5 read lower on every text measure at the
  same updates and batches, so the run is **3e-5**. The chrF of ~20 is the cut's: half the teacher's layers gone.
- **The run** (`student_40k`): from the 3e-5 probe's 1,500 pair (its moments; its first 1,500 updates kept), constant
  3e-5, seed 61, a validation every 8,000 updates, a pair every 4,000; off when 2 validations bring no +0.3 chrF
  (the 3B's stable-phase rule), at most 100,000 updates. One 23 h Colab segment holds ~100,000 at 0.72 s, ~210 units.

- Its first segment (`colab_job.sh A100 b32b9ff0 23 segment student_40k`, VM from 2026-12-13 00:25 +07): 0.73 s an
  update, the 4 sets' validation 148–234 s. Validations (the 4 sets' mean is the stop rule's; speaker similarity
  VI→EN / EN→VI on FLEURS dev):

| Update | Mean | FLEURS dev VI→EN / EN→VI | 1–5 s turns | Repeat sets | Speaker sim. | Teacher-forced |
|---:|---:|---|---|---|---|---|
| 1,500 (probe) | 21.34 | 20.92 / 20.10 | 23.77 / 20.56 | 19.95 / 32.62 | 0.36 / 0.19 | 4.776 / 3.920 |
| 8,000 | 30.98 | 26.47 / 27.69 | 42.63 / 27.12 | 41.70 / 39.80 | 0.41 / 0.20 | 4.062 / 3.410 |
| 16,000 | 34.66 | 29.21 / 31.94 | 47.21 / 30.27 | 45.77 / 49.10 | 0.46 / 0.23 | 3.912 / 3.288 |
| 24,000 | 36.71 | 31.78 / 33.18 | 51.02 / 30.87 | 45.53 / 50.54 | 0.42 / 0.21 | 3.813 / 3.223 |
| 32,000 | 37.62 | 32.81 / 35.06 | 51.49 / 31.13 | 49.49 / 47.30 | 0.41 / 0.25 | 3.792 / 3.172 |
| 40,000 | 38.85 | 33.16 / 36.23 | 53.63 / 32.37 | 48.32 / 50.23 | 0.42 / 0.22 | 3.744 / 3.136 |
| 48,000 | 38.71 | 32.62 / 35.47 | 54.08 / 32.67 | 49.64 / 48.71 | 0.46 / 0.25 | 3.740 / 3.114 |
| 56,000 | 39.72 | 33.54 / 37.15 | 54.43 / 33.75 | 36.46 / 50.92 | 0.43 / 0.25 | 3.709 / 3.094 |
| 64,000 | 40.07 | 33.85 / 37.91 | 54.98 / 33.54 | 41.36 / 55.99 | 0.43 / 0.25 | 3.671 / 3.084 |
| 72,000 | 40.16 | 34.67 / 37.21 | 55.30 / 33.44 | 49.67 / 51.98 | 0.43 / 0.24 | 3.658 / 3.063 |
| 80,000 | 40.55 | 34.57 / 38.09 | 56.33 / 33.20 | 42.92 / 50.98 | 0.45 / 0.26 | 3.678 / 3.070 |
| 88,000 | 40.49 | 34.63 / 36.96 | 56.42 / 33.96 | 30.37 / 54.48 | 0.40 / 0.24 | 3.661 / 3.042 |

- The trainer's "best" line is the FLEURS dev pair's mean (27.08, 30.57, 32.48, 33.93). EN→VI's voice stays ~0.2–0.25
  on FLEURS dev against VI→EN's ~0.4: the Stage 1 voice gate's concern. At 24,000 `yodas-en/short` had 10 empty
  turns of 400 and FLEURS VI→EN ended 3.5 s after the source; both were back (1, 3.0 s) at 32,000.

- It ended at its 88,000 pair by the user's call (2026-12-13: "can start the decay after the next checkpoint"), the
  gains down to ~0.4 a validation and 88,000 flat (40.49); the stop rule had not fired (48,000 and 72,000 stale, each
  followed by a gain). The segment was stopped by hand at 19:32 +07 (killing its launcher), ~19 h of VM.
- The Hub gets a run's pairs at its validations only (`hf_sync`), and the VM keeps one (`--keep-checkpoints 1`): the
  84,000 pair the user named never reached the Hub, so a run's next pair to branch from is its next validation's.
  The VM's own `job.log` goes with the VM: copy it first (`stage1-seg1.vm-job.log` beside the launcher's output).
- **The decay** (`student_40k_decay`): from the 88,000 pair, 3e-5 to 0 as 1 - sqrt over 10,000 updates (~11% of the
  constant phase) on Tier 2 (`curation_anneal.parquet`) and the 40k repeat rows, a third of the streams one sentence,
  seed 62, a validation every 2,000 and a pair every 1,000; `box.py segment` averages the last 5 when it ends and
  scores the average and the final.
- It ran 2026-12-13 19:33–22:38 +07 (`colab_job.sh A100 ecb1b12 8 segment student_40k_decay`, ~1 h of VM setup,
  0.73 s an update, ~27 units; `decay-seg1.log`). Tier 2 planned 2.40 M rows (5,083 h) against Stage 1's 15.6 M
  (35,425 h); the 10,000 updates saw a quarter of its 39,768 batches. Every validation passed health:

| Model | Mean | FLEURS dev VI→EN / EN→VI | 1–5 s turns | Repeat sets | Speaker sim. | Teacher-forced |
|---|---:|---|---|---|---|---|
| Update 2,000 | 41.82 | 36.61 / 37.87 | 57.97 / 34.85 | 35.17 / 55.72 | 0.45 / 0.25 | 3.596 / 2.995 |
| 4,000 | 42.73 | 36.63 / 39.44 | 59.07 / 35.79 | 35.11 / 55.53 | 0.44 / 0.26 | 3.574 / 2.972 |
| 6,000 | 42.81 | 38.14 / 38.99 | 58.96 / 35.14 | 44.57 / 56.12 | 0.45 / 0.27 | 3.541 / 2.955 |
| 8,000 | 43.60 | 38.97 / 40.36 | 59.66 / 35.42 | 41.07 / 57.04 | 0.45 / 0.26 | 3.527 / 2.946 |
| 10,000 | 43.76 | 38.60 / 40.24 | 60.54 / 35.66 | 43.31 / 59.74 | 0.45 / 0.27 | 3.524 / 2.938 |
| **Final (10,000), scored** | **43.95** | 38.37 / 41.16 | 60.93 / 35.32 | 43.32 / 60.76 | 0.45 / 0.26 | |
| Average of 6,000–10,000 | 43.60 | 38.57 / 39.96 | 59.65 / 36.23 | 44.46 / 58.65 | 0.46 / 0.27 | |

- The decay gave +3.5 on Stage 1's 40.49 and lowered both teacher-forced losses every validation. The final and the
  average differ by less than two scorings of the one 10,000 model (the validation and `score`, up to 0.9 a set); the
  final leads on the selecting pair (39.77 against 39.27) and the mean, so it is Stage 1's model
  (`student_40k_decay/checkpoints/model_step010000.safetensors`; MLX 6 bits, 1.59 GB, in
  `weights/student_40k_decay/final_mlx_q6/`, `convert_mlx --bits 6` with `student_slices14_40k/config.json`).

## The Stage 1 voice gate

Passed (2026-12-13, [04_phone_student](../upstream_3b_plan/04_phone_student.md#3-clean-start-training-recipe-stages-13)):
Stage 1's model in MLX 6 bits on the user's 9 mic recordings as Speech Live runs them (the gate's turns, low-passed,
a fresh stream each, no primer), seeds 1–5, temperature 0.8, `vi-en` (the recordings are the user's Vietnamese), the
same turns and script as [speech-live](speech-live.md#voice-in-a-live-turn)'s table (`voice_gate.py`, 45 runs a
row, outputs in `wav/`, `/Volumes/data/hibiki-zero-evals/mac/student40k-voice-gate-2026-12-13/`):

| Model | speaker_sim | Seed sd in a recording | Runs < 0.2 | Lowest | HNR dB | Runs with Vietnamese text |
|---|---|---|---|---|---|---|
| **This student** | **0.384** | 0.058 | **0 of 45** | 0.245 | 8.0 | 4 (a word each) |
| The 40k teacher (`upstream40k_grpo1800_mlx_q6`) | 0.396 | 0.059 | 0 | 0.244 | 8.6 | 0 |
| `student_dep10` (shipped), 2026-12-12 | 0.279 | 0.066 | 6 | | 6.5 | 11 |
| `twoway_grpo1400`, 2026-12-12 | 0.401 | 0.060 | 0 | 0.226 | 7.7 | 11 |

- Paired by recording: against `student_dep10` +0.105 (SE 0.012, 9 of 9 up); against its teacher −0.013 (SE 0.009,
  2 of 9 up). The gate (mean ≥ 0.36, at most 1 run under 0.2) passes with no run under 0.2. A recording's seeds
  still spread sd ~0.06, as every model's do: the voice is a draw a sentence.
- FLEURS dev (the plan's `≥ 0.30` there): VI→EN 0.45, EN→VI 0.26, against the 40k teacher's 0.50 / 0.30 at its
  update 1,800 (`hf-grpo_40k-2026-12-12/job.log`): the student keeps ~88% of each. EN→VI under 0.30 is the
  teacher's level (0.2976), not the student's loss. The mic clips are all Vietnamese, so they test VI→EN's voice only.
- Not run: the plan's cb8 arm. The student keeps all 16 codebooks and passes; on the 3B dropping codebooks 8–15
  cost 0.06–0.07 on FLEURS and 0.08–0.20 on these clips ([lm-npu](lm-npu.md)).

## Stage 2

On-policy distillation from the 40k teacher and z-scored GRPO together (`--kl-coef 1`, the plan's 1e-6), from Stage
1's model. Profiled first on the Colab A100 (`box.py grpo-profile START -- --config-path <the student's>
--teacher-weight <40k> --kl-coef 1 --park-states --micro-batch 1 2 4 8`; the extra arguments override `anchored`'s
and are fetched too) to size its generation batch and micro-batch.

- **The profile** (`colab_job.sh A100 41ccb3a 3 grpo-profile ...`, 2026-12-13 23:05–23:55 +07, ~8 units;
  `stage2-profile.log`, `stage2-profile.json`): resident 25.8 GiB (3.3 while generating, the teacher and AdamW parked).
  A window's generation per update at 192 / 384 / 512 rows of 1,200 frames 8.83 / 7.50 / 7.22 s (peaks 15.9 / 28.5 /
  36.7 GiB); π_old's pass and the update at micro-batch 1 / 2 / 4 1.78 + 8.34, 1.42 + 6.75, 1.18 + 5.96 s (peaks
  25.8 / 29.7 / 35.6 GiB), 8 out of memory. The first update's ratio deviation 0; the start's `kl_text` 0.13–0.16,
  `kl_audio` 0.46–0.51 (the narrow slices student's 0.76–0.90, [slices-runs](slices-runs.md#on-policy-run)); final
  BLEU 29.4 on the profile's rollouts.
- **The run** (`student_40k_grpo`): 384 rows (`--gen-frames 460800`; 512 would leave 3 GiB of 40 for 4% less time)
  and micro-batch 4, ~14.6 s an update and an evaluation every 200 (~0.8 s an update more): ~1,300 updates in a 7 h
  segment, ~67 units. grpo.py's defaults otherwise (32 streams of 4, τ 20, 2,000 updates at most), seed 63. Stopped
  by the plan's rule: 2 evaluations without a new best on the selecting chrF or the mean.
- It ran ~45 s an update, not 14.6: grpo.py saves a pair every 20 updates by default, a GRPO pair is 21.4 GB (the
  fp32 model 7.1, AdamW's states 14.3), and the Colab VM's disk writes ~25 MB/s (update 200's AdamW file took 11 min),
  host RAM full (80 of 85 GB). Each save waited on the last, the GPU idle ~5 min a window. The profile saves nothing,
  so it could not show this: **on a Colab VM, save a GRPO pair at evaluations only** (`--save-every 200`).
  An update's own time held at ~10 s (π_old's pass and the update), generation as profiled.
- Its evaluations (the 4 sets' mean; FLEURS dev VI→EN / EN→VI chrF, speaker similarity, end offset):

| Update | Mean | FLEURS dev | 1–5 s turns | Repeat sets | Speaker sim. | End offset |
|---:|---:|---|---|---|---|---|
| 0 (Stage 1's model) | 43.33 | 38.41 / 40.13 | 59.38 / 35.38 | 42.23 / 58.32 | 0.45 / 0.26 | 2.1 / 1.2 s |
| 200 | **45.33** | 40.05 / 42.23 | 62.69 / 36.36 | 46.95 / 59.96 | 0.46 / 0.27 | 3.3 / 2.3 s |
| 200, the branch's start (its seed) | 44.97 | 39.97 / 41.92 | 62.25 / 35.72 | 48.34 / 59.70 | 0.47 / 0.27 | 4.0 / 2.2 s |
| 400 (the branch's 200) | 44.84 | 39.63 / 41.59 | 62.36 / 35.77 | 49.03 / 59.46 | 0.47 / 0.28 | 3.6 / 2.3 s |

- At 200 the text rose on every set (+2.0 on the mean) and the end offset grew ~1 s each way on FLEURS (EOS 357 / 375
  of 361 / 392, the repeat sets 103 / 110 of 119): latency to watch.
- It was stopped once update 200's model was on the Hub, and **`student_40k_grpo200`** went on from that model with
  AdamW anew (grpo.py loads no AdamW states), a pair at each evaluation, new streams (seed 64); its update n is the
  stage's 200 + n. ~18 s an update (20 at ~9.5 s and ~170 s of generation a window, the GPU 95–100% busy).
- **Ended at stage update 400** (2026-12-14 05:20 +07; ~55 units in all: the profile 7.7, the first run 31.7, the branch 15.9), Stage 1's model kept: the
  plan's GRPO rule selects only a checkpoint with FLEURS end offset ≤ 3.0 s (03_grpo_and_eval.md), and neither
  evaluation had one (VI→EN 3.3–4.0 s against Stage 1's 2.1); two evaluations without an eligible best end it. The
  text rose by 200 and then stood (the branch 44.97 → 44.84), while the turns ended later: the VI→EN repeat set's
  end offset 1.7 → 4.9 → 5.2 → 7.5 s with 16 of its 119 turns unended, FLEURS VI→EN EOS 361 → 354–360 of 361. The
  40k teacher's own GRPO cut its end offsets (5.2 / 3.0 → 1.5 / 0.8 s) anchored to itself at β 0.02 and 2e-7; here
  the 40k teacher's distillation (`--kl-coef 1`) at 1e-6 let them grow.

## Not yet

- A Stage 2 that keeps the end offset (the teacher's own recipe: anchored to the student at β 0.02, 2e-7; or the
  latency in the reward), or none: Stage 1's model on to 6-bit Core ML and 4-bit QAT. The user's call.
- Stage 3 (the frozen-trunk slice refit), then the shipped student's voice gate again and 4-bit QAT.
