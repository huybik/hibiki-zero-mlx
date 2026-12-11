# Phone student

Read when touching `training/student/cut.py`, `training/student/palettize.py`, `streams.model_rows`,
`train.py --teacher-weight`, `--palettize-bits` or `--park-states`, or when cutting, distilling,
finishing, exporting or choosing a smaller model for the phone. Back to [CONTEXT.md](../../CONTEXT.md) ·
[Which student ships](#which-student-ships) · [Cut](#cut) · [Training a student](#training-a-student) ·
[Distillation](#distillation) · [On-policy stage](#on-policy-stage) · [Palettization](#palettization) ·
[Parking](#parking) · [To the phone](#to-the-phone) · [Speech Live](#speech-live) · [Checks](#checks) ·
[Depformer student](#depformer-student) · [Not yet](#not-yet). The heads student is in
[student-heads](student-heads.md), the slices student in [student-slices](student-slices.md), its
runs and phone model in [slices-runs](slices-runs.md); the Core ML LM in [lm-npu](lm-npu.md).

The 3B misses real time on the A15 (148 ms an 80 ms frame, 3.5 GB, [swift-runtime](swift-runtime.md#device-test)),
so the phone model is a smaller copy of it (the 3B was the user's choice, 2026-11-01: one
tokenizer, codec and runtime from training to the phone; Hibiki-M 1B shares Mimi and the tokenizer
but knows only FR→EN): a student cut, after GRPO (user, 2026-11-13), from the two-way model's GRPO
update 1,400 (the teacher: `weights/grpo_twoway_best1400.safetensors`, the Hub's
`grpo_twoway/best/best_step001400.safetensors`) and scored both ways (user, 2026-11-10). The
recipe now: cut → off-policy distillation → on-policy stage → 6-bit finish → snap → Core ML.

## Which student ships

- **The depformer student** (`student_dep10`, GRPO update 2,000) ships in 6-bit Core ML,
  `release/student_grpo2000_coreml6/` (user, 2026-12-05; [Depformer student](#depformer-student)),
  and in MLX, `release/student_grpo2000_mlx_q6/`, which overheats the phone's GPU. Test chrF mean of
  11 sets 39.48, the lowest of the three, but the clearest voice and nearest the speaker's on the
  user's mic clips ([slices-runs](slices-runs.md#voice)).
- **Archived** on the Hub (`archive/`, out of Speech Live's list; user, 2026-12-05): the slices
  student (`archive/student_slices_coreml6/`, 43.32, a hoarse voice; [slices-runs](slices-runs.md#release))
  and the heads student (`archive/student_heads_coreml6/`, 42.48, the speaker's voice lost;
  [student-heads](student-heads.md#release)).

## Cut

`python -m training.student.cut --weight <parent> --out-dir <dir>` cuts a parallel-heads student
([student-heads](student-heads.md)), the only kind it cuts: `<dir>/config.json` and
`<dir>/model.safetensors`, every kept tensor copied whole from the parent, the heads fresh. A slices
student is made from a heads student by `training.student.slices` ([student-slices](student-slices.md#making-it)).

```text
parent (28 layers, 16+16 codebooks, depformer 6 layers x 9 step slices)
  main layers      --layers 0,3,... | --num-layers 10 (spread: 0,3,6,9,12,15,18,21,24,27)
  emb (inputs)     target 0..k-1, then source 0..k-1 (parent emb 0..k-1, 16..16+k-1)
  depformer        dropped: k linear heads in its slot (heads.py), seeded by --seed
  unchanged        text_emb, text_linear, out_norm
```

- `--codebooks` (k, default 8; the shipped cut 16, `--num-layers 14`) keeps the target's and the
  source's first k: Mimi's codebooks are residual, so they are the cache's first k. The step
  schedule (moshi builds a one-layer depformer from it before the heads replace it) is cut to the
  first k steps, whose slices must be the parent's 0..m without gaps.
- The config is the parent's with `num_layers`, `n_q` (2k), `dep_q` (k), `delays` (text, the
  target's `heads.delays`, then the source's first k), the schedule cut alike, `"audio_heads":
  "parallel"`, its own weight (`moshi_name`) and tokenizer (`tokenizer_name`). moshi hands every
  config key to the model, so the cut's record goes into the weight's metadata (`student`,
  `student_of`) beside the parent's own (its `text_tokenizer`, which `run_tokenizer` follows).
- The cut builds the student on the meta device and requires every tensor's name and shape to
  match its parent's; it is deterministic from the parent and the `student` record (the seed among it).

## Training a student

`training.finetune.train --config-path <dir>/config.json --model-weight <dir>/model.safetensors`:
`get_mimi` follows the config (k codebooks), and each stream is assembled at the cache's layout
(`[33, T]`, silence at 16 codebooks), then cut to the model's rows (`streams.model_rows`: text,
target 0..k-1, source 0..k-1). `validate.py`, `eval.py` and GRPO do the same. A run reads
`<dir>/config.json` at every load and its start weight on every resume, and neither syncs to the
run's Hub prefix: keep the student dir with the run, or recut it on a new box. A distillation
run's resume also needs its teacher in `weights/`, which is not on the prefix either.

Students train at peak 5e-5: a rate probe (2026-11-14, 1,500 updates a rate at 12,288 frames)
put both students' best validation loss near 1e-4, 3e-5 close, 3e-4 already worse and the
trainer's scaled default 3.7e-6 far too low; a run 127× longer wants less than the short best.

Profile a new student's frames/s at 4,608, 8,192 and 12,288 frames an update before its run (user,
2026-11-13): a smaller model may fit larger batches whole and run them faster.

## Distillation

Every student distils from the start (user, 2026-11-14: "why we not do distillation from the
start?"): plain SFT left the depformer student ~14 chrF short after 100,000 updates, and 300
distilled updates gained more than its last 32,000 ([Depformer student](#depformer-student)).

- `train.py --teacher-weight` ([sft-training](sft-training.md#objective)): each training token's
  loss is `losses.token_kl`, KL(teacher ‖ student) of its next-token distribution, in place of its
  CE, with the same weights (text PAD 0.5, codebook 0 `--first-codebook-weight`), where both models'
  masks hold. With GRPO update 1,400 as the teacher the student learns its timing too.
- The teacher (`--teacher-config`, default the 3B's) loads frozen in bf16 (`load_lm`, its own EOS
  row) and runs the compiled forward without a backward. It reads the whole stream; each batch is
  cut to the student's rows (`model_rows`) on the GPU. Both must be on the same tokenizer. A
  student whose delays differ (the heads') is scored only where both masks hold.
- On a 5090 the slices' distillation runs chunked (`distill.compute_distill_losses_chunked`, no
  full-vocab logits) with the teacher in FP8 (`--fp8-teacher all`) ([sft-speed-5090](sft-speed-5090.md#slices-distillation-kernels)).
- Validation is unchanged (CE against the targets, free-running chrF and voice); train losses are KL.
- The rate: a converged trunk drifts at the usual SFT peaks. The depformer student's KL stalled at
  3e-5 and fell at 1e-5; the slices' trunk lost text at 5e-5 and at 1e-5, so it stays frozen
  ([student-slices](student-slices.md#training)).
- `token_kl` (bf16 logits, masked positions NaN-filled as moshi fills them) equals
  `torch.nn.functional.kl_div` on the valid positions, is 0 elsewhere and gives them no gradient.

## On-policy stage

The method is [on-policy-distillation](on-policy-distillation.md), GRPO [grpo](grpo.md). The
recipe that won on the heads student, and that the slices student ran: both terms, z-scored, the
3B teacher, 1e-6 (quality first, user, 2026-11-22: "quality is what we after, latency can be bit
more relax"). Plain GRPO collapses a student (the heads in 200 updates, the depformer student by
2,400), so the teacher's term stays ([student-heads](student-heads.md#on-policy-runs)).

```bash
HF_HUB_DISABLE_XET=1 ./training/tranche/box/grpo_launch.sh RUN weights/START.safetensors \
  --config-path weights/STUDENT/config.json --save-every 100 --keep-checkpoints 1 \
  --teacher-weight weights/grpo_twoway_best1400.safetensors --lr 1e-6 \
  --gen-frames 384000 --micro-batch 2 --park-states
```

- Stop by TERM to `grpo.pid` alone (the launcher's header); `grpo_launch.sh RUN` resumes.
- **Stop rule** (user, 2026-11-15: "let's stop distil when 2 rounds of validation not improving"):
  two validations in a row with no new best on the selecting mean (FLEURS dev both ways) or the
  mean of all sets. A validation the latency gate blocked while either mean rose is not "not
  improving" (the agent's reading, put to the user 2026-11-24, not yet answered; gate 3 s, [grpo](grpo.md#design)).
- Compare probes by their change from their own update 0, and judge on several sets: a set's
  chrF moves more than its row-resampling interval says (`en-vi-val` cv27 −4.30 in a validation,
  −0.10 in a test call of the same model).
- **On a 32 GB RTX 5090**: `h100.sh` sizes a run's checks from the weights (the heads student's
  GRPO: 24.9 GiB of GPU states, 54 GiB of RAM, 42 GiB of disk, [sft-recovery](sft-recovery.md#launcher)). On a 58.0 GiB
  cgroup the host's MemAvailable fell to 3.79 GiB: run with `HF_HUB_DISABLE_XET=1` and watch it
  (pinned memory is charged as `shmem`; `memory.peak` counts the packs' page cache). Profile on the
  box first (`grpo_profile --teacher-weight`); it has no evaluation stage, so check
  `--eval-batch-size` (64) by a short run past an evaluation. Without `--park-states` the heads
  run ran out of memory at update 7; 448 rows ran out; `--micro-batch 4` gained nothing (9.6 s
  against 9.4). A 350 GB disk holds the packed caches (~172 GB), the run (42), weights (~25), env
  and evaluation sets (~15). The slices run passed `both_heads_z`'s caches instead of the
  launcher's ([slices-runs](slices-runs.md#on-policy-run)).

## Palettization

The Core ML export palettizes at 6 bits ([lm-npu](lm-npu.md#export)), which costs Neural Engine
agreement with bf16 ([lm-npu](lm-npu.md#precision)), so each student's last stage trains against
the export's own tables (`training/student/palettize.py`).

- **The export**: every weight over 2^16 elements gets one k-means table of 2^N entries per 16
  output channels (rows of the torch weight; `convert_mlx.py` keeps the rows in order). A weight
  whose every 16 rows hold at most 2^N values comes back exact. It also palettizes the slices' input
  tables in the depformer graph (`depformer_emb.K` as [dim, card], `palettize.exported`), which
  training left out until 2026-12-11: the slices releases met those 6-bit tables untrained.
- **`fit`**: entries spread as the density's cube root over 1,024 equal-count bins, then 10 Lloyd
  iterations on each group's sorted values (float64 prefix sums: deterministic on a device). Its
  error is 0.94–1.07 times the export's k-means at 6 bits and 0.93–0.97 at 4.
- **Training** (`--palettize-bits N`, `--palettize-refit` 100, which must divide `--save-every`):
  the forward and backward run on the weights snapped to their tables, the gradients update the
  full-precision weights (straight-through), restored before AdamW steps. Validation scores the
  palettized model; checkpoints hold the full-precision weights. Tables are refit at the start,
  every refit and after the last step, so a resume and the snap get the run's tables. ~6–9% of a
  step (estimated) and a 4.2 GB full-precision copy on the heads student. For 4-bit QAT
  (04_phone_student.md §4): `--palettize-audio-bits M` (the trunk, `palettize.TRUNK`, at N and the
  audio part at M, as `export_lm_coreml.py --bits N --audio-bits M` splits its models) and
  `--palettize-freeze-after S` (a multiple of the refit: no refit after S, so the weights settle on
  16 fixed entries before the snap; every pair from S on holds the tables, read on resume and by
  the snap's `--tables`, which refuses a checkpoint named before S). CPU-checked; a run's first resume past S is its first GPU check.
- **The finish's recipe** (both students; `restart.sh student-slices-pal6-5090` is the slices'):
  from the on-policy best, distilled from its own bf16 weights (`--teacher-weight` and
  `--teacher-config` the start's), `--palettize-bits 6 --palettize-refit 100 --park-states
  --batch-frames 3072 --lr 5e-7 --max-steps 4000` (cosine, 5% warmup), seed 50, validating every
  1,000. 4,096 frames ran out of memory on 32 GB. The rate is low on purpose: the KL from its own
  weights is ~0.003 and Adam's step does not shrink with the gradient, so at a 4e-6 peak the KL
  rose above the start's; constant-rate probes, mean KL over updates 1,001–1,200: 2e-6 0.00257
  (rising), 1e-6 0.00209 (flat), 5e-7 0.00193 (still falling).
- **Snap**: `python -m training.student.palettize --weight CKPT --bits 6 --out SNAPPED` (on CUDA, as
  training fits; `--audio-bits`, and `--tables runs/RUN/trainer_stepNNNNNN.pt` after a freeze), then
  [To the phone](#to-the-phone). A snapped student exports without loss: every
  palettized weight read back from the compiled models equals the snapped one bit for bit (72 of
  the heads finish's 73; one group stores −0.0 for +0.0).
- At 6 bits neither student's test chrF moved past noise, so the Neural Engine's agreement ranks the
  finish ([student-heads](student-heads.md#neural-engine-agreement)). 4 bits needs QAT ([Not yet](#not-yet)).

## Parking

`--park-states` (`train.py`, `grpo.py`, `grpo_profile`): AdamW's states and the teacher wait in
pinned host memory (`model.HostOffload`) while validation translates and, in GRPO, while π_old's
pass and the micro-batches run (`grpo.park_states`): 9.5 + 2.4 GiB on the heads student. Without it
validation on a 32 GB card ran out of memory at Mimi's encode. It changes no result (12 fused AdamW
steps bitwise equal) and costs ~0.8 s an update in GRPO (extrapolated). Off by default: it pins 23 GiB more of
host memory on the 3B, which `h100.sh sizes` adds to a run's RAM check.

## To the phone

On the Mac, `nice -n 19`, from the snap on the Hub's `phone/` (ssh from a box ran ~2 MB/s):

1. `inference/tools/convert_mlx.py` in bf16 (the worktree's `PYTHONPATH`, [mlx-inference](mlx-inference.md);
   the vi6k tokenizer passed), then `inference/tools/gate.py` on FLEURS dev, seed 42.
2. `python -m inference.tools.export_lm_coreml MODEL_DIR OUT_DIR --bits 6`, then
   `export_mimi_coreml.py --decoder-codebooks 16` (or 8, [slices-runs](slices-runs.md#voice)) into it.
3. The Swift CLI (`xcodebuild` Release in the worktree) on the Neural Engine: `swift_gate.py`
   (`hibiki translate` a row each, scored by training's `score_sets` and voice scores; in
   `/Volumes/data/hibiki-zero-evals/mac/slices-gate/`).
4. The Hub's `release/<name>/` with a card; on the phone HibikiBench (`--model NAME --clip
   clip-vi.wav --minutes 10`, wired, from cool), which the user runs, and Speech Live.

Five sampled rows check the path and the tables; the box's test call compares models:
`training/tranche/box/test_sets.sh CONFIG MODEL_WEIGHT OUT_DIR` (13 sets, seed 43, batch 64, LAAL, voice).

## Speech Live

The iPhone app that runs the students, its choices, voice gate and turn ending: [speech-live](speech-live.md).

## Checks

- The cut's mapping: an 8-codebook cut keeping all layers against the parent with codebooks 8–15's
  input embeddings zeroed gives equal text logits and the first 8 codebooks' within 2.4e-5.
  (Masking those codes to −1 is no test: moshi still embeds each codebook's initial token.)
- Tiny CPU models (dim 64, heads and depformer models): no target codebook ≤ j of a frame moves when
  codebook j of that frame is perturbed, and greedy `LMGen` equals the teacher-forced argmax at every
  valid position; under a depformer teacher the heads' KL is scored exactly where both masks hold.
- On the H100 both students saved, validated (`validate.py` equals the trainer's own to 1e-3),
  resumed exactly (losses equal to the 4th decimal) and were scored by `eval.py`; a recut reproduces
  every tensor. Two fresh heads runs drift apart from step 30, by up to 0.38 (likely GPU
  non-determinism amplified by the fresh heads' gradients); the trained depformer student by 8e-4.
- A CPU check runs the trainer eager (`TORCH_COMPILE_DISABLE=1`: compiled CPU kernels crash in
  OpenMP on the Mac) and needs Hibiki's (empty) condition tensors.

## Depformer student

`student_dep10`: 10 layers, a 3-layer depformer (8 slices of 1024 × 3), 8 codebooks, 1.393B
parameters (the parent's 3.13B); recut only from git at 491422c. Records: every validation and test
in `/Volumes/data/hibiki-zero-evals/box-60447659/` (`all_metrics.csv`, built by `all_metrics.py FOLDER`).

- **SFT** (12,288-frame batches, peak 5e-5, seed 47): FLEURS dev chrF VI→EN / EN→VI 20.7 / 15.0 at
  16,000, 28.7 / 24.5 at 96,000 (the teacher 42.7 / 38.8), end offset 4–8 s; stopped at ~100,150
  (user, 2026-11-14: "at this rate we never get 40+ chrf").
- **Distilled**: at 3e-5 the KL stalled (0.329 at 4,000 and 30,000) and VI→EN ran longer (length
  ratio 1.51 → 1.67); from that run's 32,000 at 1e-5 (`student_dep10_anneal`, seed 49) the best,
  64,000, scored 31.7 / 29.3 (seven-set mean 34.34; Hub `student_dep10_anneal/best/`,
  `weights/student_dep10_distilled.safetensors` on the box), stopped at 80,000 by the stop rule.
- **GRPO** (`grpo_student`, commit 01a0d13): `grpo_launch.sh grpo_student
  weights/student_dep10_distilled.safetensors --config-path weights/student_dep10/config.json
  --text-weight 50 --gen-frames 1228800 --micro-batch 4 --lr 1e-6 --updates 4000`, rooms on. 1e-6,
  5× the 3B's, clips 0.03–0.08% of tokens to update 2,200 (2e-7 clipped ~0.01%). Selecting 30.63 at
  0 → 35.50 at 2,000 (of 8 sets 34.69 → 38.12; FLEURS end offset 2.34 / 1.90 → 0.93 / 1.20 s, VI→EN
  length ratio 1.50 → 1.26), then 34.70 at 2,200 and 23.35 at 2,400 (length ratio 3.00 VI→EN: a
  collapse by over-generation, clip fraction 0.06% → 2.56%). The EOS rate fell 0.80 → 0.72: no reward
  pays for an EOS. Update 2,000 ships (user, 2026-11-15: "ok shall we stop now?").
- **Update 2,000** is `runs/grpo_student/best_step002000.safetensors` (`weights/student_grpo2000.safetensors`
  on the box); on the Mac `weights/student_dep10/g2000_bf16` and `g2000_q6` (6 bits, 1.24 GB, with an
  8-codebook `mimi-decoder.mlmodelc`); `g2000_q6` with a card is `release/student_grpo2000_mlx_q6/`
  (1.72 GB; user, 2026-11-15: "yep go ahead"). On the gate (every FLEURS dev row, seed 42) 6 bits
  lost nothing: minus bf16, chrF VI→EN +0.76 (+0.12 to +1.50, sampling), EN→VI +0.04 (−0.68 to +0.73).
- **Core ML** (`release/student_grpo2000_coreml6/`, 1.79 GB with a card, 2026-12-05; on the Mac
  `weights/student_dep10/g2000_coreml6`): `g2000_bf16` through `export_lm_coreml.py --bits 6`
  (post-training, ~13 min) and the 8-codebook Mimi decoder. The trunk 548 MB and the depformer as
  one model, 341 MB (8 sets × 3 layers, at `DEPFORMER_CHUNK_LAYERS`), every op on the Neural Engine,
  8.3 + 3.5 ms a call on the M4 Pro. Gate, the first 20 FLEURS dev rows each way (seed 42), Swift
  CLI against `gate.py` on `g2000_q6`, chrF / BLEU / EOS / speaker_sim / HNR: VI→EN 42.36 / 9.63 /
  11 / 0.33 / 5.8 dB against 44.04 / 11.72 / 11 / 0.31 / 5.3; EN→VI 34.04 / 13.61 / 4 / 0.19 / 7.6
  against 36.09 / 16.08 / 6 / 0.15 / 7.4; paired sentence chrF −1.46 (SE 1.38) and −2.00 (1.52).
  Not yet timed on the A15. Records: `/Volumes/data/hibiki-zero-evals/mac/coreml-student-grpo2000/`.
- **On the phone** (MLX, GPU): `vi2.wav` at 61 ms a frame (p90 63–64), 1.8 GB. In sustained use it
  overheats: 25 OneVoice clips a direction back to back, thermal serious at 60 s, the GPU's part of
  a frame 22 → 75–90 ms; VI→EN kept up (66 / 93 ms p50 / p90, chrF 40.6), EN→VI started hot
  (110 / 142 ms, up to 128 s behind, chrF 27.7).
- **Room noise**: 30 s of quiet in 5 forms, twice each way: update 2,000 wrote no words in 20 runs,
  the distilled start in 7 (the rooms in GRPO's streams taught it; `/Volumes/data/hibiki-zero-evals/mac/noise/`).
- **Tests** (seed 43, batch 64, text only; the teacher's from `test_twoway.sh`, LAAL from
  `laal_grpo1400`). Student chrF / BLEU / median End Offset (s) / mean LAAL (s) / length ratio /
  empty, and the teacher's chrF / BLEU / EO; every set healthy. The student is 3.7–9.4 chrF below
  its teacher with about the same lag.

  | Set | Update 2,000 | Teacher (GRPO 1,400) |
  |---|---|---|
  | fleurs-vi/test | 35.65 / 7.66 / 0.88 / 2.32 / 1.25 / 0 of 857 | 41.07 / 11.33 / 0.91 (LAAL 2.18) |
  | fleurs-en/test | 34.53 / 13.77 / 1.18 / 2.12 / 1.07 / 0 of 641 | 38.23 / 17.56 / 1.42 (LAAL 2.52) |
  | multimed-vi/select | 34.91 / 9.43 / 2.22 / 2.40 / 1.25 / 0 of 1718 | 40.23 / 12.90 / 2.38 |
  | multimed-vi/final | 35.18 / 9.79 / 2.24 / 2.43 / 1.25 / 1 of 1719 | 40.46 / 13.41 / 2.38 |
  | giga-heldout/test | 62.45 / 36.45 / 1.91 / 1.84 / 1.09 / 1 of 1000 | 68.49 / 43.62 / 2.19 |
  | en-vi-val/cv27 | 38.72 / 13.66 / 1.75 / 2.26 / 1.18 / 0 of 180 | 48.13 / 19.18 / 2.00 |
  | en-vi-val/libriheavy | 42.91 / 17.03 / 1.91 / 2.59 / 1.04 / 0 of 180 | 48.39 / 22.48 / 2.08 |
  | en-vi-val-noisy/cv27 | 36.21 / 10.72 / 1.98 / 2.42 / 1.20 / 0 of 180 | 45.64 / 16.70 / 2.16 |
  | en-vi-val-noisy/libriheavy | 39.92 / 14.51 / 1.83 / 2.56 / 1.06 / 0 of 180 | 44.87 / 18.10 / 2.11 |
  | en-vi-val-en/cv27 | 32.28 / 14.32 / 0.64 / 1.80 / 1.15 / 0 of 180 | 39.09 / 19.65 / 0.86 |
  | en-vi-val-en/libriheavy | 41.50 / 19.69 / 1.61 / 2.20 / 1.06 / 0 of 180 | 45.64 / 24.16 / 1.68 |
  | onevoice-vi/test | 33.99 / 11.76 / 2.16 / 2.58 / 1.28 / 0 of 100 | |
  | onevoice-en/test | 28.65 / 8.06 / 2.12 / 2.54 / 1.12 / 0 of 100 | |

## Not yet

- **Clean-start student & 4-bit QAT** (full recipe in [04_phone_student](../upstream_3b_plan/04_phone_student.md)):
  cut direct `14L + 9×1024×3` (16 cb, direction toggle inherited) from the new 40k 3B teacher (joint WSD distill →
  z-scored OPD+GRPO → frozen-trunk slice refit → 4-bit QAT). Core ML 4-bit k-means palettization (`--palettize-bits 4`;
  14L trunk 738 → 491 MB, ~−14 ms on A15, unlocking 16–18L trunks) needs small prep before launch: per-part
  `--trunk-bits`/`--depformer-bits` (test 4b trunk + 6b slices first), lifting `train.py:485`'s `audio_heads` guard
  (for depformer students & 3B), and late-stage table freeze (`--palettize-freeze-after`). Android QNN `w4a16` needs a
  separate uniform per-channel INT4 STE mode (k-means LUT does not match QNN INT4).
- **Trim the text vocabulary** to the pieces English and Vietnamese use: `text_linear` (48,000 ×
  2048, 98.3M parameters, 74 MB at 6 bits; ~4.3 ms a frame on the A15, estimated) is read every
  frame, and the three text tables are ~245M of the depformer student's 1.39B parameters. Needs an id map through training, evaluation and both runtimes; count
  the pieces the two languages use first.
- **Speech intelligibility**: no evaluation runs ASR on a student's output speech (planned: Qwen3-ASR
  WER of EN→VI output on a FLEURS-en slice); speaker similarity and HNR are what is scored.
- **A current phone** (A17 Pro / A18, 8 GB): every phone measurement is the A15's (6 GB); measure
  one before settling the target.
- Architecture alternatives to the slices: [student-slices](student-slices.md#not-yet).
