# Heads student

Read when touching `training/core/model/heads.py`, or running, scoring or judging the parallel-heads
phone student (`student_heads14_cb16`), its on-policy runs (`both_heads_z*`), its 6-bit finish or
`archive/student_heads_coreml6`. Back to [CONTEXT.md](../../CONTEXT.md) · [Design](#design) ·
[Codebooks](#codebooks) · [Voice](#voice) · [Speed](#speed) · [SFT run](#sft-run) ·
[On-policy runs](#on-policy-runs) · [Tests](#tests) · [6-bit finish](#6-bit-finish) ·
[Neural Engine agreement](#neural-engine-agreement) · [Release](#release). The cut, distillation,
palettization and export it shares with the other students are in [phone-student](phone-student.md);
the slices student, which keeps its trunk and replaces its heads, in [student-slices](student-slices.md).

## Design

`cut.py --num-layers 14 --codebooks 16`: the kept main layers ([0, 2, …, 27]) and
codebooks, no depformer, and `heads.py`'s `ParallelHeads` (one linear head a codebook, fresh with
`--seed`) in the model's `depformer` slot. The heads read the main transformer's normed output plus
the model's own text embedding of the step's text token (teacher-forced in training, the
just-sampled token in generation), as the depformer's first step reads it. Text is sampled before
audio at each step, so this adds no latency and no parameters.

- Codebook j is delayed min(j, 8) frames (`heads.delays`, `DELAY_CAP`, written into the config's
  target delays; the source's keep the parent's): a head predicting codebook j ≤ 8 has read
  codebook j−1 of the same frame, as in MusicGen; codebooks 8–15 share delay 8 and each has read
  0–7 of its frame, not each other. moshi's delay handling carries it through training and
  generation (`LMGen` withholds the first max-delay steps: 8 at 16 codebooks). Its larger
  `max_delay` delays its speech, not its text, so `end_offset_s` takes `max_delay` − 2 = 6 frames
  off and the students' text latency compares directly.
- In the `depformer` slot because generation samples audio only when a depformer exists:
  `heads.py` replaces `LMGen.depformer_step` (all codebooks at once; any other model runs moshi's
  steps) and, per model, `forward_depformer_training`. The config's `depformer_num_layers` is 1,
  the throwaway moshi builds first.
- `"audio_heads": "parallel"` marks it; `model.load_checkpoint_info` takes the key out before moshi
  reads the config, and `model.build_lm` builds it without weights, installs the heads, then loads
  (the EOS row copied from PAD's as moshi's own load does).

## Codebooks

16 a stream, 8–15 at one delay (user, 2026-11-15: "should we keep 16 codebook, since it's
parallel?"; 2026-11-20: "i remember we planned 16 codebook, with the later 8 sent as once or so to
not increase latency so much").

- A frame's speech completes 8 frames (640 ms) after its first codebook: 6 frames over the
  depformer student's 2. Fully delayed, 16 codebooks take 15 frames (1.2 s; rejected).
- For: 16-codebook speech (Qwen3-ASR's Vietnamese WER through Mimi 8.9% against 15.7% at 8,
  English 4.9% against 6.1%; [teacher-next](teacher-next.md#mimi)).
- Cost: 8 more heads (~34M parameters, under one main layer's ~63M) and 16 more embedding tables
  (~67M): 1.279B parameters against 1.178B at 8 codebooks. The heads still sample in one pass.
- Codebooks 9–15 are sampled without 8..j−1 of their frame, which the teacher's depformer has read,
  so on them the KL has a floor: the student learns the teacher's distribution averaged over them.
- Losses don't compare with an 8-codebook student's (`audio` averages 15 acoustic codebooks, not 7):
  compare students by chrF, end offset and voice.

## Voice

The heads lose the speaker's voice (2026-11-26, user on the phone: "really weird, like a very old
man. nothing like the input voice"). On 5 of the user's Vietnamese mic clips, WeSpeaker ResNet34
similarity to the input and HNR over voiced frames only (`hnr.py`; evaluation's `hnr_db` counts
every loud frame and reads lower, [voice-scores](voice-scores.md)) (input 11.0 dB): teacher 0.36 /
14.4 dB, depformer student `g2000_q6` 0.32 / 12.2, heads 0.00–0.15 / 4.2–6.6 (the release
`pal6c4000_bf16`, plain `s16k_q6` and `s112k_pal6_bf16` alike).

- Not the quantization, the training length or the phone; not the sampling (argmax on 8–15 or
  1–15, or 0.5 / top 25 on 1–15).
- Already in codebooks 1–7: decoding 0–7 only (`drive8.py`), the teacher keeps 0.30 / 14.5 dB, the
  heads reach 0.10–0.11 / 6.7–8.1. Every gate then scored text only, so none caught it.
- Likely causes, not isolated: one trunk vector must carry 9 frames and decode each residual
  codebook through one linear map; `_forward_training` adds frame t's text embedding to codebooks
  of frames t−1..t−8; 8–15 learn a marginal over their unseen residuals; codebook 0's weight 100
  leaves each acoustic codebook 0.87% of the audio loss. The slices student answers each
  ([student-slices](student-slices.md#design)).
- Files: `/Volumes/data/hibiki-zero-evals/mac/heads-voice/`.

## Speed

**Inference.** The MLX runtime runs the heads ([mlx-inference](mlx-inference.md#vendored-moshi-mlx));
the Swift runtime runs them as Core ML on the Neural Engine, 52–54 ms a frame for 10 minutes on the
A15 from cool ([lm-npu](lm-npu.md#speed)). The LM step alone on the M4 Pro (update 16,000 against the
depformer student's GRPO 2,000, both by `convert_mlx.py`, medians of 300 steps):

| Model | Size at 6 bits | 6 bits, back to back | 6 bits, every 80 ms | bf16, back to back |
|---|---|---|---|---|
| Depformer student | 1.24 GB | 6.54 ms (main 3.56 + depformer 3.17) | 15.83 ms | 12.12 ms |
| Heads student, 16 codebooks | 1.16 GB | 5.20 ms (main 4.89 + heads 0.56) | 12.88 ms | 10.30 ms |

16 heads in one pass cost a sixth of the depformer's 8 sequential steps, which pays for 4 more main
layers and 16 more codebooks (the two-way 3B: 19.56 ms). On the gate (6 bits, 20 FLEURS dev rows a
way, seed 42) update 16,000 scored 30.40 / 25.79 chrF, near the box's validation at that update on
the whole sets (28.40 / 22.15): MLX reads the heads as training does
(`/Volumes/data/hibiki-zero-evals/mac/gate/heads_cb16_s16k_vs_dep10_g2000_q6_20rows/`).

**Training** on the RTX PRO 6000 (the run's arguments, steps 151–300, [sft-speed](sft-speed.md#by-gpu)):
8 codebooks 0.564 s an update (20,700 frames/s, 44 GiB), 16 codebooks 0.694 s (+23%; 16,900, 50.9
GiB). Profiled, 705 ms against 570: matmuls +71 (mostly the teacher's depformer, now all 16 steps),
elementwise and copies +33. The card stays 99% busy at its 600 W cap; the FP8 teacher was declined for it
(user, 2026-11-19, [sft-speed](sft-speed.md#by-gpu)). On the H100 (8 codebooks) a step took 0.336 s, 47.2 GB.

## SFT run

`student_heads14_cb16` (commit `ce80c0b`, the RTX PRO 6000 box, Hub `student_heads14_cb16/`), cut
from GRPO update 1,400 and distilled from it, by `restart.sh student-heads` (removed; in git at
491422c): the two-way run's rows both ways, `--batch-frames 12288 --lr 5e-5 --epochs 2` (190,126
updates), seed 47, validation every 16,000 on the seven sets (FLEURS dev both ways selects), batch
64. 37.4 h. Validations (teacher-forced loss on the VI→EN / EN→VI caches; chrF / BLEU / length
ratio / end offset in s; every set healthy):

| Update | TF loss | Selecting | fleurs-vi/dev | fleurs-en/dev | multimed-vi/select | en-vi-val cv27 | en-vi-val libriheavy | en-vi-val-en cv27 | en-vi-val-en libriheavy |
|---|---|---|---|---|---|---|---|---|---|
| 16,000 | 3.701 / 3.494 | 25.28 | 28.40 / 2.77 / 1.59 / 3.0 | 22.15 / 5.08 / 1.05 / 3.1 | 28.49 / 4.31 / 1.50 / 3.8 | 28.49 / 5.64 / 1.43 / 3.1 | 33.17 / 6.96 / 1.19 / 3.5 | 23.29 / 6.91 / 1.20 / 1.4 | 31.29 / 10.20 / 1.06 / 2.4 |
| 96,000 | 3.223 / 2.988 | 31.43 | 30.32 / 5.56 / 1.42 / 2.3 | 32.53 / 12.45 / 1.10 / 1.5 | 29.17 / 5.50 / 1.62 / 5.0 | 31.47 / 8.04 / 1.50 / 2.9 | 35.73 / 11.07 / 1.16 / 3.4 | 28.94 / 10.19 / 1.27 / 0.9 | 38.60 / 16.40 / 1.08 / 2.1 |
| 176,000 (best) | 3.087 / 2.881 | 36.99 | 38.34 / 8.64 / 1.33 / 1.7 | 35.64 / 15.57 / 1.05 / 1.6 | 35.10 / 8.16 / 1.58 / 4.6 | 39.60 / 12.99 / 1.31 / 2.6 | 41.23 / 16.20 / 1.10 / 2.8 | 31.01 / 12.62 / 1.15 / 0.8 | 40.94 / 20.01 / 1.06 / 2.1 |
| 190,126 (final) | 3.086 / 2.880 | 36.92 | 38.78 / 8.96 / 1.30 / 1.7 | 35.06 / 15.08 / 1.05 / 1.6 | 35.41 / 8.27 / 1.56 / 4.6 | 39.17 / 13.04 / 1.24 / 2.6 | 41.78 / 16.02 / 1.13 / 3.0 | 33.02 / 14.42 / 1.17 / 0.9 | 40.85 / 19.59 / 1.06 / 2.1 |

- At 16,000 against 8 codebooks (`student_heads14`, `d37109e`, stopped at ~22,600; FLEURS 26.75 /
  23.18): VI→EN +1.2 to +2.4 chrF on every set, EN→VI −1.0 to +1.3, end offsets 0.1–0.7 s later.
- Its selecting mean passed the depformer student's after GRPO (35.50) at 144,000 (36.00). The
  seven-set mean was 37.41 at 176,000 and 37.72 at the final, which starts the on-policy stage (user,
  2026-11-22: "we can use checkpoint 190,126 as the mean increased").
- On the box: `weights/student_heads14_cb16_best.safetensors` (176,000) and `_final.safetensors`.
- Test sets of 176,000 (`/workspace/test_heads.sh`, 11 sets, text only, LAAL;
  `runs/student_heads14_cb16/test_best176000/`): mean chrF 39.87 against the depformer student's
  update 2,000's 39.48 (the final 39.81, a tie), but later on every VI→EN set (End Offset +0.8 to
  +2.4 s, LAAL +0.3 to +0.8 s) and longer (`giga-heldout` length 1.84 against 1.09): GRPO had taught
  the depformer student to stop; the on-policy stage does it here.

## On-policy runs

**Probes** (RTX PRO 6000, `/workspace/probes.sh` through `grpo_launch.sh`, 200 updates each,
`--gen-frames 614400 --micro-batch 4`, seed 44, 1e-6 unless named, the teacher GRPO 1,400;
validation at 0 and 200 on eight sets). Selecting is FLEURS dev's mean chrF, "of 8" all eight;
end offsets FLEURS dev VI→EN / EN→VI; KL `kl_text` / `kl_audio` at update 1 → 200; the gate column
is the old start + 0.5 s rule's. Raw outputs: `/Volumes/data/hibiki-zero-evals/box-61345966/runs/<run>/`.

| Run | Start | Terms | Selecting 0 → 200 | Of 8 0 → 200 | End offset at 200 (start) | Health | Gate | KL |
|---|---|---|---|---|---|---|---|---|
| `opd_heads_lr1e6` | 176,000 | distillation | 36.78 → 38.61 | 37.24 → 38.82 | 2.21 / 2.25 s (1.95 / 1.45) | pass | blocked: EN→VI +0.80 s | 0.100 / 2.12 → 0.091 / 1.28 |
| `opd_heads_lr3e6` | 176,000 | distillation, 3e-6 | 36.78 → 38.52 | 37.24 → 39.01 | 2.29 / 2.46 s (1.95 / 1.45) | pass | blocked: EN→VI +1.01 s | → 0.093 / 1.29 |
| `grpo_heads_lr1e6` | 176,000 | GRPO (the control) | 36.78 → 29.82 | 37.24 → 27.92 | 2.02 / 1.07 s (1.95 / 1.45) | 4 sets fail | on time | — |
| **`both_heads_z`** | 190,126 | both, z-scored | 37.33 → **38.92** | 37.88 → **39.44** | 1.71 / 1.63 s (2.00 / 1.42) | pass | on time, promoted | 0.102 / 2.18 → 0.087 / 1.34 |
| `both_heads_centered` | 190,126 | both, centered | 37.33 → 38.34 | 37.88 → 38.63 | 1.47 / 1.39 s (2.00 / 1.42) | pass | on time, promoted | → 0.103 / 1.42 |

- **Plain GRPO collapses the student**: outputs ran long (length ratio 1.39–3.09) and every set lost
  3.6–13.5 chrF in 200 updates. The teacher's term is what holds it.
- **Distillation alone gains but ends later**: EN→VI 0.8 s later at 1e-6, 1.0 s at 3e-6, text EOS
  falling (FLEURS EN→VI 191 → 89 of 392). Why is unmeasured: its KL prices no time, and reverse KL is
  mode-seeking where the next word is uncertain. 3e-6 bought nothing over 1e-6.
- **Both terms keep the timing**: `both_heads_z` gained as much, every set up. Centered ends sooner
  but gains less (its BLEU-point GRPO term outweighs the KL: grad norm ~6e5 against ~1.5e5). z won on
  quality ([phone-student](phone-student.md#on-policy-stage)); `grpo.py` z-scores only.

**`both_heads_z`, the run** (RTX 5090 box 62366622): the probe continued from its pair at 200 to
1,800 on its own data (user, 2026-11-24), with main's `grpo.py` less the two noisy English
evaluation sets (`en-vi-val-en-noisy`) and with the fixed 3 s gate from update 500;
`--gen-frames 384000 --micro-batch 2 --park-states` (neither size a resume key).
Selecting / of 8: 200 38.92 / 39.44, **1,200 40.17 / 40.03** (best; end offsets 1.79 / 1.97 s),
1,800 39.68 / 39.80; stopped there by the rule. ~25 s an update wall (9.8 of it the update);
200 → 1,800 took 11.3 h at $0.671/h. The best is the Hub's `both_heads_z/best/best_step001200.safetensors`
(sha256 `0b94ea3e43b7a3f3835ac5c5755e64b912fe6510cda5e1b00696ab65ac68396c`;
`weights/both_heads_z_best1200.safetensors` on a box; its 200 in `both_heads_z_at200/`). Records: `box-62366622/` under
`/Volumes/data/hibiki-zero-evals/`. No wrong-language drift: EN→VI rows left in English on FLEURS-en
15 / 7 / 0 of 641 (start / 200 / 1,200).

**`both_heads_z2`** (`f0b3b8d`, RTX 5090 box 62188551, then 62366622 from its 400 on main):
`both_heads_z`'s recipe from 190,126 on the launcher's new data (EN→VI from the tranche's noisy
copies and round 4e's 500 `en_speech` shards clean and noisy). Best 800 (selecting 38.91), stopped
at 1,200; below `both_heads_z` on the tests ([Tests](#tests)), and its VI→EN drifts into Vietnamese:
wrong-language rows on `multimed-vi/select` 96 (start) → 305 of 1,718 at 400, validation's
`en-vi-val` cv27 36 → 74 of 180 at 1,000. Its cause is not isolated: the data, main's streams since
`9d9573e` ([sft-training](sft-training.md#target-timing)), the sizes and ten evaluation sets all
changed. It could not resume `both_heads_z` (`pair_cache_dir` is a resume key). Records:
`box-62188551/`, `box-62366622/run_both_heads_z2.tgz`; Hub `both_heads_z2/`, `both_heads_z2_at400/`.
Before it the teacher was scored on noisy English (user, 2026-11-23: "should we train the teacher a
bit on noisy data?"): it stays ahead of the student there (+3.0 and +5.3 chrF, +6.1 and +5.0 clean),
so its KL on noisy rows still points to a better model (`box-62170174/runs/prerun_z2/`; training the
3B on it: [envi-data](envi-data.md#decision)).

## Tests

13 sets in one call (`eval.py` seed 43, batch 64, text only, LAAL; now `test_sets.sh`), chrF; the
shipped 6-bit finish's cells chrF / BLEU / median End Offset (s) / mean LAAL (s) / length ratio /
empty rows. Every set healthy for every model.

| Set | 190,126 (start) | `both_heads_z` 200 | 1,200 (best) | `z2` 800 | Update 4,000 snapped (shipped) |
|---|---|---|---|---|---|
| fleurs-vi/test | 36.70 | 39.51 | 40.21 | 38.79 | 39.80 / 10.82 / 1.7 / 2.99 / 1.23 / 1 |
| fleurs-en/test | 34.63 | 36.78 | 37.71 | 37.34 | 38.04 / 17.51 / 2.1 / 2.79 / 1.03 / 0 |
| multimed-vi/select | 35.64 | 36.64 | 37.54 | 35.19 | 37.39 / 11.29 / 4.0 / 3.28 / 1.31 / 4 |
| multimed-vi/final | 35.74 | 36.72 | 37.42 | 35.56 | 37.40 / 11.50 / 4.1 / 3.31 / 1.30 / 7 |
| giga-heldout/test | 61.64 | 64.49 | 65.86 | 64.15 | 65.88 / 39.30 / 2.8 / 2.45 / 1.29 / 2 |
| en-vi-val/cv27 | 37.80 | 39.23 | 39.60 | 37.51 | 41.15 / 14.54 / 2.7 / 2.88 / 1.15 / 1 |
| en-vi-val/libriheavy | 41.45 | 43.74 | 43.94 | 42.66 | 44.30 / 19.25 / 2.7 / 3.17 / 1.06 / 0 |
| en-vi-val-noisy/cv27 | 38.08 | 40.66 | 41.94 | 40.41 | 42.16 / 15.41 / 2.9 / 2.91 / 1.17 / 3 |
| en-vi-val-noisy/libriheavy | 41.28 | 42.68 | 43.90 | 42.98 | 43.21 / 17.54 / 2.7 / 3.13 / 1.05 / 0 |
| en-vi-val-en/cv27 | 31.72 | 32.83 | 35.09 | 34.67 | 34.03 / 16.06 / 1.1 / 2.00 / 1.12 / 0 |
| en-vi-val-en/libriheavy | 40.59 | 43.89 | 44.68 | 43.72 | 43.97 / 22.71 / 2.2 / 2.67 / 1.05 / 0 |
| en-vi-val-en-noisy/cv27 | 22.76 | 24.93 | 26.01 | 26.69 | 26.25 / 11.83 / 2.1 / 2.93 / 1.02 / 5 |
| en-vi-val-en-noisy/libriheavy | 33.22 | 37.14 | 37.98 | 38.60 | 38.10 / 18.93 / 3.1 / 3.29 / 1.02 / 0 |
| Mean of 11 (no `-en-noisy`) | 39.57 | 41.56 | **42.53** | 41.18 | 42.48 (BLEU 17.81, LAAL 2.87) |
| Mean of 13 | 37.79 | 39.94 | **40.91** | 39.87 | 40.90 |
| Mean BLEU / LAAL of 11 | 14.20 / 2.66 | 16.72 / 2.78 | 17.85 / 2.86 | — / 3.04 | 17.81 / 2.87 |

Paired bootstrap over rows (500 draws, 11 sets): 1,200 − start +2.96 [+2.57, +3.32], − 200 +0.97
[+0.62, +1.32]; 1,800 − 1,200 −0.09 [−0.43, +0.22]; `z2` 800 − `both_heads_z` 1,200 −1.35 [−1.76, −1.00].

## 6-bit finish

`pal6_heads_z1200c` (box 62513802's RTX 5090, commit aef7f68 of PR #188): the finish's recipe
([phone-student](phone-student.md#palettization)) from `both_heads_z`'s 1,200, on the tranche's
`pho`, `vivoice` and `giga` both ways, `en_speech_sub`'s noisy train and `en-vi-grounded-v2/train`.
0.20–0.21 s an update, 26 min in all. Training KL 0.00304 at 200 → 0.00168 at 4,000, still falling;
selecting 39.87 at 1,000, 39.65 at 4,000 (inside noise). Records (no weights):
`/Volumes/data/hibiki-zero-evals/box-62513802/pal6/` (`records.tgz`, `table.txt`, `paired.txt`).

- Tests (means of 11, chrF / BLEU / LAAL): the start 42.53 / 17.85 / 2.86, the start snapped without
  training 42.40 / 17.76 / 2.83, update 4,000 snapped 42.48 / 17.81 / 2.87. Bootstrap: start snapped −
  start −0.13 [−0.48, +0.19], 4,000 snapped − start −0.05 [−0.36, +0.25], − start snapped +0.08
  [−0.24, +0.41]: 6 bits costs no measurable translation on the GPU, so the Neural Engine ranks them.
- The method's checks on the box (from 176,000): 73 weights palettized, the export's count; 0.70 s
  a step against 0.69 unpalettized; SIGKILLed after its update-100 pair, the resume's step 130
  logged the same loss to four decimals (0.4054). On the Mac (112,000) the snap, `convert_mlx.py`
  and `export_lm_coreml.py --bits 6` returned every palettized weight bit for bit (the trunk's 57,
  the 16 heads).

## Neural Engine agreement

The start in MLX bf16 (`z1200_bf16`) translated the first 8 FLEURS dev rows each way (the gate's
seeds), recording every frame; each Core ML model replayed those 4,533 frames on the M4 Pro's Neural
Engine ([lm-npu](lm-npu.md#precision)). Share of argmaxes equal to the reference's:

| Model | Text | Codebook 0 | 1–7 | 8–15 | All 16 |
|---|---|---|---|---|---|
| Start, Core ML fp16 (`z1200_ane16`) | 99.6% | 98.9% | 97.0% | 96.9% | 97.1% |
| Start, 6 bits, the export's own k-means (`z1200_ane6`) | 99.3% | 97.8% | 93.9% | 93.3% | 93.8% |
| Start snapped, 6 bits (`z1200snap_ane6`) | 99.4% | 97.7% | 93.6% | 92.9% | 93.5% |
| Update 4,000 snapped, 6 bits (`pal6c4000_ane6`) | 99.5% | 98.2% | 94.8% | 94.3% | 94.7% |
| Start, 4-bit trunk + 6-bit heads PTQ (`z1200_ane4_6`) | 97.2% | 94.1% | 84.4% | 82.8% | 84.2% |
| Start, all 4-bit PTQ (`z1200_ane4`) | 97.2% | 91.4% | 78.5% | 75.6% | 77.9% |

- **Training wins on the phone's arithmetic**: All 16, paired over the 16 clips, update 4,000 − the
  plain 6-bit export +0.89 [+0.71, +1.07]; snapping alone −0.34 [−0.57, −0.16]. It closes about a
  quarter of the 6-bit export's gap to fp16. While the source plays (1,990 frames): fp16 95.9, plain
  6 bits 91.3, update 4,000 92.4.
- Tools: `/Volumes/data/hibiki-zero-evals/mac/npu-agree/` (`npu_agree.py record` and `replay`;
  `phase2.sh TAG CHECKPOINT` stages, exports at 6 bits and replays in ~12 min; run through `py.sh`).
  Models under `/Volumes/data/models/hibiki/weights/student_heads14_cb16/`.

## Release

- `release/student_heads_coreml6/` (2026-11-25; moved to the Hub's `archive/` 2026-12-05): update 4,000 snapped, exported at 6 bits, with a
  16-codebook Mimi decoder; 1.74 GB, 16 files and a card. On the Mac
  `/Volumes/data/models/hibiki/weights/student_heads14_cb16/pal6c4000_ane6/`.
- **HibikiBench** (`--model pal6c4000 --clip clip-vi.wav --minutes 10`, the iPhone 13 Pro Max wired
  from cool, Mimi on the GPU): 53.0–53.5 ms a frame (p50) every minute, p90 ≤ 54.3 after minute 1,
  the LM 51.1–51.8, lag ≤ 0.12 s, thermal "serious" from minute 7 without slowing, 541–542 MB. A loop
  past the 3,000-frame context tests no quality. Files: `/Volumes/data/hibiki-zero-evals/mac/npu-agree/phone/`.
- **Speech Live** (`--file`, two FLEURS Vietnamese sentences, the phone hot): both turns at 53 ms a
  frame (p90 65), ≤ 0.2 s behind, 752 MB peak; the MLX depformer student on the clip 75 ms, 1.7 GB.
- **4-bit PTQ fails** (M4 Pro, a 4-bit trunk export, 490.6 MB, all ops on the Neural Engine): on 10×2
  FLEURS dev through the Swift CLI `z1200_ane4_6` lost 4.12 chrF (44.69 → 40.57), at the same trunk
  speed (11.1 against 11.2 ms). Raw: `/Volumes/data/hibiki-zero-evals/mac/npu-agree/models/z1200_ane4*`,
  `gate_z1200_ane4_6_10x2/`. 4-bit QAT is not run ([phone-student](phone-student.md#not-yet)).
