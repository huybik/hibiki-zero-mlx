# GRPO speed

Read when touching GRPO's sizes (`--gen-frames`, `--micro-batch`, `box.py GRPO_SIZES`), `grpo_profile.py`,
`box.py grpo-profile` or `grpo-bench`, `modal_app.py::grpo_bench`, or optimizing GRPO before a run.
Back to [CONTEXT.md](../../CONTEXT.md) · [How](#how) · [The H100](#the-h100) · [The H200](#the-h200) ·
[The bench](#the-bench)

What a GRPO update costs and how it was made cheaper; the run itself is [grpo](grpo.md).

## How

- **Optimize it heavily before its full run, on the box it runs on** (user, 2026-11-10: "remember
  to heavy optimize grpo when it phase start after sft"). On the 80 GB H100 two levers nearly
  halve an update ([The H100](#the-h100)):
  - the fp32 policy and AdamW's states wait in pinned host memory while a window generates
    (`HostOffload`: 35 → 5.8 GiB resident, so generation batches of 512 rows fit, not 256; a 32 GB
    card needs [`--park-states`](phone-student.md#parking) too);
  - rollouts are as long as their stream plus evaluation's tail, and forwards are cut to their
    last kept token ([A rollout's length](grpo.md#design)). The user approved moving the last reward
    there (2026-11-10, again 2026-11-13).

  Packed micro-batches came next ([the bench](#the-bench)). Compare on the same streams by updates per GPU-hour.
  8-bit AdamW states were measured and rejected ([sft-speed](sft-speed.md#measurements)).
- **Profile first, on the pod**, with `nvidia-smi` sampled beside it: `python -m
  training.grpo.grpo_profile --cache-dir … --pair-cache-dir … --model-weight START --out-dir …`
  times generation at each `--gen-batch` (after compilation, graph captures in), the rewards
  serially and in workers, and the old-logprob pass and update at each `--micro-batch`, holding the
  states as a run does; an out-of-memory size is recorded and skipped, `profile.json` rewritten
  after each stage. Those times only choose sizes: before a long run, also profile the GPU kernels
  of a few generation steps and micro-batches (`torch.profiler`; user, 2026-11-25): attention over
  the whole KV cache, 37.7 of a step's 46 ms, hid that way for 1,600 updates ([sft-speed](sft-speed.md)).

## The H100

- **Profiled on the box** (2026-11-13, the 700 W H100 SXM, the two-way run's final model, the
  caches `grpo_launch.sh` passes, T 1,200; Python 3.14t 29.0 against 3.12's 30.9 ms at 192 rows).

  | Stage | Measured |
  |---|---|
  | Generation with the states on the GPU, 192 / 256 rows | 29.0 / 32.9 ms a step; 5.52 / 6.47 rollouts/s; peak 66 / 74 GiB; 320 runs out of memory |
  | Generation with them on the host, 256 / 384 / 512 rows | 35.6 / 44.0 / 53.6 ms a step; 5.98 / 7.26 / 7.95 rollouts/s; peak 39 / 56 / 72 GiB |
  | Rewards, 128 groups | 2.3 s serial, 0.47 s in 8 workers |
  | π_old's logprobs, micro-batch 2 | 49,300 frames/s |
  | Update, micro-batch 2 | 15,400 frames/s, peak 68 GiB |

  The profiler's estimate for the first window at its own lengths (640 streams; rollouts average
  819 frames and forwards 635 after the EOS cut; 90% end) at `--gen-frames 614400` (512 rows of
  1,200): ~11.7 s of generation, ~1.6 s of old logprobs, ~5.3 s of update, ~18.6 s an update. It
  overstates the short forwards' speed: in [the end-to-end check](grpo.md#running) an update took ~20.5 s
  (~11.0 / 2.4 / 7.0 s), against 34.4 s with full-length rollouts on the same streams. So 800
  updates take ~4.9 h and 2,000 ~12 h with the evaluations (~3.7 min each); final BLEU 33.5.
- **The GPU's idle between stages** (2026-11-14, 40 updates from the two-way model, each host step
  timed; `/Volumes/data/hibiki-zero-evals/box-60447659/idle_prof/`): a steady window (20 updates,
  406 s) idles ~14 s: ~8 s of `gc.collect()` after each generation batch (1.9 s each), ~1 s the one
  after the window's generator is dropped, 1.9 s moving the states, ~2 s each batch's warm-up and
  graph capture, 0.4 s `empty_cache`. Without the per-batch collection generation's gaps fell 8.4 →
  0.7 s a window, but the window's end collection rose 1.1 → 5.2 s (~2.6M objects) and updates
  spiked to 8–12 s from 6.5–7.1: at best ~1%, inside one run's noise, so it stays.

## The H200

- **`grpo-profile` on HF Jobs' H200** (2026-12-11, job `6b1c0c7883f78225c49c6042`, `upstream_40k_decay`'s final
  anchored to itself, `GRPO_DATA`'s caches):

  | Stage | Measured |
  |---|---|
  | Generation, 512 / 640 / 768 rows | 37.0 / 42.9 / 49.3 ms a step (12.37 + 0.048 ms a row); peak 72.2 / 88.8 / 105.3 GiB; 7.17 / 7.15 / 6.90 s an update |
  | π_old's pass + update, micro-batch 2 / 4 / 6 | 1.23 + 5.41, 1.13 + 4.57, 1.30 + 5.20 s (6 pads more); peak 75 / 90 / 106.5 GiB |
  | Rewards, 128 groups | 2.62 s serial, 0.35 s in workers |
  | The start | KL 0.00012 text / 0.00043 audio, the first ratio exact, final BLEU 35.0 |

  So `box.py GRPO_SIZES`: 768 rows (921,600 frames) a generation batch, micro-batch 4. Its ~12.6 s an update misses
  the window's stalls, which [the bench](#the-bench) measures: size by the profile, judge by the bench. Raw:
  `/Volumes/data/hibiki-zero-evals/hf-grpo-profile-decay-2026-12-11/` (its `PROFILE` line split at 16,384
  characters by HF's log: join the first two lines).
- **Two generation batches a window** would need ~1.3M frames, ~145 GiB by the peak's fit (6.3 + 1.07e-4 × rows × frames GiB,
  [the end-to-end check](grpo.md#running)): more than the H200's 141. A window's 2,560 rollouts (~726 frames) take three at any size that fits.

## The bench

`modal run training/launch/cloud/modal_app.py::grpo_bench [--profile] [--extra "ARGS"] [--out FILE]` runs `box.py grpo-bench
grpo_40k` on a Modal H200 (`grpo_bench_run`, the mounted checkout's code, the start model from the volume): the run's
own command (`GRPO_RUNS`) for 40 updates, two windows of τ 20, with no Hub sync; ~23 min and ~$2.2 a run. Its metric
is window 2's seconds an update plus an evaluation's share (its seconds over `--eval-every`, 200): window 1 pays the
compilation. Two windows because main's (#294) crashed every run at window 2 (each window's rollouts replaced the row
reader), which the bench's first run found. `--profile` adds the kernels of window 1's generation steps 600–649 and
of update 10; `TORCH_LOGS=recompiles` lists every recompile.

A variant counts only if it passes the loop's checks (`checks.py`, beside the runs' JSON in
`/Volumes/data/hibiki-zero-evals/modal-grpo-bench-2026-12-11/`): every update logged and finite, the ratio's largest
deviation ≤ 1e-3 at updates 1 and 21, update 1's KL ≤ 2e-3 text and 5e-3 audio, the peak ≤ 134 GiB, the start's
evaluation healthy, and against the baseline the same rollout lengths at every update, window 2's final BLEU within
1.5, `eos_rate` within 0.03 and forward frames within 5%, FLEURS dev chrF within 1.0.

- **Runs** (2026-12-11/12, `upstream_40k_decay`'s final, `GRPO_DATA`, 768 rows, micro-batch 4; window 2, seconds):

  | Code | s an update | Window | Generation | π_old's pass | Update | Peak GiB | GPU busy |
  |---|---|---|---|---|---|---|---|
  | Baseline | 17.29 | 336 | 158.8 | 57.1 | 5.63 | 108.6 | 75.5% |
  | Packed micro-batches (kept) | 16.17 | 314 | 155.0 | 52.2 | 4.97 | 109.1 | 77.6% |
  | Packed + the depformer's decode attention compiled | 15.41 | 298 | 163.3 | 26.9 | 5.00 | 108.1 | 84.7% |
  | Packed + the window's tensors on the GPU | 17.55 | 341 | 168.3 | 61.2 | 5.19 | 109.2 | 71.8% |

  An evaluation takes 97–101 s, the container's start to the first update 218–235 s, window 1 519–624 s. The start's
  evaluation (chrF / end offset): `fleurs-vi/dev` 44.21 / 3.8 s, `fleurs-en/dev` 45.42 / 1.8 s,
  `giga-heldout/short` 68.02, `yodas-en/short` 42.47, repeat VI / EN 60.61 / 68.37.
- **The baseline's kernels**: a generation step at 768 rows 49.5 ms, 47.2 of them kernels: `_attend` (the trunk's
  KV decode, `decode_attention.py`) 13.0, near HBM speed; cuDNN's flash attention over the depformer's ≤16 cached
  keys 11.6 in 96 calls; matmuls 9.3; `gatherTopK` 2.0; the rest small elementwise kernels. Update 10: 6.73 s, 5.37
  of kernels: matmuls 3.12, compiled Triton 1.14, fp32 gradient accumulation's adds 0.31 (17,121 launches),
  attention 0.28, copies 0.16.
- **Kept: packed micro-batches** (`grpo_objective.longest_first`, `micro_batches`): an update's 128 rollouts longest
  first, each micro-batch as many as 4 × 1,200 frames hold at its first rollout's forward length, rounded down to a
  power of two (4, 8 or 16 at the bench's lengths; 32 or 64 when an update's longest forward is at most 144 or 64
  frames). Each size compiles once, at its first use (+40 s that update), so the sizes stay few: a first try at any
  size that fit recompiled through window 2 (and its permutation replaced the window's stream order, which the checks
  caught). Forward frames 539 → 517–520 a rollout, an update 5.63 → 4.97–5.19 s in every run with it.
- **Dropped:** the depformer's decode attention (one query over ≤16 keys) as one compiled reduction: 49 against 157
  µs a call alone in CUDA graphs at 768 rows, but 14.8 against 11.6 ms a step in the run, generation 155 → 163 s; its
  run's gain was π_old's pass, which it doesn't touch. The window's codes, kept tokens, advantages and π_old's
  logprobs on the GPU (no copy from pageable memory a micro-batch): π_old's pass 61 s, no gain.
- **Noise:** on the same code Modal's H200 hosts gave window 2's generation 155–168 s and π_old's pass 27–61 s (GPU
  busy 72–85%): ~±8% a run, more than any lever left, so the loop stopped there (2026-12-12, 7 runs, ~$13 of the
  $25 the user approved on 2026-12-11).
- **Open:** π_old's pass is a grad-enabled forward of the window's 2,560 rollouts, about a third of an update's
  kernels (~30 s), as the 27 s run shows; its usual 52–61 s stall somewhere other than the host copies. Generation,
  half the window, is GPU-bound.
