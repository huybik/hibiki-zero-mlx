# The 3B's SFT on Modal and HF Jobs, the phone student's on Colab

Read when touching `training/launch/cloud/`, launching or watching a run on Modal, HF Jobs or Colab, or spending the Halo
credits. Back to [CONTEXT.md](../../CONTEXT.md) · [Credits](#credits) · [Layout](#layout) · [Colab](#colab) ·
[Bench](#bench) · [Runs](#runs) · [State](#state)

## Credits

- The user (2026-12-09): "optimize ... training on h100, can use credits here if need
  https://research-crafter.com/p/connect/credits. then start full training on new data on hugging face and modal
  with best config"; spend approved for the speed loop (≤ $45), the manifest pass and the full run on the rest.
  2026-12-11: "help me optimize grpo then do full grpo run", up to $25 of Modal for GRPO's speed loop (it took ~$13).
- Research Crafter's `connect` project shares two compute accounts (`CRAFTER_PROJECT=connect crafter credits`):
  Modal, $230 (`~/.modal.toml` profile `connect`, workspace bik-huynguyen; ~35 H100-h at list price) and HF Jobs,
  $150 (huybik's token, `.env`'s `HF_TOKEN`; H200 $5/h, ~30 h). Launches outside Crafter's Lush spend the same
  accounts but do not show on its board.
- Both lines reach the Hub fast; unset the Mac's proxy variables before `modal` or `hf` (the CLI cannot reach
  Modal through it).

## Layout

- `h100.sh install` builds the pinned .venv without a GPU (`setup` runs it after its GPU checks): the Modal image
  runs it, HF Jobs runs `setup` in the job.
- `training/launch/cloud/box.py`, the container's side on either provider: `prepare` (upstream's files, the vi6k
  tokenizer and init map from the recovery repo's `weights/`, the toggle's start built as `restart.sh` builds it,
  `upstream_stable`'s 108,000 pair, `curation/*.parquet` and `eval/` from the cache repo, the noise bank), `bench`,
  `segment RUN --hours H` (restore the run from its recovery prefix as docs/finetune.md's replacement pod does,
  `h100.sh run`, or `h100.sh grpo` for a `GRPO_RUNS` name, SIGTERM after H hours so the final sync uploads the newest
  pair; exit 3 then, 0 when the run ended), `grpo-profile START` (`grpo_profile.py` on GRPO's data, anchored to
  START, `nvidia-smi` beside it; one `PROFILE` line), `grpo-bench RUN` (a `GRPO_RUNS` run's command for two windows,
  one `GRPO_BENCH` line: [grpo-speed](grpo-speed.md#the-bench)) and `validate MODEL...` (`validate.py` on `VALIDATION`'s caches
  as a run validates; a `VALIDATE` line each, to read a run on a newer cache) and `test MODEL... --name NAME` (the ship
  gates' `eval.py --laal` at seed 43 on `TESTS`, each model under its run's config, to the recovery repo's
  `tests/NAME/` as each ends; compared on the Mac by `bootstrap.py`, [sft-evaluation](sft-evaluation.md#side-tools)). A fresh run's start (`--model-weight`, `--optimizer-state`,
  `--teacher-weight`) comes from the recovery repo at its path under `weights/`.
- A decay branch (`--schedule decay`) that ends in a segment is averaged there (`average`): its last 5 kept models
  (`--keep-checkpoints 5`, the plan's "last 3–5", 02_sft_recipe.md step 3), then `eval.py` scores the average and the
  final model as the run validates (its sets with their repeat sets, batch 256, its seed), and the average and both
  `metrics.json` go up to `RUN/average/`, both `predictions.csv` to the restricted repo's (`put_scores`: they hold
  `giga-heldout/short`'s rows, private by GigaSpeech 2's terms). `hf_sync` keeps `max(2, keep_checkpoints)` completed
  models on the Hub (2 trainers), and `average` fetches any missing locally, so preemptions in the last saves still average.
- `training/launch/cloud/modal_app.py`: image (debian, uv ≥ 0.9: the base image's 0.7 picked Python 3.14.0b3), volume
  `hibiki` (`/vol/weights`, `/vol/data/{eval,curation,rirs_noises,hub}`), functions `prepare`, `manifest`
  (`manifest.py build --push`, a container a group of folders), `bench_run` (`H100!`, the mounted checkout's code), `grpo_bench_run` (`H200`, the same code)
  and `segment` (`H100!`, a clone of the run's commit, its codes on an 800 GiB local disk). `train --hours H` sets a
  deadline H hours on, the budget's: a segment runs to 22.5 h or the deadline and spawns the next while an hour is
  left, and a preempted one (Modal restarts it on the same input) keeps the deadline. Its CPU and memory are
  (request, limit), 8–16 cores and 64–192 GiB: Modal bills the larger of request and use, and 16 cores and 128 GiB
  reserved would add ~40% to the H100's $4.29 an hour (2026-12-10).
- `training/launch/cloud/hf_job.sh COMMIT TIMEOUT COMMAND...`: an `ubuntu:24.04` job on `h200` (driver 595.112, 700 W,
  23-CPU quota, ~2 TB RAM visible, 27 TB disk; checked 2026-12-09): clone at the commit, `h100.sh setup`, `prepare`,
  then one `box.py` command; `segment RUN` runs to an hour before the job's timeout, so its kill never cuts the final
  sync or an average. A run continues on its own commit (`run.json`; h100.sh refuses another), whose `hf_job.sh`
  may take the older `RUN COMMIT TIMEOUT` order (`upstream_40k_rep`'s, 514d355, does). A run started before the
  layout change (2026-12-14: `training/cloud/` became `training/launch/cloud/`, `training.finetune` split into
  features) continues only from a checkout at its own commit: today's `colab_job.sh` fetches its `hf_job.sh` by
  the new path, and Modal's `segment` runs the new module names on the run's old clone.
- One provider at a time on a run: h100.sh's lock holds one container, and two machines on one prefix would both
  restore it and mix their pairs. A stopped segment checks its newest pair reached the Hub (exit 1 if not; before
  this commit `pair_steps` read a generator twice and the check never fired: 514d355's runs), and a
  prefix with `run.json` but no pair (a container lost before its first upload) continues from the start.

## Colab

- The phone student and its 4-bit QAT run on Colab (user, 2026-12-11: "student can train on google colab on a100
  my hoanghuy89@gmail.com account"): the compute units of the user's Google AI Pro (376.5 on 2026-12-11, each
  grant expiring after 90 days); a busy kernel keeps its VM up to 24 h with no browser open.
- `training/launch/cloud/colab_job.sh G4,A100 COMMIT HOURS segment RUN` (or `grpo-profile`, `validate`) from the Mac, the .env
  loaded in the shell as for `hf jobs`: the Colab CLI (`colab`, `uv tool install google-colab-cli`, signed in with the
  Colab scope alone) starts a VM, copies the HF tokens to it, runs hf_job.sh in its kernel (output here and in the
  VM's `/root/job.log`) and stops the VM when the job ends, or half an hour past HOURS; HOURS 2 to 23. Run it in the background and watch its
  output as an HF job's. The VM lives as long as the launcher (stopped when the job ends, or the launcher does, a
  plain `kill PID`, a closed terminal or a gone output reader included; SIGKILL leaves it to `colab stop`; a failed stop is logged in
  `~/.config/colab-cli/colab_job.log`); a lost connection leaves it polling the VM's log until the job's end, a failed
  `colab sessions` read as no answer. The CLI may hang after printing "Connection was lost", even before the job starts (2026-12-12: an A100 idle
  3.2 h, ~30 units, the launcher waiting on the hung `exec`): that line ends the wait, and a job that never started
  ends the launcher and the VM. A watcher on the launcher's output must read it from its first line. After a lost
  connection the launcher's output stops; the job's own log on the VM goes on: `colab ssh -s SESSION -- tail /root/job.log`
  (2026-12-13: Stage 1's segment lost it 3 h in, its job unharmed). A segment that runs out of hours exits 3:
  launch the next, which restores the run and fetches its start's files again (a VM keeps no disk).
- GPUs: G4 (the RTX PRO 6000, 96 GB, sm_120, as HF's `rtx-pro-6000`) or A100 (sm_80: in `h100.sh`'s checks for
  Colab, bf16 only, its first run its check). A T4 VM read driver 580.82.07 (CUDA 13.4 needs 580), Ubuntu 24.04,
  root, 236 GB of disk. Capacity comes and goes: from ~15:25 to 15:52 +07 on 2026-12-11 both answered HTTP 503
  (`colab new`; a T4 came at once), and the web UI fell back to a T4, so the launcher asks again 2 minutes after each round (the CLI retries each GPU ~70 s first).
  G4 has no high-RAM shape (`--high-mem`: HTTP 400). An A100 (40 GB, 83 GB of RAM, 12 CPUs) costs 9.59 units an
  hour (`colab usage`, 2026-12-11): ~38 A100-hours in the 369 left; G4's rate is unmeasured. A VM's setup takes ~1 h
  before its command: hf_job.sh's ~25 min, then `box.py prepare`'s ~30 min, eval/'s 7,551 files at ~7 a second.
- A phone student's start is cut on the Mac (cut.py, then cut_slices.py: [04_phone_student](../upstream_3b_plan/04_phone_student.md#3-clean-start-training-recipe-stages-13))
  and put under the recovery repo's `NAME/` (`weights/NAME/` on a box), where `fetch_start` gets its model and its
  `--config-path` (the 40k teacher's: [student-40k](student-40k.md)); a decay's average is scored with the run's own config. `box.py validate` and `score` take the
  3B's config: a student's validation is its run's own.

## Bench

`modal run training/launch/cloud/modal_app.py::bench` (the autoresearch loop's `.auto/measure.sh`): `upstream_stable`'s
command from its 108,000 pair and AdamW moments, constant 3e-6, 8,192-frame updates, 300 updates; real stream
frames a second over updates 101–300, their loss and gradient norm (a seeded plan: the same batches every run), and
`nvidia-smi` every 0.5 s (`--warm` ≥ 10, the first logged update). `--profile N` adds N updates under torch.profiler, their kernels by kind. A check
(`.auto/checks.sh`) holds every variant to the same work and math: the measured updates' audio and text token counts
equal, loss within 0.001 and gradient norm within 3% of the baseline, nvidia-smi's peak within 1 GiB of it.

- Baseline (2026-12-09, Modal H100 80GB HBM3, driver 620.70, 700 W, at `ec8f882`'s code): 18,909 frames/s,
  0.400 s an update, loss 2.1995, gradient norm 6.095, peak 75.8 GiB, GPU 96.5% busy at 678 W; the Vast H100 SXM
  read 19,062 on the tranche caches. A/A rerun: 18,834 (−0.4%), loss Δ3e-5, gradient norm Δ0.04%.
- Profile of 10 updates (405 ms each under the profiler): kernels 391 ms; matmuls 239, the bf16 AdamW kernel 36.9
  (475 launches; ~13 at HBM speed), compiled Triton 66.6 (the SiLU gating's backward ~19, near HBM speed), eager
  elementwise and embedding backward 24.5, cuDNN flash attention 12.6, copies and memsets 10.6; the depformer's
  16-step attention runs as bmm's on cuBLAS's 64x16 tiles (~15 of the matmuls).
- The loop's levers (2026-12-09/10, each the same tokens, loss within 0.001), 18,909 → **20,962 frames/s (+10.9%)**,
  0.36 s an update, peak 75.2 GiB, GPU 98.9% busy:
  - bf16 AdamW's three roundings from one `tl.randint4x` draw an element (`bf16_adamw.py`): +3.6%, its kernel
    36.9 → 19.6 ms (~70% of HBM speed for its 46 GB);
  - the loss on the delayed timeline (`losses.scored_forward`: targets and masks shifted to the logits, not moshi's
    per-codebook roll, NaN fill and stack of the [B, 16, T, 2,048] logits): 0.5 GiB less, its time hidden until the
    next lever;
  - no host sync in an update: +3.7%. moshi's conditioner copied the direction tokens from pageable memory (two
    `.to(device)`; `direction.conditions` now pins them, non-blocking) and `audio_codebook_weights` built a tensor
    from a list on the GPU: each stopped the CPU until the GPU caught up, so launches no longer ran ahead;
  - the trunk's 33 embeddings summed in one compiled graph (`forward_trunk_hidden`, where moshi's `forward_text`
    adds them one bf16 kernel at a time): +3.0%.
- Tried and dropped: the depformer's 16-position attention as broadcast products (+20% time, +2.9 GiB: inductor
  materializes them); inductor's `coordinate_descent_tuning` (−1.7%, 3.6 GiB less, compile 4 min longer); the
  depformer's 16 inputs compiled (−0.5%); two elements a Philox draw (−1.2%).
- Modal once placed the bench on an H100 at 1,385 MHz and 568 W (−11.8% for the same code): `sm_mhz` is a metric,
  and a bench far under the usual ~1,630 MHz at ~690 W runs again before it counts.
- Profile with the syncs gone (10 updates, 376 ms each under the profiler, before the compiled embeddings): kernels
  369 ms; matmuls 247, compiled Triton 69, AdamW 19.8, cuDNN attention 12.9, the depformer's bmm's 16, embedding
  backward and its `where` masks 9.7, copies 5.5. What is left outside the matmuls is ~1% a lever, about a bench's
  cost each against a ~$200 run's 1%.
- Startup (container to first update) 5–11 min, compile and the first 100 updates 2.5–8 min: a segment pays them
  once a day.

## Runs

- `upstream_40k` (Connect E92): Modal app `ap-j6Wn9fDjNE5O7mxE4yvJlR`, 2026-12-10 07:31–12:55 +07 at `1af6b2f`,
  0.37 s an update; 2,540,849 streams, 266,347 updates an epoch. Ended by its stop rule at 45,000 (stale at 18,000,
  36,000 and 45,000; the best, 27,000, by FLEURS dev). Mean chrF of the 11 sets 37.78 at the 108,000 start →
  39.58, 39.65, **39.95**, 39.91, 39.64 (FLEURS dev pair 38.97 → 41.25, 41.20, **41.77**, 41.59, 41.30). Teacher-forced
  VI→EN 3.399 → 3.337–3.388, EN→VI 2.242 → 2.227–2.260. `fleurs-vi/dev/repeat` 51.25 → 34.95, 40.70, 34.17, 38.89,
  43.03 (`upstream_stable`'s last six: 42–51); `fleurs-en/dev/repeat` 67.89 → 62.3–65.7. Its Vietnamese repeat rows
  were 1.5% of EN→VI (vivoice's 333 h, all that qualify, against 21,742 h), its English ones 5.0% (600 h of 6,839).
  FLEURS dev ends 0.3–0.5 s later at 9,000 and back to 4.0 s VI→EN by 45,000. Raw: `/Volumes/data/hibiki-zero-evals/
  modal-upstream_40k-2026-12-10/`; the Hub's `artifacts/val_log.jsonl` trails a validation (hf_sync sends the logs
  with the next pair).
- `upstream_40k_rep`: `upstream_40k`'s data with the Vietnamese repeat rows back at 5%, one whole epoch at 3e-6 with
  no stop rule (user, 2026-12-10: "continue do one full epoch and no early stopping with new repeated rows
  include"), from its 45,000 pair, seed 54. Repeat folders add `en-vi/yodas`, `yodas_more`, `yodas2` (their real
  Vietnamese clips meet the curation's `clean` gate only; `en-vi/vietspeech` is 16 kHz): EN→VI 451,136 repeat rows,
  1,087 h, 5.0% of 21,742 h, from 3,090,684 qualifying clips of 7,447 h, picked by id CRC across the folders (so
  ~49 h of them vivoice's); VI→EN unchanged, 15,574,926 rows (a manifest-only `rows.load_rows` of both sets
  matched the trainer's counts). Connect E93: Modal app `ap-lshE8NvyEj9H3ABCCAO1kE` from 13:19 +07 at `514d355`
  (`--hours 29`), 2,592,024 streams, 271,749 updates, 0.37 s an update; validations take ~7 min. Each validation
  (raw lines: `/Volumes/data/hibiki-zero-evals/modal-upstream_40k_rep-2026-12-10/`), against the 45,000 start:

  | Update | Mean (11) | FLEURS vi / en | vi-rep / en-rep | TF VI→EN / EN→VI | End offset | vi-rep sim / HNR |
  |---|---|---|---|---|---|---|
  | 0 (45,000) | 39.64 | 40.62 / 41.97 | 43.03 / 65.68 | 3.380 / 2.227 | 4.0 / 3.1 s | 0.54 / 8.9 dB |
  | 9,000 | 40.24 | 41.14 / 42.42 | 59.83 / 67.00 | 3.369 / 2.212 | 5.3 / 2.1 s | 0.58 / 8.2 dB |
  | 18,000 | 40.54 | 41.41 / 43.63 | 60.57 / 66.14 | 3.368 / 2.217 | 5.8 / 3.1 s | 0.57 / 7.8 dB |
  | 27,000 | 40.34 | 40.96 / 43.18 | 57.80 / 66.93 | 3.411 / 2.206 | 4.0 / 2.1 s | 0.58 / 8.5 dB |
  | 36,000 | 40.51 | 40.87 / 43.40 | 63.35 / 65.42 | 3.395 / 2.202 | 4.6 / 2.7 s | 0.58 / 8.0 dB |
  | 45,000 | 40.06 | 40.44 / 42.43 | 64.26 / 65.67 | 3.387 / 2.195 | 4.0 / 3.4 s | 0.59 / 7.0 dB |
  | 54,000 | 40.39 | 41.03 / 43.32 | 63.75 / 62.94 | 3.385 / 2.186 | 4.6 / 2.1 s | 0.57 / 7.2 dB |
  | 63,000 | 40.77 | 41.00 / 43.85 | 60.66 / 66.34 | 3.392 / 2.192 | 4.9 / 2.7 s | 0.59 / 8.5 dB |
  | 72,000 | 40.83 | 41.42 / 43.69 | 62.45 / 68.51 | 3.378 / 2.179 | 5.0 / 2.2 s | 0.59 / 8.0 dB |
  | 81,000 | 41.09 | 41.80 / 44.60 | 70.32 / 68.04 | 3.388 / 2.184 | 4.3 / 2.8 s | 0.63 / 7.0 dB |
  | 90,000 | 41.21 | 41.84 / 44.37 | 65.48 / 65.81 | 3.385 / 2.178 | 3.7 / 2.1 s | 0.60 / 8.1 dB |
  | 99,000 | 41.03 | 41.55 / 45.16 | 66.84 / 66.93 | 3.373 / 2.174 | 4.2 / 2.5 s | 0.60 / 7.2 dB |
  | 108,000 | 40.61 | 40.29 / 43.59 | 68.24 / 64.82 | 3.382 / 2.164 | 3.7 / 2.3 s | 0.62 / 7.1 dB |
  | 117,000 | 41.07 | 41.90 / 44.76 | 63.03 / 63.35 | 3.406 / 2.171 | 4.3 / 2.0 s | 0.60 / 7.6 dB |
  | 126,000 | 41.00 | 41.72 / 43.63 | 57.88 / 65.40 | 3.373 / 2.155 | 4.2 / 1.8 s | 0.59 / 8.5 dB |
  | 135,000 | 41.04 | 41.49 / 44.10 | 67.64 / 63.36 | 3.374 / 2.158 | 4.7 / 3.0 s | 0.59 / 6.9 dB |
  | 144,000 | 41.62 | 41.90 / 45.12 | 63.07 / 64.40 | 3.379 / 2.149 | 4.3 / 1.7 s | 0.59 / 7.7 dB |
  | 153,000 | 41.49 | 42.20 / 44.96 | 62.06 / 67.02 | 3.393 / 2.154 | 4.3 / 2.5 s | 0.59 / 7.8 dB |
  | 162,000 | 41.35 | 41.91 / 44.46 | 60.20 / 65.19 | 3.354 / 2.148 | 3.9 / 2.1 s | 0.60 / 7.6 dB |
  | 171,000 | 41.20 | 42.09 / 43.45 | 67.69 / 64.58 | 3.384 / 2.146 | 3.9 / 2.9 s | 0.62 / 7.3 dB |

  The toggle is back above `upstream_stable`'s 51.25 within 9,000 updates and climbs (57.8 → 70.3 at 81,000), then swings between 57.9 and 68.2; the mean,
  flat near 40.4 to 54,000, rises from 63,000 (41.62 at 144,000; the FLEURS pair 43.58 at 153,000), the teacher-forced
  EN→VI loss falling with it (2.149 at 144,000). The Vietnamese repeat output's HNR (its new targets are YouTube's, under `clean` alone; Tier 2 gates
  them for the decay) moves between 6.9 and 8.5 dB. From 144,000 the mean stays within 41.2–41.6, and the epoch
  stopped at 171,000 of 271,749 (user, 2026-12-11: "start decay now on it as the current run plateau"): its app
  stopped after that validation (309 s) at 08:41 +07, the 162,000 and 171,000 pairs left on the Hub.
  Then, by the plan (user, 2026-12-10: "after done first epoch also continue with lr
  decay and grpo", "check @docs/upstream_3b_plan/ for decay and grpo"):
  - `upstream_40k_decay`: the 171,000 pair to 0 as 1 − sqrt over one pass of `curation_decay.parquet` (Tier 2, and
    the rows the epoch had not reached and every short turn that Tier 2's gates keep but its quota: [decay-data](decay-data.md)),
    6,682,451 rows, 13,057 source h, 1,193,314 streams in 103,198 updates; seed 55, a 0.3 single-row share
    ([short-turns](short-turns.md)), pairs and validations every 5,000 on the
    essentials ([sft-evaluation](sft-evaluation.md)), then averaged (above). Its start, scored as it validates, by
    `modal_app.py::score` ([decay-data](decay-data.md#state)). Launched on the user's word (2026-12-11: "i updated
    main, launch the job from it") at main's `c609c987` (#294's loading and averaging) on HF Jobs `h200`, job
    `6b1b6ac37e960a4a63364810`, `--timeout 16h`, at 10:15 +07; it trained from 10:48 at 0.353 s an update (the
    epoch's last on Modal's H100: 0.367), its first losses and gradient norms the epoch's last (2.07–2.19 against
    2.185, 6.0–6.4 against 6.32). It ended at 21:37 (0.339–0.360 s an update), averaged and scored by 21:43.
    Its validations are in Connect's T83: the FLEURS pair 42.95 at the start, 44.0–44.9 from 60,000 (best 44.87 at
    100,000), end offsets down on every set, `fleurs-vi/dev/repeat` 65.21 → 56.8–64.5 (under the gate's 60 at
    the end), `fleurs-en/dev/repeat` held. `average`'s scores of the final and the average of its last 5 (T84;
    chrF / end offset, empty turns where any):

    | Model | FLEURS-vi | FLEURS-en | `giga-heldout/short` | `yodas-en/short` | Repeat VI / EN |
    |---|---|---|---|---|---|
    | Final, 103,198 | 43.44 / 3.2 s | 46.14 / 2.0 s | 67.04 / 2.6 s, 2 | 42.50 / 3.2 s, 3 | 59.11 / 68.29 |
    | Average of 85,000–103,198 | 43.60 / 3.6 s | 44.88 / 2.0 s | 67.01 / 2.6 s, 2 | 43.48 / 3.2 s, 3 | 59.46 / 66.38 |

    The final won the FLEURS pair, 44.79 against 44.24 (FLEURS-en +1.25, [+0.54, +2.03] by `bootstrap.py`; the rest
    within noise): GRPO starts from `upstream_40k_decay/checkpoints/model_step103198.safetensors`. Under `c609c987`
    their predictions went up to the public repo; moved to the restricted repo by hand (2026-12-11). Raw lines, the
    job's log and the scores in `/Volumes/data/hibiki-zero-evals/hf-upstream_40k_decay-2026-12-11/`.
  - GRPO from the better of its final and its average by the FLEURS pair, anchored to it at β 0.02 (`anchored`), on
    `GRPO_DATA` (the 40k caches under Tier 1, `REPEAT_40K`, `EVALS`' four sets, a 0.3 single-row share:
    [short-turns](short-turns.md)): `GRPO_RUNS["grpo_40k"]`, from the decay's final, sized by `grpo-profile` and
    sped up on the bench ([grpo-speed](grpo-speed.md#the-h200)). Connect E95: HF job `6b1c3ce383f78225c49d8370` at
    `ded09aac`, 2,000 updates 01:11–09:13 +07 on 2026-12-12 (~13.4 s an update with its evaluations, ~$40). Every
    validation from 400 to 1,800 set a new FLEURS-pair best, so the stop rule never fired (chrF / end offset, empty
    turns where any):

    | Update | FLEURS-vi | FLEURS-en | `giga-heldout/short` | `yodas-en/short` | Repeat VI / EN | Pair | 4-set mean |
    |---|---|---|---|---|---|---|---|
    | 0 | 44.21 / 3.8 s | 45.42 / 1.8 s | 68.02 / 2.7 s, 2 | 42.47 / 3.1 s, 2 | 60.61 / 68.37 | 44.81 | 50.03 |
    | 1,800 (best) | 45.84 / 1.5 s | 48.35 / 0.7 s | 69.43 / 2.1 s | 44.58 / 2.0 s | 62.20 / 73.31 | 47.09 | 52.05 |
    | 2,000 | 45.51 / 1.4 s | 47.85 / 0.8 s | 69.92 / 2.1 s | 44.45 / 1.8 s | 63.86 / 71.70 | 46.68 | 51.93 |

    The VI→EN length ratio held (1.21 → 1.19), the repeat output's voice too (0.62 → 0.63, HNR 7.8 dB); KL to the
    anchor 0.0144 text / 0.0067 audio at 1,800. Every validation (Connect T88), the job's log and the run's logs:
    `/Volumes/data/hibiki-zero-evals/hf-grpo_40k-2026-12-12/`.
  - The ship gates ([03_grpo_and_eval](../upstream_3b_plan/03_grpo_and_eval.md#3-full-evaluation--ship-gates)) on
    `grpo_40k/best/best_step001800.safetensors` against `grpo1400` (Connect E99, T90–T91: `box.py test … --name
    grpo_40k_ship`, job `6b1cadd3cc12545d6563e3da` at `c9ed937d`, 41 min; `grpo1400` scored 45.44 against its 45.48).
    `bootstrap.py`, B − A [95% interval]: the 11 test sets 45.44 → 46.75, +1.31 [+0.89, +1.74]; real speech VI→EN
    +0.92 [+0.61, +1.21], EN→VI +9.03 [+8.13, +9.91]; noisy EN→VI +14.15 (44.38 / 47.88); the VieNeu-voiced VI→EN
    sets −2 to −5, as expected. The toggle answers in the asked language (EN→VI outputs in English 0–1 a set against
    `grpo1400`'s up to 59 of 180), repeats 62.70 / 72.21, FLEURS-vi's quietest quarter +2.89 [+1.82, +3.92], voice
    similarity and HNR at least `grpo1400`'s on every set. One gate run misses: `giga-heldout/short`'s end offset 2.2 s
    against 2.0 (`grpo1400` 2.6); FLEURS VI→EN ends later than `grpo1400`'s (1.7 against 1.0 s, LAAL 2.88 against
    2.35), EN→VI sooner (0.7 against 1.8 s). Not run: OneVoice's and `user5/` clips (missing), ASR WER, room
    hallucination. Scores, the bootstrap and the counts: `/Volumes/data/hibiki-zero-evals/hf-grpo_40k_ship-2026-12-12/`.
## State

- 2026-12-10: an lr-0 check (`--lr 0 --condition-lr 0`, validations at updates 10 and 20) moved the VI→EN
  teacher-forced loss 3.4007 → 3.4145, on main's training code as on this branch's. The cause: a run branched
  from a pair (`--optimizer-state`) took the pair's peak rates, which `load_state_dict` restored, over its own.
  Fixed in `checkpoints.load_optimizer_state`; after the fix both caches score the same at 10 and 20 (3.39774,
  2.24228). No run was affected: `upstream_40k`, the bench and `restart.sh`'s student decays all branched at
  their pair's own rates.

- 2026-12-09: manifests built and pushed for every folder of `upstream_stable` and of the 40k caches (none had
  one: the streaming refactor, #286, landed that day).
