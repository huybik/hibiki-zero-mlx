# SFT launcher and recovery

Read when touching `training/launch/h100.sh`, `training/core/run/hf_sync.py`, or the checkpoint writer
and resume in `training/core/run/checkpoints.py` (shared by `train.py` and `grpo.py`), or the run
directory's files both it and `hf_sync` read (`run_files.py`: the pairs, `best.json`).
Back to [CONTEXT.md](../../CONTEXT.md) · [Launcher](#launcher) ·
[Checkpoints and recovery](#checkpoints-and-recovery)

The trainer itself is in [sft-training](sft-training.md); how a checkpoint is chosen and promoted
in [sft-evaluation](sft-evaluation.md#checkpoint-selection); the pod procedure in
[docs/finetune.md](../finetune.md).

## Launcher

`training/launch/h100.sh` runs from the repo root and invokes modules as
`python -m training.<package>.<module>`.

- `setup` needs Linux, driver 580+ (CUDA 13), exactly one H100 or H200 (Hopper, compute capability
  9.0), RTX PRO 6000 Blackwell (12.0, 96 GB) or RTX 5090 (12.0, 32 GB: the phone student's runs,
  2026-11-23), uv, a C compiler, cmake, network for rustup, and no existing `.venv`. It builds a
  relocatable `.venv` on free-threaded Python 3.14 ([environment](environment.md#python); Rust for
  the safetensors and sphn source builds; built aside and moved into place, so a failure leaves
  none) with Torch `2.15.0+cu134` (CUDA 13.4, the newest build on 2026-11-03), the newest of every
  pinned dependency (`huggingface-hub` 2.4), and `moshi==0.2.13 --no-deps` (moshi declares
  `torch<2.10`; 0.2.13 is its newest release and runs on 2.15). Moving a run onto a new env:
  [docs/finetune.md](../finetune.md#move-a-running-run-to-another-pod).
- `preflight` checks:
  - a clean tracked tree;
  - free-threaded Python 3.14, exact Torch and Moshi versions; one H100 or H200 with compute
    capability 9.0, or an RTX PRO 6000 or RTX 5090 with 12.0 (both GB202);
  - GPU memory, RAM (the container's cgroup limit when lower than `/proc/meminfo`, which shows
    the host on Vast) and disk, as `h100.sh sizes` computes them from the run's weights (their
    safetensors headers: `--model-weight`, and `--teacher-weight` when given), so one check
    serves the 3B and the phone student (2026-11-23). `preflight` alone checks the 3B's SFT at
    the default `--keep-checkpoints`.
    - GPU, SFT and GRPO alike: what the optimizer's step holds, `4 * elem` bytes a model parameter
      (`elem=4` for fp32, `elem=2` for `--bf16-adamw`: weights, gradients, AdamW's two moments) and
      2 a teacher's: 46.7 GiB on fp32 3B, 23.3 on `--bf16-adamw` 3B, 24.9 on fp32 heads student
      under the 3B, 15.4 on `--bf16-adamw` heads student under the 3B. The activations come on top,
      sized by each run's profile (`--batch-frames`, `--grad-checkpoint`,
      `--grad-checkpoint-layers`, a palettizing run's full-precision copy, GRPO's `--micro-batch`
      and `--gen-frames`, or `--park-states`).
    - RAM: 5% over pinned host buffers plus 17 GiB process overhead (`train.py` and `grpo.py` both
      set `pinned_max_round_threshold_mb:1` so blocks > 1 MB pin at their exact size).
      `CheckpointWriter` pins 3× policy; `HostOffload` adds 3× policy + teacher in GRPO or 2×
      policy + teacher in SFT with `--park-states` (49 GiB on `--bf16-adamw --park-states` 3B, 37
      GiB on `--bf16-adamw --park-states` heads student under the 3B, 92 GiB on 3B GRPO).
    - Disk: free space plus, for `run`, what the run dir already holds (each hard-linked inode
      once): the kept pairs (`--keep-checkpoints`), the promoted model and a pair the sync still
      uploads, a pair 3× the model (`elem=2` for `--bf16-adamw`, `4` for fp32) and 5.5 of margin.
      With `--keep-checkpoints 1`: 94 GiB on fp32 3B, 50 GiB on `--bf16-adamw` 3B, 42 GiB on fp32
      heads student, 24 GiB on `--bf16-adamw` heads student (0 keeps every pair, so it gets the
      default's). Fetched cache codes count as free: the run's fetcher deletes them to keep free
      what the run has yet to write of this need, which `run` exports to it as `HIBIKI_RUN_DISK_GIB`
      ([cache-streaming](cache-streaming.md#the-fetcher)).
  - the model artifacts' hashes, and it fetches validation's speaker model
    (`voice_scores.checkpoint()`), so a run never meets the Hub at its first validation.
  - The sync uploads the pair of each validation step (its cadence, `--val-every`), the newest
    only, and holds its hard links until the Hub has it, at ~12 MB/s (~50 min for the 3B's
    37.5 GB, ~23 min for the depformer student's 16.7 GB). Validate less often than an upload
    takes, or saves land while it still holds an older pair: a 3B run validating every 4,000
    updates (18 min) filled the disk at its 8,000 save;
  - the SHA-256 of the four upstream files in `weights/`.
- `run RUN_NAME [ARGS…]` is the only way to train, and the same command starts and continues.
  It holds `flock` on `runs/.RUN_NAME.lock` (inherited by the trainer and the sync), so a
  second launcher of a running run exits; then preflight:
  - without `runs/RUN_NAME/run_id.json`: an empty run dir (a start cut short before
    `run_id.json` leaves only `train_args.json`, which is removed) and an empty `RUN_NAME/`
    prefix in a public `HIBIKI_HF_REPO`; it writes `train_args.json` (ARGS), then `run_id.json`
    (commit plus random id), then uploads it as `RUN_NAME/run.json`;
  - with it: the saved ARGS (other ARGS are refused), a remote pair no newer than the newest local
    one, a local `best.json` no older than the remote's newest `best/` marker, and a `run_id.json`
    commit equal to HEAD; a missing remote `run.json` (its upload failed) is uploaded if the prefix
    is otherwise empty.
  Either way it runs `train.py --out-dir runs/RUN_NAME ARGS…` (`grpo RUN_NAME` runs `grpo.py`
  the same way, [grpo](grpo.md#running)) beside the `hf_sync` watcher, and
  kills training if sync dies. INT or TERM to the launcher stops training and waits for the sync's
  final upload (`wait` is retried: a trapped signal interrupts it). On an interruptible pod the
  boot script runs it ([docs/finetune.md](../finetune.md#interruptible-pods)).

## Checkpoints and recovery

- A complete pair is `model_stepNNNNNN.safetensors` plus `trainer_stepNNNNNN.pt` (12.5 + 25 GB);
  two are kept locally. `checkpoints.CheckpointWriter` copies the model and optimizer state into
  pinned host buffers on the training stream and returns; a thread waits for the copy, prunes
  to `--keep-checkpoints` − 1 pairs, writes the model then the trainer file (each fsynced before
  its rename, then the directory), and prunes again. The next save, a promotion (which
  hard-links the model file) and the end of training wait for it; a failed write raises at the
  next log step.
- A start in an out-dir with complete pairs resumes the newest one (`checkpoints.open_run`), and
  only if `run_config.json` matches on `RESUME_KEYS` (`checkpoints.claim_run_config`, before the
  model loads, so a resume with other arguments stops in seconds, or after the rooms' encode with
  `--room-share`): data dirs, weights,
  hyperparameters, cadences,
  seed, train row count, evaluation pairs and rows, and total steps. Lines of `train_log.jsonl`
  and `val_log.jsonl` past the resumed step are dropped. A start without a pair begins at step 0
  and removes the logs, `best.json` and `eval/` of a run cut short before its first save.
- Extending a run (more epochs) breaks that contract on purpose, so it is done by hand at a
  checkpoint: stop the run by its PID file right after a pair completes; in `run_config.json` set
  `epochs`, `total_steps` (epochs × `batches_per_epoch`) and `warmup_steps` (`total_steps` ×
  `warmup_fraction`, which the resume recomputes); add the same `--epochs` to `train_args.json`
  and to the command that reruns it (`h100.sh run` compares the two); rerun once the run's lock
  is free (`flock -w <s> runs/.RUN.lock true`): the stopped run's `hf_sync` holds it until its
  upload ends, and `h100.sh run` refuses with "already running" meanwhile. The cosine stretches
  to the new end (the rate steps up where the run then sits earlier in it) and the optimizer state
  carries on. `hf_sync` re-uploads `run_config.json` and `train_args.json` only when their size
  changes (an edit keeping every width, such as 2 to 3 epochs, needs a manual upload to
  `RUN/metadata/`).
- A GRPO run is extended the same way (`both_heads_z`, 200 → 2,000 updates): its last pair, best
  and logs from the Hub; `updates` and `total_steps` edited in `run_config.json` and
  `train_args.json` (sizes such as `--gen-frames` or `--micro-batch` are not resume keys and may
  change); `run_id.json`'s commit set to the code that resumes and uploaded as `run.json`. Copy
  the start's files to another Hub prefix first: the run prunes its own.
- A pair is saved before its validation, and a validation's log line is written after its promotion.
  A resume at a validation step (a multiple of `--val-every`) that `val_log.jsonl` lacks validates
  it first; a finished run exits 0 after loading the data and before loading the model (the boot
  hook's retry loop stops on it). Promotion relinks `best_stepS.safetensors` (a link to a temp name,
  then a rename) unless it is already this run's `model_stepS` (a replacement pod can restore best S
  beside an older pair, then retrain S). A torn last log line, or one missing its newline, is
  rewritten on resume. The writer's thread is not a daemon, so a Python exception still finishes the
  pair being written; the launcher's TERM kills it, and the run resumes from the pair before. A
  replacement pod has `val_log.jsonl` only if it restored the run's `artifacts/` (synced with each pair
  and when the training process exits); a pair's upload starts before its step's validation ends, so a
  run resumed from it validates that step again and may promote it on sampling noise.
- `h100.sh run` refuses to continue unless the local `best.json` is at least as new as the
  recovery repo's newest `best/` marker: a resume without it would promote a worse checkpoint,
  and `hf_sync`, which keeps only the newest remote best, would replace the better one.
- Checked on the pods (2026-11-03), killing `train.py` with `kill -9` and rerunning the same
  command: on the H200 NVL, killed at step 70 with the step-60 pair half-written, it skipped
  that pair, resumed from step 40 and logged the same losses for steps 50–70; on the H100 SXM,
  killed once the step-80 pair was saved but before its validation was logged, it validated
  step 80 first, then trained to 160 at the s/step it had before the kill.
- Checked on the Mac CPU with a tiny random LM (2026-11-02): training, saving, both
  validations, promotion (a lower chrF keeps the promoted checkpoint, a higher one replaces it,
  a run failing the gates promotes none), resumes that rerun a validation cut short mid-run and
  at the final step with the original numbers. The launcher's best-checkpoint check was run on
  fake states.
- `hf_sync.py` uploads under `HIBIKI_HF_PREFIX` (the run name):
  - `checkpoints/`: on each poll, the newest complete pair at a validation step
    (`run_config.json`'s `val_every`) if newer than the remote, keeping the newest two trainers
    and `max(2, keep_checkpoints)` completed models (so a preempted decay branch keeps its last
    models for averaging); the final sync, after exit, uploads the newest pair whatever its step;
  - `best/`: the newest promoted model only;
  - `metadata/run_config.json` and `metadata/train_args.json`;
  - logs (`artifacts/`), with each pair and on the final sync: a machine lost without its final
    sync (a preempted cloud container keeps no disk) still has every validation before its last
    pair on the Hub.
  It requires a public repo and a remote `run.json` byte-equal to the local `run_id.json`. It
  polls every 60 s and aborts after three failures.
- **A rental about to end:** the final sync uploads a 3B run's newest pair and best (~50 GB), which
  takes ~70 min at the ~12 MB/s a box in Japan gave, and a queue waits for each. The 2026-11-23 H100 queue
  stopped `hf_sync` as the trainer exited
  (`pkill -TERM -P <h100.sh pid> -f 'training.core.run.hf_sync '`) and deleted each run's weights
  (the next preflight wants ~93 GiB free). That loses the weights, so decide before the run which
  it must keep; the records (`rsync` without `*.safetensors`, `*.pt`, `.hf_sync`, `*.wav`) go to
  the Mac, checked by checksum, before the instance ends (one `rsync` connection from Japan to the
  Mac gave ~4–6 MB/s, a 12.5 GB model ~49 min).
- Deleting a file from the Hub leaves its LFS object in the repo, and every object counts against
  the account's storage: pruned pairs had grown the recovery repo to 5.5 TB for 1.7 TB of files
  when the Hub refused every upload ("You have exceeded your public storage space", 2026-11-22;
  `list_lfs_files` and `permanently_delete_lfs_files` freed the 3.9 TB, down to 1.6 TB). So after
  each prune, and on the final sync, `hf_sync` frees the objects first pushed under its prefix
  that no file on main still holds (`purge_pruned`; a promoted best is its pair's model byte for
  byte), without rewriting history (`rewrite_history=False` frees the storage too: 15.3 GB
  checked). `HfApi().repo_info(repo).used_storage` gives what the repo counts.
  - So the Hub's history is no backup: an old revision of a file deleted or replaced under a
    run's prefix no longer downloads, unless another file on main holds the same bytes. That
    covers a pair being downloaded while its run prunes it, and the logs a resumed run's final
    sync replaces (a resume that did not restore `artifacts/` keeps only the resumed part). Copy
    a pair elsewhere (e.g. `release/`) before its run prunes it.
  - The final sync purges after uploading the logs, so a failed purge never keeps them off the
    Hub. A failed purge is a failed sync: during training the next poll prunes nothing and
    succeeds; on the final sync three failures fail `hf_sync`, and a box's boot loop relaunches
    the finished run every 5 minutes until the purge goes through.
  - Only runs on a commit with `purge_pruned` (from PR #160) free their prunes; a run continued on
    an older commit leaks as before, so after it ends purge its prefix from a newer checkout:
    `HIBIKI_HF_PREFIX=<run> python -c "from training.core.run.hf_sync import purge_pruned;
    purge_pruned('huybik/hibiki-zero-vi-full-sft')"`.
- The sync and the launcher list the run's remote files with `list_repo_tree` under the prefix,
  which pages through any repo. `model_info(files_metadata=True).siblings` stops at 10,000
  files: once the recovery repo held 16,210 (2026-11-06), the first tranche run (`tranche_epoch1`)
  never saw its own uploads, failed verification three times and stopped at step 210. Checked:
  the tree gives the siblings' files and sizes exactly where those were complete (369 and 5,390
  files).
- The Hub caps a repo at 20,000 files. The recovery repo held 16,223 on 2026-11-06, most of them
  per-row evaluation `.txt` files of `en_speech_streams_epoch1b` (9,736) and
  `en_speech_noisy_epoch2` (5,390); a folder upload over the cap commits in parts until one is
  refused. Upload an evaluation as its `predictions.csv` and `metrics.json` only.
- `hf_sync` never restores anything; restoring is the manual procedure in
  [docs/finetune.md](../finetune.md).
