# The 3B's SFT on Modal and HF Jobs

Read when touching `training/cloud/`, launching or watching a run on Modal or HF Jobs, or spending the Halo credits.
Back to [CONTEXT.md](../../CONTEXT.md) · [Credits](#credits) · [Layout](#layout) · [Bench](#bench) · [Runs](#runs) ·
[State](#state)

## Credits

- The user (2026-12-09): "optimize ... training on h100, can use credits here if need
  https://research-crafter.com/p/connect/credits. then start full training on new data on hugging face and modal
  with best config"; spend approved for the speed loop (≤ $45), the manifest pass and the full run on the rest.
- Research Crafter's `connect` project shares two compute accounts (`CRAFTER_PROJECT=connect crafter credits`):
  Modal, $230 (`~/.modal.toml` profile `connect`, workspace bik-huynguyen; ~35 H100-h at list price) and HF Jobs,
  $150 (huybik's token, `.env`'s `HF_TOKEN`; H200 $5/h, ~30 h). Launches outside Crafter's Lush spend the same
  accounts but do not show on its board.
- Both lines reach the Hub fast; unset the Mac's proxy variables before `modal` or `hf` (the CLI cannot reach
  Modal through it).

## Layout

- `h100.sh install` builds the pinned .venv without a GPU (`setup` runs it after its GPU checks): the Modal image
  runs it, HF Jobs runs `setup` in the job.
- `training/cloud/box.py`, the container's side on either provider: `prepare` (upstream's files, the vi6k
  tokenizer and init map from the recovery repo's `weights/`, the toggle's start built as `restart.sh` builds it,
  `upstream_stable`'s 108,000 pair, `curation/*.parquet` and `eval/` from the cache repo, the noise bank), `bench`,
  and `segment RUN --hours H` (restore the run from its recovery prefix as docs/finetune.md's replacement pod does,
  `h100.sh run`, SIGTERM after H hours so the final sync uploads the newest pair; exit 3 then, 0 when the run ended).
- `training/cloud/modal_app.py`: image (debian, uv ≥ 0.9: the base image's 0.7 picked Python 3.14.0b3), volume
  `hibiki` (`/vol/weights`, `/vol/data/{eval,curation,rirs_noises,hub}`), functions `prepare`, `manifest`
  (`manifest.py build --push`, a container a group of folders), `bench_run` (`H100!`, the mounted checkout's code)
  and `segment` (`H100!`, a clone of the run's commit, its codes on an 800 GiB local disk; 22.5 h, then it spawns
  the next while segments remain).
- `training/cloud/hf_job.sh`: an `ubuntu:24.04` job on `h200` (driver 595.112, 700 W, 23-CPU quota, ~2 TB RAM
  visible, 27 TB disk; checked 2026-12-09): clone at the commit, `h100.sh setup`, `prepare`, one `segment`.

## Bench

`modal run training/cloud/modal_app.py::bench` (the autoresearch loop's `.auto/measure.sh`): `upstream_stable`'s
command from its 108,000 pair and AdamW moments, constant 3e-6, 8,192-frame updates, 300 updates; real stream
frames a second over updates 101–300, their loss and gradient norm (a seeded plan: the same batches every run), and
`nvidia-smi` every 0.5 s. `--profile N` adds N updates under torch.profiler, their kernels by kind. A check
(`.auto/checks.sh`) holds every variant to the same work and math: the measured updates' audio and text token counts
equal, loss within 0.001 and gradient norm within 3% of the baseline, nvidia-smi's peak within 1 GiB of it.

- Baseline (2026-12-09, Modal H100 80GB HBM3, driver 620.70, 700 W, at `ec8f882`'s code): 18,909 frames/s,
  0.400 s an update, loss 2.1995, gradient norm 6.095, peak 75.8 GiB, GPU 96.5% busy at 678 W; the Vast H100 SXM
  read 19,062 on the tranche caches. A/A rerun: 18,834 (−0.4%), loss Δ3e-5, gradient norm Δ0.04%.
- Profile of 10 updates (405 ms each under the profiler): kernels 391 ms; matmuls 239, the bf16 AdamW kernel 36.9
  (475 launches; ~13 at HBM speed), compiled Triton 66.6 (the SiLU gating's backward ~19, near HBM speed), eager
  elementwise and embedding backward 24.5, cuDNN flash attention 12.6, copies and memsets 10.6; the depformer's
  16-step attention runs as bmm's on cuBLAS's 64x16 tiles (~15 of the matmuls).
- Startup (container to first update) 5–11 min, compile and the first 100 updates 2.5–8 min: a segment pays them
  once a day.

## Runs

(the 40k run: below once started)

## State

- 2026-12-09: manifests built and pushed for every folder of `upstream_stable` and of the 40k caches (none had
  one: the streaming refactor, #286, landed that day).
