# Environment

Read when setting up a machine, handling credentials, using external storage or pushing.
Back to [CONTEXT.md](../../CONTEXT.md) · [Python](#python) · [Secrets](#secrets) ·
[Storage](#storage) · [Git](#git)

## Python

- Local work uses the conda base interpreter `/opt/homebrew/Caskroom/miniconda/base/bin/python`
  (Python 3.13), which has the inference and data dependencies installed. The macOS app
  hard-codes the same path. Its PyTorch is 2.15.0, the pod's pin, for the MPS eval
  ([sft-evaluation](sft-evaluation.md#side-tools)), with moshi 0.2.13 as on the pod.
- Inference needs MLX 0.31+, NumPy, rustymimi, sentencepiece, sphn, silero-vad with its `onnx-cpu` extra (the
  voice gate: torch and onnxruntime, which the conda env has; 6.2.3 installed 2026-11-14; without
  onnxruntime the gate fails as it starts), and, for the microphone, sounddevice and livekit (mic
  mode's echo canceller; 1.1.2 in the conda env). Install with `pip install -e .`, an editable
  install that puts the repo root on the path (`inference.core`, the runtime); everything runs with `python -m`
  from the root, which needs no install for the code itself.
- CUDA training uses only the environment that `./training/launch/h100.sh setup` builds; see
  [sft-recovery](sft-recovery.md).
- Free-threaded Python 3.14 (no GIL) for every box env it can run (user, 2026-11-11: "we use this
  new python setup for everything"), at the `.venv`'s package versions except where a package's
  free-threaded wheel turns the GIL back on (av 15.1.0; `box/envs.sh` pins the ones checked).
  The cache builds run on it (`/workspace/envs/cache`, [cache-speed-cuda](cache-speed-cuda.md)).
  Check `sys._is_gil_enabled()` after a job's imports. Importing Triton turns the GIL back on
  (triton-lang/triton#8491, open), and forcing it off under Triton killed the cache build, so a job
  on `torch.compile` (the trainer; lxml through sacrebleu and the source-built sphn turn it on there
  first) gains nothing from the GIL's absence; it still ran ~1% faster on
  3.14 (`h100.sh setup` builds it there); vLLM ships no free-threaded wheels (`asr`, `mt` stay
  3.12; `ingest` and `vieneu` are 3.12 as `box/envs.sh` builds them, not tried on 3.14). 3.14 starts processes by `forkserver`, not `fork`: a child re-imports the
  main module (a script that works at import breaks) and gets its arguments pickled, so a
  DataLoader's dataset is copied into each worker. Name `fork` where that matters (train.py's and
  validate.py's DataLoaders, the GRPO reward pool).
- A rented box shows the host's cores (`nproc` 128) but its container may use only its quota
  (`/sys/fs/cgroup/cpu.max`, 15.36 CPUs on the Illinois H100), and torch (64 threads, 32
  compile workers), ninja and BLAS size themselves by the cores. `setup` ends with
  `h100.sh cpus`, which writes `MAX_JOBS`, `OMP_NUM_THREADS` and `TORCHINDUCTOR_COMPILE_THREADS`
  at the quota into `/etc/environment`, loaded by every ssh session (not a tmux server started
  before it, nor what starts outside a login); rerun it after a container restart. Code that starts several processes splits the quota itself (`training.core.paths.cpu_budget`).
- An env that worked and now fails one CUDA op ("no kernel image is available" on a bool `&`) may
  hold a flipped bit: check its files against their wheels' `RECORD` hashes, and read a bad file
  both through the page cache and with `dd iflag=direct`. On box 62513802 (2026-11-26) one bit of
  the cache env's `libtorch_cuda.so` read 0x30 for 0x31 in RAM only (the disk held 0x31), between
  a 45-min build that ran on it and the next process: copying the `.venv`'s copy of the same wheel
  over it (a new file, so new pages) fixed the build, and a user-space
  pattern test of 96 GiB (`memtest.py` in the box's archive) found no further fault.

## Secrets

- The gitignored `.env` holds `HF_TOKEN` (the huybik account), `HF_TOKEN_AN` (a write token of
  the anquachdev account, which owns the dataset `anquachdev/common-vi-en`), `MDC_API_KEY`, the
  paid Gemini API keys
  `GEMINI_API_KEY_1` and `GEMINI_API_KEY_2` (`GEMINI_API_KEY` is the same key as `_2`) and the
  paid OpenRouter key `OPEN_ROUTER`. The H100 box's `/workspace/.env` (mode 600) holds `OPEN_ROUTER`
  and `HF_TOKEN_AN`. Never
  print, log or commit their values. Export them into a command's environment without echoing
  them.

## Storage

- `/Volumes/data` is the external data drive. `weights/` is a symlink to
  `/Volumes/data/models/hibiki/weights`. That folder holds `config.json`, the upstream PyTorch
  LM `hibiki-pytorch-77f82164@110.safetensors`, the Mimi checkpoint and `mimi-decoder.mlmodelc`,
  the tokenizer, `release/twoway_grpo1400_mlx_q6/`, the shipped student
  `student_dep10/g2000_{bf16,q6}` and `student_heads14_cb16/`. `--model 3b` runs
  `hibiki-zero-3b-q4/`, to be staged there with `convert_mlx.py --bits 4`
  ([mlx-inference](mlx-inference.md#model-directories)).
- The Mac keeps no copy of the EN-VI dataset or its training caches (`en-vi-grounded-v2*`, the
  PhoMT cache): `anquachdev/common-vi-en` and the dataset `huybik/hibiki-zero-vi-full-sft` are the
  copies. The local ones matched them file for file and were deleted on 2026-11-21 to free the drive.
  The dataset and cache scripts still default to `/Volumes/data/datasets/en_vi_speech`
  ([en-vi-speech-dataset](en-vi-speech-dataset.md)), so download what a step reads back there
  first (`hf download anquachdev/common-vi-en --repo-type dataset --local-dir …`), or pass another
  `--root`/`--src`. `/Volumes/data/datasets/` still holds the translation work
  (`en_speech_vi_text`), the noise bank `rirs_noises` and small samples. FLEURS, MultiMed-ST and
  `en-vi-val` are evaluation sets only, built into `data/eval/`
  ([sft-evaluation](sft-evaluation.md#evaluation-sets)).
- Hugging Face downloads (models, the VieNeu and MOSS weights) cache in `/Volumes/data/huggingface`
  (`HF_HOME`).
- The Mac keeps no run checkpoints or evaluation outputs: the pod's validation scores every
  checkpoint on all evaluation sets, as `eval.py` would (user's decision, 2026-11-04). The sets
  themselves are on the Hub ([sft-evaluation](sft-evaluation.md#evaluation-sets)). To score a
  checkpoint on the Mac anyway, put its bf16 copy under
  `/Volumes/data/models/hibiki/runs/<run>/checkpoints/`, never the internal disk (a 3B checkpoint
  is 5.8 GiB in bf16, 11.6 GiB in fp32), and delete it once scored.
- Gitignored local state: `data/` (restored Mimi caches, `data/eval/`), `runs/` (training runs and eval
  outputs), `translations/` and `output/`.

## Git

- `origin` is `github.com/huybik/live-speech` (hibiki-zero-mlx until 2026-12-14; GitHub redirects the old name),
  the only remote: the repository no longer tracks Kyutai's `hibiki-zero` (user, 2026-12-14: "it should not be a
  forked from upstream hibiki anymore"); the README still credits it for the model, paper and weights license.
- The clone is `~/MEGA/Projects/sidequest/research/livespeech` itself, onevoice-ai-challenge beside it in `research/`
  and the Phase 2 proposal and study pages in `research/docs/`. Older records name the clone `hibiki-zero/code` or
  `livespeech/code`.
- Only the `huybik` GitHub account can push to `origin`. Other sessions may leave another
  account active, so push without switching it: `GH_TOKEN=$(gh auth token --user huybik) git -c
  credential.helper= -c credential.helper='!gh auth git-credential' push …`, and run `gh pr` the
  same way under `GH_TOKEN`.
- Commit messages carry no AI attribution and no `Co-Authored-By` lines.
- Merge a PR once its review loop and end-to-end check pass, without asking the user first
  (user, 2026-11-13: "merge dont need my confirmation"). Then clean up its worktrees and
  branches.
