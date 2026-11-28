# Full-model SFT on a GPU pod

`training/h100.sh` sets up a pinned environment, checks the pod and runs `training.finetune.train`
or `.grpo` beside `hf_sync`, which backs the run up to the Hub. The launcher's checks and the
resume contract are in [sft-recovery](agent-memory/sft-recovery.md), the trainer and its defaults
in [sft-training](agent-memory/sft-training.md), the caches a run trains on in
[envi-data](agent-memory/envi-data.md) and [teacher-next](agent-memory/teacher-next.md#data).

## Pod requirements

- One Hopper GPU with at least 80 GB (H100 SXM 80 GB, H100 NVL 94 GB, H200 141 GB): the 3B's SFT
  peaks at 75.1 GiB reserved ([sft-speed](agent-memory/sft-speed.md#measurements)). `run` and
  `grpo` size GPU memory, RAM and disk from the run's weights, so a phone student also runs on an
  RTX 5090 ([sft-recovery](agent-memory/sft-recovery.md#launcher)).
- The GPU at its stock power limit (`nvidia-smi -q -d POWER`): an H100 SXM capped at 500 W trained
  1.8x slower than one at 700 W, and some providers cap every SXM they rent out. One `en_speech`
  epoch takes ~10 h on an H200 NVL or a 700 W H100 SXM, ~14 h on an H100 NVL
  ([sft-speed](agent-memory/sft-speed.md#by-gpu)).
- Driver 580 or newer (CUDA 13), 80 GiB of RAM in the container, Bash 5.1+, and 350 GB of disk:
  the environment, weights, caches, packs and evaluation sets took 157 GiB, and a 3B run needs
  130 GiB free on top of what it holds (`run` checks it).

Never commit an HF token, SSH endpoint, or pod-specific path.

## Set up a pod

```bash
cd /workspace && git clone https://github.com/huybik/hibiki-zero-mlx.git hibiki-zero && cd hibiki-zero
export HF_HOME=/workspace/.hf_home HIBIKI_HF_REPO=huybik/hibiki-zero-vi-full-sft
./training/h100.sh setup   # needs uv, a C compiler and cmake (free-threaded 3.14, source builds)
./.venv/bin/hf auth login
./.venv/bin/hf download kyutai/hibiki-zero-3b-pytorch-bf16 config.json \
  "hibiki-pytorch-77f82164@110.safetensors" "mimi-pytorch-e351c8d8@125.safetensors" \
  tokenizer_spm_48k_multi6_2.model --local-dir weights
./training/h100.sh preflight
d() { ./.venv/bin/hf download huybik/hibiki-zero-vi-full-sft --repo-type dataset "$@"; }
d --local-dir data/cache --include "en-vi-grounded-v2/*/shard_*.pt"
d --local-dir data/cache --include "en-vi/en-vi-grounded-v2/*/shard_*.pt"
./.venv/bin/python -m training.finetune.packs \
  data/cache/en-vi-grounded-v2/train data/cache/en-vi-grounded-v2/validation
./.venv/bin/python -m training.finetune.packs --drop-shards \
  data/cache/en-vi/en-vi-grounded-v2/train data/cache/en-vi/en-vi-grounded-v2/validation
d --local-dir data --include "eval/*"
./.venv/bin/python -m training.finetune.eval_sets --sets giga-heldout  # HF_TOKEN with access
```

- Download logged in (anonymous downloads hit HF's rate limit; `hf download` resumes), one
  `--include` a call: given two, `hf` reads the second as a file name.
- The caches above are the `en_speech` cache and its EN→VI pairs. Pack every split before `run`,
  which checks the free disk before the trainer would pack it; `--drop-shards` deletes each shard
  once packed and on the Hub ([sft-training](agent-memory/sft-training.md#trainer)). The noisy split
  (`en-vi-grounded-v2-noisy/train/*`, 73 GB) replaces the clean `train`: both, with their ~70 GB
  packs, fill the disk at the first checkpoints. Building one:
  [training/cache](../training/cache/README.md).
- Training refuses to start without `data/eval/`; `giga-heldout` is built on the pod, kept off that
  public repo by GigaSpeech 2's terms
  ([sft-evaluation](agent-memory/sft-evaluation.md#evaluation-sets)).

## Run

```bash
./training/h100.sh run RUN_NAME \
  --cache-dir data/cache/en-vi-grounded-v2/train \
  --val-cache-dir data/cache/en-vi-grounded-v2/validation \
  --pair-cache-dir data/cache/en-vi/en-vi-grounded-v2/{train,validation}
```

- Arguments after `RUN_NAME` go to `training.finetune.train` (`--help`); `--pair-cache-dir` is the
  other direction's caches of the same rows, read for their text
  ([sft-training](agent-memory/sft-training.md#target-timing)). GRPO is `h100.sh grpo RUN_NAME …`
  ([grpo](agent-memory/grpo.md#running)).
- A new run needs an empty `runs/RUN_NAME/` and an empty `RUN_NAME/` prefix in the public
  `HIBIKI_HF_REPO`. `run RUN_NAME` with no arguments continues it; arguments `train.py` refuses
  need a new name. Ctrl-C or SIGTERM to the launcher stops training and waits for the final sync.
- From another run's model: hard-link it (`ln runs/PREV/model_stepFINAL.safetensors
  weights/PREV_stepFINAL.safetensors`), so pruning the old run keeps it, and pass that as
  `--model-weight` until the run ends (a resume reads it; a new pod downloads it from
  `PREV/checkpoints/`), with a new `--seed`, or the run replays the old one's streams.

## Interruptible pods

A preempted container restarts with its disk intact but nothing running. Its boot script
(`/root/onstart.sh` on Vast) retries `run` every 5 minutes; a finished run exits 0 at once, a
running one's second launcher exits, and the loop also restarts a crashed run or one that failed
three syncs in a row. So start every run through it (`grpo` in place of `run` for GRPO):

```bash
cat >> /root/onstart.sh <<'EOF'
cd /workspace/hibiki-zero && HF_HOME=/workspace/.hf_home HIBIKI_HF_REPO=huybik/hibiki-zero-vi-full-sft \
  nohup bash -c 'until ./training/h100.sh run RUN_NAME; do sleep 300; done' \
  >> /workspace/RUN_NAME.log 2>&1 &
EOF
```

Beside a launcher already running bare, the loop waits for its lock first (`bash -c 'flock
runs/.RUN_NAME.lock true; until …; done'`). To stop for good, remove the line, `pkill -f 'until
./training/h100.sh run RUN_NAME'`, then SIGTERM the launcher. A preemption costs the steps since the
last save (≤1,000), the restart (~30 s of it compilation) and a validation cut off before its log.

## Recover a run on a replacement pod

Check out the run's commit, set up the pod as above, restore the newest complete pair, the
promoted best (`RUN_NAME/best/`, if any) and the logs, and continue:

```bash
run=RUN_NAME
git checkout "$(curl -fsSL "https://huggingface.co/huybik/hibiki-zero-vi-full-sft/resolve/main/$run/run.json" \
  | python3 -c 'import json,sys; print(json.load(sys.stdin)["commit"])')"
# ...setup and caches as above, then:
r="$(mktemp -d /workspace/hibiki-recovery.XXXXXX)" && dir="runs/$run" && mkdir -p "$dir"
./.venv/bin/hf download "$HIBIKI_HF_REPO" \
  "$run/run.json" "$run/metadata/run_config.json" "$run/metadata/train_args.json" \
  "$run/checkpoints/model_stepNNNNNN.safetensors" "$run/checkpoints/trainer_stepNNNNNN.pt" \
  "$run/best/best_stepBBBBBB.safetensors" "$run/best/best_stepBBBBBB.json" --local-dir "$r"
./.venv/bin/hf download "$HIBIKI_HF_REPO" --include "$run/artifacts/*.jsonl" --local-dir "$r"
cp "$r/$run/run.json" "$dir/run_id.json" && cp "$r/$run/best/best_stepBBBBBB.json" "$dir/best.json"
cp "$r/$run/metadata/"*.json "$r/$run/checkpoints/"* "$r/$run/best/"*.safetensors \
  "$r/$run/artifacts/"*.jsonl "$dir/"
find "$r" -depth -delete && ./training/h100.sh run "$run"
```

That continues the same run only, and needs `artifacts/` whenever it exists: without the logs the
resumed step validates again and the final sync replaces the remote logs with the resumed part
([sft-recovery](agent-memory/sft-recovery.md#checkpoints-and-recovery)).

## Move a running run to another pod

1. Wait for a validation's `val step=` lines.
2. SIGTERM the launcher; its final sync uploads the newest pair and the logs.
3. Restore the run on the new pod as above, started through the boot loop
   ([interruptible pods](#interruptible-pods)).

A run continues only on the commit in its `run.json`. For a commit that changes no part of
training (check with `git diff`), set `commit` in `runs/RUN_NAME/run_id.json` to the new HEAD and
upload that file unchanged as `RUN_NAME/run.json` before `run` (`hf_sync` wants them byte-equal).
A new `.venv` (relocatable, built by `setup` in another checkout) goes in only with the run stopped
at a checkpoint: a running job's later imports and compile workers would load the other Python.

## Evaluate a checkpoint

Training translates its `--eval-pairs` at every validation (`runs/RUN_NAME/val_log.jsonl`,
`eval/stepNNNNNN/predictions.csv`). Score a checkpoint on other sets, such as MultiMed `select`,
the non-regression gate ([sft-evaluation](agent-memory/sft-evaluation.md#evaluation-sets)), or
teacher-forced on another cache:

```bash
./.venv/bin/python -m training.finetune.validate --cache-dir data/cache/en-vi-grounded-v2/validation \
  --pair-cache-dir data/cache/en-vi/en-vi-grounded-v2/validation \
  --checkpoint runs/RUN_NAME/best_stepNNNNNN.safetensors
./.venv/bin/python -m training.finetune.eval --pairs data/eval/multimed-vi/select.jsonl --limit 1718 \
  --checkpoint runs/RUN_NAME/best_stepNNNNNN.safetensors --batch-size 64 --stop-on-eos \
  --text-only --seed 42 --out-dir runs/RUN_NAME/multimed_select_stepNNNNNN
```

`eval` generates free-running from each pair file, scores each as its own set, and writes
predictions, BLEU/chrF/WER and a health verdict
([sft-evaluation](agent-memory/sft-evaluation.md#side-tools)).
