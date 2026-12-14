#!/usr/bin/env bash
# GRPO on a two-way model, both directions (user, 2026-11-10), from the box's checkout (no commit
# or tracked edit there while it runs: a resume needs the launch commit at HEAD).
#   grpo_launch.sh RUN START_WEIGHT [ARGS...]   start RUN (START_WEIGHT under weights/: every
#                                               resume reloads it)
#   grpo_launch.sh RUN                          relaunch RUN, which resumes it
# ARGS follow the 3B's sizes and win over them (argparse keeps an option's last value): a phone
# student passes its --config-path, --text-weight 50 and its own profile's sizes (grpo.md); its
# on-policy distillation also --teacher-weight and --reward-coef 0 (on-policy-distillation.md).
# Stop: kill -TERM "$(cat /workspace/logs/grpo.pid)" ALONE and wait for the final sync; a group
# kill (restart.sh style) kills hf_sync, and the newest pair and the logs never reach the Hub.
set -euo pipefail
[[ $# -ge 1 ]] || { echo "usage: $0 RUN [START_WEIGHT [ARGS...]]" >&2; exit 2; }
run=$1
shift
cd /workspace/hibiki-zero
# grpo.pid is how a run is stopped: never overwrite a live launcher's.
if [[ -f /workspace/logs/grpo.pid ]] && kill -0 "$(cat /workspace/logs/grpo.pid)" 2>/dev/null; then
  echo "a GRPO launcher is running (pid $(cat /workspace/logs/grpo.pid))" >&2
  exit 1
fi
read -r q per < /sys/fs/cgroup/cpu.max; if [[ $q == max ]]; then N=$(nproc); else N=$(( q / per )); fi  # the container's quota
export HIBIKI_HF_REPO=huybik/hibiki-zero-vi-full-sft OMP_NUM_THREADS=$N MAX_JOBS=$N TORCHINDUCTOR_COMPILE_THREADS=$N
# The caches are Hub folders, the tranche's (T) and the run repo's (H), fetched as the run goes (training/core/data/fetch.py).
T=hf://datasets/anquachdev/mimi-en-vi-speech-20k H=hf://datasets/huybik/hibiki-zero-vi-full-sft
# Real speech in, voiced speech out, as the 3B's SFT (upstream-sft.md, docs/upstream_3b_plan/03_grpo_and_eval.md §1):
# real Vietnamese (the tranche's giga, pho, vivoice) to English and real English (en_speech, its noisy copy, which keeps
# 40% of its rows clean) to Vietnamese, under the curation, each row timed by its other direction's cache
# (--pair-cache-dir, rows.load_rows); no TTS source. The 3B's H100 profile's sizes (grpo.md); 2,000 updates (the rate
# is constant, so a longer --updates is the same run up to there).
args=()
[[ $# -ge 1 ]] && args=(--cache-dir $T/giga $T/pho $T/vivoice $H/en-vi/en-vi-grounded-v2-noisy/train
                         --pair-cache-dir $H/en-vi-grounded-v2-noisy/train $T/en-vi/vivoice-noisy $T/en-vi/giga $T/en-vi/pho
                         --curation data/curation/curation.parquet
                         --model-weight "$1" --gen-frames 614400 --micro-batch 2 --updates 2000 "${@:2}")
# The rooms' noise bank (grpo.py --bank-dir's default), fetched here once, not inside the run.
.venv/bin/python -c 'from pathlib import Path; from training.core.audio.augment import fetch_bank; print(fetch_bank(Path("data/rirs_noises")))'
echo "$(date -u '+%F %T') $run ${args[*]}" >> /workspace/logs/grpo.log
setsid ./training/launch/h100.sh grpo "$run" "${args[@]}" >> /workspace/logs/grpo.log 2>&1 < /dev/null &
echo $! > /workspace/logs/grpo.pid
echo "grpo pid $(cat /workspace/logs/grpo.pid)"
