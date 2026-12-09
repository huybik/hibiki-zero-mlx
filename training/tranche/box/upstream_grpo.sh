#!/usr/bin/env bash
# The 3B from upstream's GRPO (upstream-sft.md, docs/upstream_3b_plan/03_grpo_and_eval.md), lined up after its SFT
# (user, 2026-12-05: "line up grpo run after training done"): waits until upstream_stable ends (its log's last line,
# its trainer off the GPU; its sync may still upload), links the run's promoted best into weights/ and starts
# grpo_launch.sh on it, anchored to it at the plan's β 0.02 (no β probe), the toggle's repeat rows in its rollouts.
# Started by restart.sh upstream-grpo; a crashed SFT never prints the line, so this waits on until it does.
set -euo pipefail
cd /workspace/hibiki-zero
R=runs/upstream_stable D=weights/upstream_3b_vi6k_direction
T=hf://datasets/anquachdev/mimi-en-vi-speech-20k H=hf://datasets/huybik/hibiki-zero-vi-full-sft  # Hub folders
until grep -q "^Saved final full-model checkpoint" /workspace/logs/upstream-stable.log \
      && (( $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1) < 2000 )); do
  sleep 60
done
best=$(.venv/bin/python -c 'import json, sys; print(json.load(open(sys.argv[1]))["model"])' $R/best.json)
W=weights/upstream_stable_${best#best_}  # weights/upstream_stable_stepNNNNNN.safetensors
[[ -f $W ]] || ln $R/$best $W
echo "$(date -u '+%F %T') upstream_stable ended; GRPO from its best, $W"
exec bash training/tranche/box/grpo_launch.sh grpo_upstream $W \
  --config-path $D/config.json --teacher-weight $W --teacher-config $D/config.json --kl-coef 0.02 \
  --repeat-cache-dir $H/en-vi-grounded-v2-noisy/train $T/en-vi/vivoice-noisy \
  --eval-batch-size 256 --keep-checkpoints 1
