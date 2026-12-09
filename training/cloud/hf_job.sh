#!/usr/bin/env bash
# An HF Jobs container's share of a run ([cloud-sft](../../docs/agent-memory/cloud-sft.md)): on ubuntu:24.04
# with an H200 flavor (driver 595, 23 CPUs, 700 W), the run's commit cloned, h100.sh setup, box.py prepare (every
# input from the Hub) and one box.py segment, to an hour before the job's TIMEOUT (hours, its --timeout): the setup's
# time comes off it, and the hour holds the restore and the final sync, which a timeout's kill would cut short. Started
# from the Mac with the HF tokens as job secrets:
#
#   hf jobs run --flavor h200 --timeout 30h --secrets-file F --detach ubuntu:24.04 bash -c \
#     "apt-get update -qq && apt-get install -y -qq curl > /dev/null && curl -fsSL \
#      https://raw.githubusercontent.com/huybik/hibiki-zero-mlx/COMMIT/training/cloud/hf_job.sh | bash -s RUN COMMIT 30"
set -euo pipefail
run=$1 commit=$2 timeout_hours=$3
started=$(date +%s)
export DEBIAN_FRONTEND=noninteractive HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONUNBUFFERED=1
apt-get update -qq
apt-get install -y -qq git curl ca-certificates build-essential cmake pkg-config procps > /dev/null
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
git clone -q --filter=blob:none https://github.com/huybik/hibiki-zero-mlx /workspace/hibiki-zero
cd /workspace/hibiki-zero
git checkout -q "$commit"
bash training/h100.sh setup
set -a; . /etc/environment; set +a  # cpus: the container's CPU quota
.venv/bin/python -m training.cloud.box prepare
hours=$(.venv/bin/python -c 'import sys, time; print(f"{float(sys.argv[1]) - 1 - (time.time() - float(sys.argv[2])) / 3600:.2f}")' \
  "$timeout_hours" "$started")
exec .venv/bin/python -m training.cloud.box segment "$run" --hours "$hours"
