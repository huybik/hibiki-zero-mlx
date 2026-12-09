#!/usr/bin/env bash
# An HF Jobs container's share of a run ([cloud-sft](../../docs/agent-memory/cloud-sft.md)): on ubuntu:24.04
# with an H200 flavor (driver 595, 23 CPUs, 700 W), the run's commit cloned, h100.sh setup, box.py prepare (every
# input from the Hub) and one box.py segment of HOURS. Started from the Mac with the HF tokens as job secrets:
#
#   hf jobs run --flavor h200 --timeout 30h --secrets-file F --detach ubuntu:24.04 bash -c \
#     "apt-get update -qq && apt-get install -y -qq curl > /dev/null && curl -fsSL \
#      https://raw.githubusercontent.com/huybik/hibiki-zero-mlx/COMMIT/training/cloud/hf_job.sh | bash -s RUN COMMIT HOURS"
set -euo pipefail
run=$1 commit=$2 hours=$3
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
exec .venv/bin/python -m training.cloud.box segment "$run" --hours "$hours"
