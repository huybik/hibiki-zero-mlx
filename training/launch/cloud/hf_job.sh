#!/usr/bin/env bash
# An HF Jobs container's share of the 3B's training ([cloud-sft](../../../docs/agent-memory/cloud-sft.md)): on
# ubuntu:24.04 with an H200 flavor (driver 595, 23 CPUs, 700 W), the commit cloned, h100.sh setup, box.py prepare
# (every input from the Hub), then one box.py command:
#   segment RUN          a run to an hour before the job's TIMEOUT (hours, its --timeout): the setup's time comes off
#                        it, and the hour holds the restore, the final sync and a decay's average, which a timeout's
#                        kill would cut short
#   grpo-profile START   GRPO's stages profiled from START (box.py grpo-profile), its line in the job's log
#   validate MODEL...    recovery-repo models' teacher-forced losses on the runs' validation caches (box.py validate)
#   test MODEL... --name NAME  the ship gates' test sets on recovery-repo models (box.py test)
# Started from the Mac with the HF tokens as job secrets:
#
#   hf jobs run --flavor h200 --timeout 30h --secrets-file F --detach ubuntu:24.04 bash -c \
#     "apt-get update -qq && apt-get install -y -qq curl > /dev/null && curl -fsSL \
#      https://raw.githubusercontent.com/huybik/live-speech/COMMIT/training/launch/cloud/hf_job.sh | bash -s COMMIT 30 segment RUN"
set -euo pipefail
if [[ $# -lt 4 || ( $3 != segment && $3 != grpo-profile && $3 != validate && $3 != test )
      || ( $3 == test && ( $# -lt 6 || " $* " != *" --name "* || ${!#} == --name ) ) ]]; then  # before the setup's paid half hour
  echo "usage: hf_job.sh COMMIT TIMEOUT_HOURS segment RUN | grpo-profile START [-- ARGS] | validate MODEL..." \
    "| test MODEL... --name NAME" >&2
  exit 2
fi
commit=$1 timeout_hours=$2
shift 2
started=$(date +%s)
export DEBIAN_FRONTEND=noninteractive HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONUNBUFFERED=1
apt-get update -qq
apt-get install -y -qq git curl ca-certificates build-essential cmake pkg-config procps > /dev/null
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
git clone -q --filter=blob:none https://github.com/huybik/live-speech /workspace/hibiki-zero
cd /workspace/hibiki-zero
git checkout -q "$commit"
bash training/launch/h100.sh setup
# cpus' thread counts, the container's CPU quota; not the file's PATH, which on Colab lacks /opt/bin's nvidia-smi
eval "$(grep -E '^(MAX_JOBS|OMP_NUM_THREADS|TORCHINDUCTOR_COMPILE_THREADS)=' /etc/environment | sed 's/^/export /')"
.venv/bin/python -m training.launch.cloud.box prepare
if [[ $1 == segment ]]; then
  hours=$(.venv/bin/python -c 'import sys, time; print(f"{float(sys.argv[1]) - 1 - (time.time() - float(sys.argv[2])) / 3600:.2f}")' \
    "$timeout_hours" "$started")
  exec .venv/bin/python -m training.launch.cloud.box segment "$2" --hours "$hours"
fi
exec .venv/bin/python -m training.launch.cloud.box "$@"
