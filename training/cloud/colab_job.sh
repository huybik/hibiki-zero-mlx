#!/usr/bin/env bash
# A Colab VM's share of a run ([cloud-sft](../../docs/agent-memory/cloud-sft.md#colab)), launched from the Mac with
# the Colab CLI (`uv tool install google-colab-cli`, signed in as the account whose compute units pay) and the .env's
# HF tokens in the environment: a VM with the first of GPUS (G4, an RTX PRO 6000 with 96 GB, A100: G4,A100 takes
# either) Colab has free, asked for every 2 minutes until one is (both answer HTTP 503 when none is), the tokens
# copied onto it, then hf_job.sh (the clone of COMMIT, h100.sh setup, box.py prepare and one box.py command) run in
# its kernel, a busy kernel keeping the VM up to Colab's 24 h. The job's output comes here and goes to the VM's
# /root/job.log; the VM is released when the job has ended. A lost connection leaves the job running (the kernel
# goes on): the VM is then kept, its session named, to be followed (`colab ssh -s SESSION -- tail /root/job.log`)
# and stopped (`colab stop -s SESSION`) by hand.
#
#   training/cloud/colab_job.sh GPUS COMMIT HOURS segment RUN | grpo-profile START [-- ARGS] | validate MODEL...
#
# HOURS is hf_job.sh's TIMEOUT_HOURS, the hours a segment gets with its setup and final sync: 23 at most.
set -euo pipefail
if [[ $# -lt 5 ]]; then
  echo "usage: colab_job.sh GPUS COMMIT HOURS segment RUN | grpo-profile START [-- ARGS] | validate MODEL..." >&2
  exit 2
fi
gpus=$1 commit=$2
shift 2
: "${HF_TOKEN:?the .env's HF_TOKEN}" "${HF_TOKEN_AN:?the .env's HF_TOKEN_AN}"
session="hz-$(date +%m%d-%H%M%S)"
secrets=$(mktemp)
trap 'rm -f "$secrets"' EXIT
printf 'HF_TOKEN=%s\nHF_TOKEN_AN=%s\n' "$HF_TOKEN" "$HF_TOKEN_AN" > "$secrets"
for proxy in http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy; do unset "$proxy"; done
# One request a try (the CLI's own retries take minutes on a 503); G4 has no high-RAM shape (HTTP 400).
until for gpu in ${gpus//,/ }; do COLAB_CLI_ASSIGN_RETRIES=0 colab new -s "$session" --gpu "$gpu" && break; done; do
  sleep 120
done
echo "colab session $session ($gpu)"
colab upload -s "$session" "$secrets" /root/hf.env
rm -f "$secrets"

# The kernel's own Python settings (PYTHONPATH and the like) stay out of the job's .venv; its PATH and
# LD_LIBRARY_PATH (nvidia-smi, the driver's libcuda) stay in.
command="set -a; . /root/hf.env; set +a; apt-get update -qq && apt-get install -y -qq curl > /dev/null && curl -fsSL \
https://raw.githubusercontent.com/huybik/hibiki-zero-mlx/$commit/training/cloud/hf_job.sh | bash -s $commit $(printf '%q ' "$@")"
status=0
colab exec -s "$session" --timeout 0 <<PY || status=$?
import os, subprocess, sys
env = {key: value for key, value in os.environ.items()
       if not key.startswith(("PYTHON", "VIRTUAL_ENV", "MPLBACKEND", "PIP_", "UV_"))}
job = subprocess.Popen(["bash", "-c", $(printf '%s' "$command" | python3 -c 'import json, sys; print(json.dumps(sys.stdin.read()))')],
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
with open("/root/job.log", "ab") as log:
    for line in job.stdout:
        log.write(line)
        log.flush()
        sys.stdout.write(line.decode(errors="replace"))
        sys.stdout.flush()
    end = f"JOB EXIT {job.wait()}\\n"
    log.write(end.encode())
print(end, end="", flush=True)
if job.returncode not in (0, 3):  # 3: a segment's hours ran out with its newest pair on the Hub (box.py STOPPED)
    raise RuntimeError(f"the job exited {job.returncode}")
PY
if colab ssh -s "$session" -- grep -q "^JOB EXIT" /root/job.log 2>/dev/null \
    || colab ssh -s "$session" -- bash -c '! pgrep -f "[b]ash -s '"$commit"'" > /dev/null'; then  # [b]: not this shell
  colab stop -s "$session"
else
  echo "colab session $session: the job still runs (the connection was lost); follow and stop it by hand" >&2
  exit 1
fi
exit "$status"
