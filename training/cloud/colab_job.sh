#!/usr/bin/env bash
# A Colab VM's share of a run ([cloud-sft](../../docs/agent-memory/cloud-sft.md#colab)), launched from the Mac with
# the Colab CLI (`uv tool install google-colab-cli`, signed in as the account whose compute units pay) and the .env's
# HF tokens in the environment: a VM with the first of GPUS (G4, an RTX PRO 6000 with 96 GB, A100: G4,A100 takes
# either) Colab has free, asked for again 2 minutes after each round Colab answers HTTP 503 (none free; the CLI
# itself retries each GPU 3 times first, about 70 s), the tokens copied onto
# it, then hf_job.sh (the clone of COMMIT, h100.sh setup, box.py prepare and one box.py command) run in its kernel,
# a busy kernel keeping the VM up to Colab's 24 h. The job's output comes here and goes to the VM's /root/job.log.
#
# The VM lives as long as this script: it is stopped when the job has ended, and when the script ends any other way
# (an error, a signal: Ctrl-C or a plain kill of its PID; SIGKILL leaves the VM to `colab stop`). A lost connection leaves the job running in the kernel: the script then asks the VM over ssh
# every 5 minutes until the job's end is in its log. It exits with the job's status (box.py segment's 3: the hours ran
# out, its newest pair is on the Hub: launch the next segment).
#
#   training/cloud/colab_job.sh GPUS COMMIT HOURS segment RUN | grpo-profile START [-- ARGS] | validate MODEL...
#
# HOURS is hf_job.sh's TIMEOUT_HOURS, the hours a segment gets with its setup and final sync: at least 2 (hf_job.sh
# keeps 1 h back and its setup takes ~25 min), at most 23, so its final upload is done before Colab's 24 h.
set -euo pipefail
if [[ $# -lt 5 ]] || ! awk -v h="$3" 'BEGIN { exit !(h + 0 >= 2 && h + 0 <= 23) }'; then
  echo "usage: colab_job.sh GPUS COMMIT HOURS segment RUN | grpo-profile START [-- ARGS] | validate MODEL..." \
    "(HOURS in [2, 23])" >&2
  exit 2
fi
gpus=$1 commit=$2
shift 2
: "${HF_TOKEN:?the .env's HF_TOKEN}" "${HF_TOKEN_AN:?the .env's HF_TOKEN_AN}"
for proxy in http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy; do unset "$proxy"; done
session="hz-$(date +%m%d-%H%M%S)"
secrets=$(mktemp)
output=$(mktemp)
asked= allocated=
# The children first (the exec, sleeps), then the VM: asked for and not listed is none; a failed stop is tried
# again, a second signal ignored meanwhile.
release() {
  trap '' INT TERM HUP
  pkill -P $$ 2> /dev/null || true
  rm -f "$secrets" "$output"
  [[ -n $asked ]] || return 0
  local try listing
  for try in 1 2 3; do
    if [[ -z $allocated ]] && listing=$(colab sessions 2> /dev/null) && [[ $listing != *"[$session]"* ]]; then
      return 0
    fi
    colab stop -s "$session" && return 0
    sleep 30
  done
  echo "colab session $session: the stop failed; stop it by hand (colab sessions, then colab stop -s NAME)" >&2
}
trap release EXIT
trap 'exit 143' TERM INT HUP
# Bash runs a trap only after the foreground command ends: what may take long runs in the background, waited on.
pause() {
  sleep "$1" &
  wait $!
}
printf 'HF_TOKEN=%s\nHF_TOKEN_AN=%s\n' "$HF_TOKEN" "$HF_TOKEN_AN" > "$secrets"

# A 503 assigned nothing, so it is asked again; any other failure (a timed-out request may have been assigned a VM,
# which `colab sessions` shows) ends the launcher.
allocate() {
  local gpu reply
  for gpu in ${gpus//,/ }; do
    asked=1
    if reply=$(colab new -s "$session" --gpu "$gpu" 2>&1); then
      allocated=$gpu
      return 0
    fi
    if [[ $reply != *"HTTP 503"* ]]; then
      echo "$reply" >&2
      echo "colab new $gpu failed: see colab sessions for a VM it may have left" >&2
      exit 1
    fi
  done
  return 1
}
until allocate; do
  pause 120
done
echo "colab session $session ($allocated)"
colab upload -s "$session" "$secrets" /root/hf.env
rm -f "$secrets"

# The kernel's own Python settings (PYTHONPATH and the like) stay out of the job's .venv; its PATH and
# LD_LIBRARY_PATH (nvidia-smi, the driver's libcuda) stay in.
command="set -a; . /root/hf.env; set +a; apt-get update -qq && apt-get install -y -qq curl > /dev/null && curl -fsSL \
https://raw.githubusercontent.com/huybik/hibiki-zero-mlx/$commit/training/cloud/hf_job.sh | bash -s $commit $(printf '%q ' "$@")"
colab exec -s "$session" --timeout 0 <<PY | tee "$output" &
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
PY
wait $! || true

# The job's end, from the exec's output, else from the VM: its log's last line, RUNNING while the job's shell is
# there ([b]: not this probe's own), IDLE when neither is.
probe() {
  colab ssh -s "$session" -- bash -c "grep -o '^JOB EXIT -\?[0-9]*' /root/job.log 2>/dev/null | tail -1 | grep . \
    || { pgrep -f '[b]ash -s $commit' > /dev/null && echo RUNNING || echo IDLE; }" 2>/dev/null || true
}
end=$(grep -o "^JOB EXIT -\?[0-9]*" "$output" | tail -1 || true)
idle=0
while [[ -z $end ]]; do
  state=$(probe)
  case $state in
    *"JOB EXIT"*) end=$(grep -o "JOB EXIT -\?[0-9]*" <<< "$state" | tail -1) ;;
    *RUNNING*) idle=0; pause 300 ;;
    *IDLE*)  # asked again once: the job may have ended between the probe's two looks
      if (( ++idle > 1 )); then
        echo "colab session $session: the job is not running and its log has no end; see /root/job.log" >&2
        exit 1
      fi
      pause 10 ;;
    *)  # ssh failed (a busy or stale connection): ask again, unless a listing has it gone (a failed one says nothing)
      if listing=$(colab sessions 2> /dev/null) && [[ $listing != *"[$session]"* ]]; then
        echo "colab session $session is gone" >&2
        exit 1
      fi
      pause 60 ;;
  esac
done
echo "$end"
exit "${end##* }"
