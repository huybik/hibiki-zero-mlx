#!/usr/bin/env bash
# A Colab VM's share of a run ([cloud-sft](../../../docs/agent-memory/cloud-sft.md#colab)), launched from the Mac with
# the Colab CLI (`uv tool install google-colab-cli`, signed in as the account whose compute units pay) and the .env's
# HF tokens in the environment: a VM with the first of GPUS (G4, an RTX PRO 6000 with 96 GB, A100: G4,A100 takes
# either) Colab has free, asked for again 2 minutes after each round Colab answers HTTP 503 (none free; the CLI
# itself retries each GPU 3 times first, about 70 s), the tokens copied onto it, then hf_job.sh (the clone of COMMIT,
# h100.sh setup, box.py prepare and one box.py command) run in its kernel, a busy kernel keeping the VM up to Colab's
# 24 h. The job's output comes here and goes to the VM's /root/job.log.
#
# The VM lives as long as this script: it is stopped when the job has ended, and when the script ends any other way
# (an error, a signal: Ctrl-C, a closed terminal, a plain kill of its PID, its output's reader gone; SIGKILL leaves
# the VM to `colab stop`), the job's last half hour past HOURS included (stopping the VM is what ends all of a
# segment's processes: h100.sh runs in a session of its own). A stop that fails is in
# ~/.config/colab-cli/colab_job.log. A lost connection leaves the job running in the kernel: the script then asks the
# VM over ssh every 5 minutes until the job's end is in its log. It exits with the job's status (box.py segment's 3:
# the hours ran out, its newest pair is on the Hub: launch the next segment; curl's 22: COMMIT is not on GitHub; a job
# killed by signal N: 256 - N).
#
#   training/launch/cloud/colab_job.sh GPUS COMMIT HOURS segment RUN | grpo-profile START [-- ARGS] | validate MODEL...
#     | test MODEL... --name NAME
#
# HOURS is hf_job.sh's TIMEOUT_HOURS, the hours a segment gets with its setup and final sync: at least 2 (hf_job.sh
# keeps 1 h back and its setup takes ~25 min), at most 23, so its final upload is done before Colab's 24 h.
set -euo pipefail
if [[ $# -lt 5 ]] || ! awk -v h="$3" 'BEGIN { exit !(h + 0 >= 2 && h + 0 <= 23) }'; then
  echo "usage: colab_job.sh GPUS COMMIT HOURS segment RUN | grpo-profile START [-- ARGS] | validate MODEL..." \
    "| test MODEL... --name NAME" \
    "(HOURS in [2, 23])" >&2
  exit 2
fi
gpus=$1 commit=$2
limit=$(awk -v h="$3" 'BEGIN { printf "%d", h * 3600 }')
shift 2
: "${HF_TOKEN:?the .env's HF_TOKEN}" "${HF_TOKEN_AN:?the .env's HF_TOKEN_AN}"
for proxy in http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy; do unset "$proxy"; done
session="hz-$(date +%m%d-%H%M%S)-$$"
secrets=$(mktemp)
output=$(mktemp)
asked= allocated= endpoint=

# Whether Colab lists the VM, by its endpoint once known (the CLI's name for it may be dropped on an error): 0 it
# does, 1 a listing without it, 2 no listing.
listed() {
  local listing
  listing=$(timeout 60 colab sessions < /dev/null 2> /dev/null) || return 2
  [[ $listing == *"${endpoint:-[$session]}"* ]]
}

# The children first (the exec, sleeps), then the VM, unless a listing has none; a failed stop is tried again, a
# second signal ignored meanwhile. Each colab call's output goes nowhere: with the terminal or this script's reader
# gone, the CLI's first print would fail before the stop.
release() {
  trap '' INT TERM HUP PIPE
  local children
  children=$(pgrep -P $$ || true)
  [[ -z $children ]] || kill $children 2> /dev/null || true
  rm -f "$secrets" "$output"
  [[ -n $asked ]] || return 0
  local try state warning
  for try in 1 2 3; do
    state=0
    listed || state=$?
    ((state == 1)) && return 0
    timeout 120 colab stop -s "${endpoint:-$session}" < /dev/null > /dev/null 2>&1 && return 0
    sleep 30
  done
  warning="$(date '+%F %T') colab session $session (${endpoint:-its endpoint unknown}): the stop failed; stop it by hand (colab sessions, then colab stop -s NAME or ENDPOINT)"
  echo "$warning" >> ~/.config/colab-cli/colab_job.log
  echo "$warning" >&2 2> /dev/null || true
}
trap release EXIT
# PIPE: an untrapped SIGPIPE (a write after the output's reader is gone) ends bash without its EXIT trap; ignored
# first in the trap, or bash's own write error on the same pipe ends it there
trap 'trap "" PIPE; exit 143' TERM INT HUP PIPE
# Bash runs a trap only after the foreground command ends: the exec and the sleeps run in the background, waited on;
# every other colab call is bounded by its own timeouts or `timeout`.
pause() {
  sleep "$1" &
  wait $!
}
printf 'HF_TOKEN=%s\nHF_TOKEN_AN=%s\n' "$HF_TOKEN" "$HF_TOKEN_AN" > "$secrets"

# A 503 assigned nothing, so it is asked again; any other failure (a timed-out request may have been assigned a VM,
# which `colab sessions` shows as [?]) ends the launcher.
allocate() {
  local gpu reply
  for gpu in ${gpus//,/ }; do
    asked=1
    # deaf to the signals a terminal or `kill %1` sends the whole group: one in mid-request would leave a VM assigned
    # and not yet named
    if reply=$( (trap '' INT HUP TERM; exec colab new -s "$session" --gpu "$gpu" < /dev/null) 2>&1); then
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
# from the CLI's own record of the session, written by `colab new`
endpoint=$(python3 -c 'import json, os, sys
print(json.load(open(os.path.expanduser("~/.config/colab-cli/sessions.json")))[sys.argv[1]]["endpoint"])' "$session" \
  2> /dev/null || true)
echo "colab session $session ($allocated, ${endpoint:-its endpoint unknown})"
colab upload -s "$session" "$secrets" /root/hf.env < /dev/null
rm -f "$secrets"

# The kernel's own Python settings (PYTHONPATH and the like) stay out of the job's .venv; its PATH and
# LD_LIBRARY_PATH (nvidia-smi, the driver's libcuda) stay in. pipefail: a COMMIT not on GitHub fails the curl.
command="set -o pipefail; set -a; . /root/hf.env; set +a; apt-get update -qq && apt-get install -y -qq curl > /dev/null \
&& curl -fsSL https://raw.githubusercontent.com/huybik/live-speech/$commit/training/launch/cloud/hf_job.sh \
| bash -s $commit $(printf '%q ' "$@")"
SECONDS=0
colab exec -s "$session" --timeout 0 2>&1 <<PY | tee "$output" &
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
    end = f"\\nJOB EXIT {job.wait()}\\n"  # on a line of its own after output with no final newline
    log.write(end.encode())
print(end, end="", flush=True)
PY
overdue() {
  if ((SECONDS > limit + 1800)); then
    echo "colab session $session: no end of the job $((SECONDS / 60)) min on; see /root/job.log" >&2
    exit 1
  fi
}
# The exec's and tee's end (the script's one running job: no pause runs here), checked against the deadline: `wait` would
# wait for a silent exec past it, and tee alone ends with a gone reader before the exec does. A lost connection ends
# the wait too: the CLI prints it and may hang there, even before the job starts (2026-12-12: an A100 idle 3 h), so
# the job's end is asked of the VM, which says too whether the job ever started.
while [[ -n $(jobs -rp) ]] && ! grep -q "Connection was lost" "$output"; do
  overdue
  pause 10
done

# The job's end, from the exec's output, else from the VM: its log's last line, RUNNING while the job's shell is
# there ([b]: not this probe's own), IDLE when neither is.
probe() {
  timeout 120 colab ssh -s "$session" -- bash -c "grep -o '^JOB EXIT -\?[0-9]*' /root/job.log 2>/dev/null | tail -1 \
    | grep . || { pgrep -f '[b]ash -s $commit' > /dev/null && echo RUNNING || echo IDLE; }" < /dev/null 2> /dev/null \
    || true
}
end=$(grep -o "^JOB EXIT -\?[0-9]*" "$output" | tail -1 || true)
idle=0
while [[ -z $end ]]; do
  overdue
  state=$(probe)
  case $state in
    *"JOB EXIT"*) end=$(grep -o "JOB EXIT -\?[0-9]*" <<< "$state" | tail -1) ;;
    *RUNNING*) idle=0; pause 300 ;;
    *IDLE*)  # asked again once: the job may have ended between the probe's two looks
      if ((++idle > 1)); then
        echo "colab session $session: the job is not running and its log has no end; see /root/job.log" >&2
        exit 1
      fi
      pause 10 ;;
    *)  # ssh failed (a busy or stale connection): ask again, unless a listing has it gone (a failed one says nothing)
      state=0
      listed || state=$?
      if ((state == 1)); then
        echo "colab session $session is gone" >&2
        exit 1
      fi
      pause 60 ;;
  esac
done
trap '' PIPE  # the job's status, not 143, when the output's reader is gone
echo "$end" || true
exit "${end##* }"
