#!/bin/bash
# The curation audio pass on the Mac (docs/agent-memory/curation.md), its arguments curate_audio's (the corpora,
# their --shards), from the checkout it lies in (the main one's .env), paused
# while macOS reports critical memory pressure: SIGSTOP on the pass's process tree at the critical
# level, SIGCONT after 5 min below it. Not at warning: the stopped pass keeps its own memory
# compressed, which alone held the warning and the pass stopped (2026-12-10). A paused pass touches none of its memory, so the
# system compresses or swaps it out for whatever else needs the memory instead of thrashing
# (the pass beside Chrome test sessions swapped 81 GB and hung the Mac, 2026-11-29).
# A pass that fails after measuring a shard is started again 5 min later (a network outage outlasts
# the Hub retries' 31 min); one that fails before measuring any stops the script.
# Stop it with `kill $(cat /Volumes/data/datasets/curation/audio-mac.pid)`.
set -u
cd "$(dirname "$0")/../.."
DATA=/Volumes/data/datasets/curation
LOG=$DATA/audio-mac.log
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export HF_HUB_DISABLE_XET=1
# malloc returns freed memory instead of keeping it resident outside the footprints (~18 GB over
# the pass's processes; docs/agent-memory/curation.md)
export MallocMediumZone=0 MallocLargeCache=0
set -a; . "$(git rev-parse --path-format=absolute --git-common-dir)/../.env"; set +a  # HF_TOKEN_AN; never print it
echo $$ > "$DATA/audio-mac.pid"
tree() { echo "$1"; for c in $(pgrep -P "$1"); do tree "$c"; done; }
job=
trap 'if [ -n "$job" ]; then pids=$(tree $job); kill -CONT $pids 2>/dev/null; kill $pids 2>/dev/null; fi
      echo "=== stopped $(date "+%F %T") ===" >> "$LOG"; exit 1' TERM INT

while true; do
  find "$DATA/measures" -name '*.tmp' -delete
  rm -f "${TMPDIR:-/tmp}"/hub-read-*.part  # downloads a stop cut short (`hub.read_file`)
  echo "=== start $(date '+%F %T') on $(git rev-parse --short HEAD) ===" >> "$LOG"
  from=$(wc -c < "$LOG")
  nice -n 10 caffeinate -i -s /opt/homebrew/Caskroom/miniconda/base/bin/python \
    -m training.finetune.curate_audio --device mps --ane --workers 10 \
    --root "$DATA/measures" --curation "$DATA/curation-40k.parquet" "$@" >> "$LOG" 2>&1 &
  job=$!
  paused=0 calm=0
  while kill -0 $job 2>/dev/null; do
    level=$(sysctl -n kern.memorystatus_vm_pressure_level)  # 1 normal, 2 warning, 4 critical
    if [ "$level" -ge 4 ]; then
      calm=0
      if [ $paused = 0 ]; then kill -STOP $(tree $job) 2>/dev/null; paused=1; echo "[$(date +%T)] paused: memory pressure $level" >> "$LOG"; fi
    else
      calm=$((calm + 1))
      if [ $paused = 1 ] && [ $calm -ge 10 ]; then kill -CONT $(tree $job) 2>/dev/null; paused=0; echo "[$(date +%T)] resumed" >> "$LOG"; fi
    fi
    sleep 30 & wait $!  # a stop is handled at once, not after the sleep
  done
  wait $job
  status=$?
  [ $status = 0 ] && exit 0
  if ! tail -c +$((from + 1)) "$LOG" | grep -q " rows; "; then
    echo "=== failed ($status) before measuring a shard: stopped $(date '+%F %T') ===" >> "$LOG"
    exit $status
  fi
  echo "=== failed ($status) after measuring; starting again in 5 min ===" >> "$LOG"
  sleep 300 & wait $!
done
