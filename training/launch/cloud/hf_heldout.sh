#!/usr/bin/env bash
# An HF Jobs container builds a source's held-out validation cache, the runs' teacher-forced VI→EN validation
# ([tranche-cache](../../../docs/agent-memory/tranche-cache.md#the-validation-cache)): on ubuntu:24.04 with the
# rtx-pro-6000 flavor (Blackwell, as the tranche box's 5090 its envs and kernels were made on), the commit cloned,
# the tranche box's vieneu, asr and cache envs, the held-out shards voiced under the ASR check
# (`voice.py run SOURCE --heldout`), then their validation rows built both ways
# (`cache.py build SOURCE --heldout --direction both`) into the cache repo's SOURCE-heldout folders.
# data/eval/SOURCE-heldout/validation.jsonl must be in the restricted repo first (training.tranche.eval_sets).
# Started from the Mac with the HF tokens as job secrets:
#
#   hf jobs run --flavor rtx-pro-6000 --timeout 3h --secrets-file F --detach ubuntu:24.04 bash -c \
#     "apt-get update -qq && apt-get install -y -qq curl > /dev/null && curl -fsSL \
#      https://raw.githubusercontent.com/huybik/live-speech/COMMIT/training/launch/cloud/hf_heldout.sh | bash -s COMMIT giga"
set -euo pipefail
if [[ $# -ne 2 ]]; then
  echo "usage: hf_heldout.sh COMMIT SOURCE" >&2
  exit 2
fi
commit=$1 source=$2
# What the job needs of the container, checked before the envs' paid half hour: both tokens (the reads, the pushes),
# MPS, which the ASR server and the voicer share the GPU through, the CPU quota restart.sh's pools follow, and room in
# /dev/shm for the cache build's decoded clips (training/cache/build.py, a window of rows ahead of the GPU).
: "${HF_TOKEN:?}" "${HF_TOKEN_AN:?}"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
for tool in nvidia-cuda-mps-control nvidia-cuda-mps-server; do
  command -v $tool > /dev/null || { echo "no $tool in the container" >&2; exit 1; }
done
[[ -r /sys/fs/cgroup/cpu.max ]] || { echo "no /sys/fs/cgroup/cpu.max in the container" >&2; exit 1; }
df -h /dev/shm | tail -1
(( $(df -k --output=size /dev/shm | tail -1) >= 4 * 1024 * 1024 )) || { echo "/dev/shm under 4 GiB" >&2; exit 1; }
export DEBIAN_FRONTEND=noninteractive HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONUNBUFFERED=1 HF_HUB_DISABLE_XET=1
export HF_HOME=/workspace/.hf_home  # restart.sh's ASR_SNAP
apt-get update -qq
apt-get install -y -qq git curl ca-certificates build-essential cmake pkg-config procps > /dev/null
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
mkdir -p /workspace
git clone -q --filter=blob:none https://github.com/huybik/live-speech /workspace/hibiki-zero
cd /workspace/hibiki-zero
git checkout -q "$commit"
(umask 077; printf 'HF_TOKEN_AN=%s\n' "$HF_TOKEN_AN" > /workspace/.env)  # restart.sh's: the stages push with it
cp training/launch/box/*.sh /workspace/
/workspace/envs.sh vieneu asr cache
# The cache build's weights (paths.py) and the evaluation sentences its gate reads (filters.EVAL_SETS), then the rows.
/workspace/envs/cache/bin/python - "$source" <<'EOF'
import sys
from huggingface_hub import hf_hub_download

from training.launch.cloud.box import RESTRICTED_REPO, RUN_REPO, UPSTREAM, VI6K
from training.core.paths import REPO_ROOT
from training.core.data.filters import EVAL_SETS
from training.core.data.repo import SOURCES

source = sys.argv[1]
for name in ("config.json", "mimi-pytorch-e351c8d8@125.safetensors", "tokenizer_spm_48k_multi6_2.model"):
    hf_hub_download(UPSTREAM, name, local_dir=REPO_ROOT / "weights")
hf_hub_download(RUN_REPO, f"weights/{VI6K[0]}", local_dir=REPO_ROOT)
for name in EVAL_SETS[SOURCES[source].lang]:
    hf_hub_download(RUN_REPO, f"eval/{name}.jsonl", repo_type="dataset", local_dir=REPO_ROOT / "data")
print(hf_hub_download(RESTRICTED_REPO, f"eval/{source}-heldout/validation.jsonl", repo_type="dataset",
                      local_dir=REPO_ROOT / "data"))
EOF
/workspace/restart.sh asr
trap 'tail -50 /workspace/logs/asr.log' ERR  # the ASR server's log ends with the container
for _ in $(seq 120); do
  curl -sf localhost:8100/v1/models > /dev/null && break
  kill -0 -- -"$(cat /workspace/logs/asr.pid)" 2>/dev/null || { tail -50 /workspace/logs/asr.log; exit 1; }
  sleep 10
done
curl -sf localhost:8100/v1/models > /dev/null || { tail -50 /workspace/logs/asr.log; exit 1; }
echo "asr up"
/workspace/envs/vieneu/bin/python -m training.tranche.voice run "$source" --heldout
/workspace/envs/cache/bin/python -m training.cache.tranche build "$source" --heldout --direction both
