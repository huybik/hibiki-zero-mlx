"""A cloud container's side of the 3B's SFT, the same on Modal (`modal_app.py`) and HF Jobs (`hf_job.sh`), run from
the repo root with `h100.sh install`'s .venv ([cloud-sft](../../../docs/agent-memory/cloud-sft.md)):

  python -m training.launch.cloud.box prepare                 # weights, the start pair, curation, eval sets, noise bank
  python -m training.launch.cloud.box bench [--steps N] [--warm N] [--profile N] [-- TRAINER ARGS]
  python -m training.launch.cloud.box segment RUN --hours H   # restore RUN from the Hub, run it for H hours, stop it
  python -m training.launch.cloud.box grpo-profile START [-- PROFILE ARGS]  # GRPO's stages from START, anchored to it
  python -m training.launch.cloud.box grpo-bench RUN [--profile] [-- GRPO ARGS]  # GRPO_RUNS[RUN] for two windows
  python -m training.launch.cloud.box score MODEL... --out DIR --seed N  # recovery-repo models scored as a run validates
  python -m training.launch.cloud.box validate MODEL...       # their teacher-forced losses on the runs' validation caches

`prepare` fetches what a run reads into weights/ and data/ (a step already done is skipped): upstream's files,
the vi6k tokenizer and its init map from the recovery repo's weights/, the toggle's start built from them as
`restart.sh` builds it, the 108,000 pair of `upstream_stable` (the bench's start), the curations and the evaluation
sets from the cache repo (`giga-heldout/short` from the restricted one), and the noise bank; it fails when a set
EVALS names is missing after that.

`bench` trains `upstream_stable`'s command from that pair (its AdamW moments too) at its constant 3e-6 and
8,192-frame updates, stops after `--steps` updates and prints one JSON line: real stream frames a second over the
updates after `--warm`, their loss and gradient norm (the same batches every time: the plan is seeded), and
`nvidia-smi` every 0.5 s. With `--profile N`, N updates after `--steps` run under torch.profiler and the line holds
their kernels.

`segment` is one provider's share of a run: the run's pair, best and logs from its recovery prefix when the Hub has
them and the run dir does not (docs/finetune.md's replacement pod), then `h100.sh run RUN`, or `h100.sh grpo RUN` for
a GRPO run (a fresh run takes RUNS[RUN]'s or GRPO_RUNS[RUN]'s arguments, and what they start it from is fetched
first), SIGTERM after `--hours` (the launcher's final sync uploads the newest pair). A decay branch that ends there
is averaged (`average`). Exit 0 when the run ended by itself, 3 when the hours ran out and the newest pair is on the
Hub, 1 when it is not, else the launcher's status.

`validate` runs `validate.py` on recovery-repo models over VALIDATION's caches as a run validates them (its batch
frames and batch count, the toggle's config, bf16 as `--bf16-adamw` trains), a `VALIDATE` JSON line a model and
cache: a run started before a validation cache changed is read on the new one this way.

`grpo-profile` runs `grpo_profile.py` on GRPO's data (`GRPO_DATA`'s caches) from an SFT checkpoint, anchored to it as
the run will be, with `nvidia-smi` sampled beside it, and prints its profile.json on one `PROFILE` line.

`grpo-bench` runs a GRPO run's own command (`GRPO_RUNS`) for two windows from its start, with no Hub sync, and prints
one `GRPO_BENCH` JSON line: the second window's seconds an update plus an evaluation's share of the run's, the window's
stages, `nvidia-smi`'s peak and means, and every update's and evaluation's log for the checks
([grpo-speed](../../../docs/agent-memory/grpo-speed.md#the-bench)).

`test` scores recovery-repo models for the ship gates (03_grpo_and_eval.md section 3): `eval.py` with `--laal` at
seed 43 on TESTS, each model under its run's own config; each one's metrics and predictions go on the recovery repo
under tests/NAME/ as it ends (predictions on the restricted repo), a `TEST` JSON line each, for the paired bootstrap
that compares them.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Iterable
from pathlib import Path

from training.core.paths import REPO_ROOT

RUN_REPO = "huybik/hibiki-zero-vi-full-sft"  # HIBIKI_HF_REPO, and the dataset of caches, curations, eval sets
RESTRICTED_REPO = "huybik/hibiki-zero-vi-real-restricted"  # private: GigaSpeech 2's terms keep its audio off RUN_REPO
UPSTREAM = "kyutai/hibiki-zero-3b-pytorch-bf16"
UPSTREAM_FILES = ("config.json", "hibiki-pytorch-77f82164@110.safetensors", "mimi-pytorch-e351c8d8@125.safetensors",
                  "tokenizer_spm_48k_multi6_2.model")
VI6K = ("tokenizer_spm_48k_multi6_2_vi6k.model", "tokenizer_spm_48k_multi6_2_vi6k_init.json")
PYTHON = sys.executable
STOPPED = 3  # segment's exit when its hours ran out

T, H, E = "hf://datasets/anquachdev/mimi-en-vi-speech-20k", f"hf://datasets/{RUN_REPO}", "data/eval"
TOGGLE_CONFIG = "weights/upstream_3b_vi6k_direction/config.json"  # the direction toggle's start (box.py prepare)
# What SFT and GRPO share: the toggle's model, rooms in half the streams, and the validation sets: FLEURS dev each way
# (the first of a direction selects the checkpoint, and gives its repeat set) and the short turns (1-5 s, short-turns.md).
# The 9 others (MultiMed, CV and Libriheavy, clean and noisy: 3,158 rows) are no longer validated: the epoch's 4,664
# rows took ~5 min (user, 2026-12-11: "only keep the essentials so that validation runs 4x faster"; sft-evaluation.md).
SHARED = ["--config-path", TOGGLE_CONFIG, "--room-share", "0.5"]
EVALS = [
    "--eval-pairs", *(f"{E}/{name}.jsonl" for name in (
        "fleurs-vi/dev", "fleurs-en/dev", "giga-heldout/short", "yodas-en/short")),
    "--eval-batch-size", "256", "--keep-checkpoints", "1",
]
# The teacher-forced validation, a cache each way in the training rows' own form, real speech in and VieNeu out
# (tranche-cache.md#the-validation-cache): VI→EN on GigaSpeech 2's held-out archives, EN→VI on the EN-VI dataset's
# validation split; each one's pair (the other direction's rows, which time its targets) only as a pair.
VALIDATION = [
    "--val-cache-dir", f"{T}/giga-heldout", f"{H}/en-vi/en-vi-grounded-v2/validation",
    "--pair-cache-dir", f"{T}/en-vi/giga-heldout", f"{H}/en-vi-grounded-v2/validation",
    "--val-batches", "64",  # a fixed sample of each cache's batches: its loss moves in the third decimal
]
# The ship gates' sets (03_grpo_and_eval.md section 3): FLEURS dev each way first (their repeat sets are the toggle's
# gate), the 11 two-way test sets grpo1400's 45.48 is the mean of (7,015 rows; bootstrap.py's TEST_SETS), the noisy
# EN->VI sets and the short turns.
TESTS = [f"{E}/{name}.jsonl" for name in (
    "fleurs-vi/dev", "fleurs-en/dev", "fleurs-vi/test", "fleurs-en/test", "multimed-vi/select", "multimed-vi/final",
    "giga-heldout/test", *(f"{kind}/{corpus}" for kind in ("en-vi-val", "en-vi-val-noisy", "en-vi-val-en",
                                                           "en-vi-val-en-noisy") for corpus in ("cv27", "libriheavy")),
    "giga-heldout/short", "yodas-en/short")]
TEST_SEED = "43"  # the test sets' seed since grpo1400's (grpo.md#running)
COMMON = SHARED + VALIDATION + EVALS + ["--bf16-adamw", "--batch-frames", "8192", "--lr", "3e-6", "--schedule", "constant"]
# restart.sh upstream-stable's data, the bench's.
UPSTREAM_STABLE = [
    "--cache-dir", f"{T}/giga", f"{T}/pho", f"{T}/vivoice", f"{H}/en-vi/en-vi-grounded-v2-noisy/train",
    "--pair-cache-dir", f"{H}/en-vi-grounded-v2-noisy/train", f"{T}/en-vi/vivoice-noisy", f"{T}/en-vi/giga",
    f"{T}/en-vi/pho",
    "--repeat-cache-dir", f"{H}/en-vi-grounded-v2-noisy/train", f"{T}/en-vi/vivoice-noisy",
    "--curation", "data/curation/curation.parquet", *COMMON, "--seed", "53",
]
BENCH_LOG_EVERY = 10  # the bench's timing starts where the update logged at --warm ended
AVERAGED = 5  # a decay branch's last pairs, averaged when it ends (02_sft_recipe.md step 3)
# A third of the streams one sentence and the source's end, as an app's turn (short-turns.md): the decay and GRPO.
SHORT_TURNS = ["--single-row-share", "0.3"]


def from_pair(run: str, step: int) -> list[str]:
    """A fresh run's start from `run`'s pair at `step`, its model and AdamW moments, under weights/ at their path in
    the recovery repo (`fetch_start` brings them)."""
    return ["--model-weight", f"weights/{run}/checkpoints/model_step{step:06d}.safetensors",
            "--optimizer-state", f"weights/{run}/checkpoints/trainer_step{step:06d}.pt"]


FROM_START = from_pair("upstream_stable", 108000)  # the bench's start, and the 40k continuation's
BENCH = UPSTREAM_STABLE + FROM_START + [
    "--warmup-fraction", "0", "--max-steps", "100000", "--val-every", "0", "--save-every", "0", "--log-every",
    str(BENCH_LOG_EVERY)]
# The 40k caches beside the curated first data (upstream-sft.md#decision): real speech in, each row timed by its pair.
CACHES_40K = [
    "--cache-dir", f"{T}/giga", f"{T}/pho", f"{T}/vivoice", f"{H}/en-vi/en-vi-grounded-v2-noisy/train",
    f"{T}/yodas", f"{T}/yodas_more", f"{T}/yodas2", f"{T}/vietspeech", f"{T}/en-vi/yodas_en",
    "--pair-cache-dir", f"{H}/en-vi-grounded-v2-noisy/train", f"{T}/en-vi/vivoice-noisy", f"{T}/en-vi/giga",
    f"{T}/en-vi/pho", f"{T}/en-vi/yodas", f"{T}/en-vi/yodas_more", f"{T}/en-vi/yodas2", f"{T}/en-vi/vietspeech",
    f"{T}/yodas_en",
]
DATA_40K = CACHES_40K + ["--curation", "data/curation/curation-40k.parquet"]  # the plan's Tier 1
# The first data's repeat folders: English from Common Voice and Libriheavy, Vietnamese from vivoice (333 h).
REPEAT_FIRST = ["--repeat-cache-dir", f"{H}/en-vi-grounded-v2-noisy/train", f"{T}/en-vi/vivoice-noisy"]
# With the 40k caches' real Vietnamese, which fill EN→VI's 5% (upstream_40k's 1.5% left the toggle under-taught).
REPEAT_40K = REPEAT_FIRST + [f"{T}/en-vi/yodas", f"{T}/en-vi/yodas_more", f"{T}/en-vi/yodas2"]
# On at the constant rate until 2 validations bring no +0.3 chrF, as upstream_stable was.
UNTIL_STALE = ["--warmup-fraction", "0", "--epochs", "2", "--patience", "2", "--min-gain", "0.3"]
# A run's arguments for its fresh start, by name.
RUNS: dict[str, list[str]] = {
    # The stable phase continued on the 40k data from upstream_stable's 108,000 pair, its moments and rate.
    "upstream_40k": DATA_40K + REPEAT_FIRST + COMMON + FROM_START + UNTIL_STALE + ["--seed", "53"],
    # upstream_40k's Vietnamese repeat rows came to 1.5% of EN→VI's 21,742 h, all of vivoice's 333 h, and
    # fleurs-vi/dev/repeat fell from 51.25 to 34-43: the 40k caches' real Vietnamese fill its 5% again. From
    # upstream_40k's last pair at its rate, one whole epoch with no stop rule (user, 2026-12-10: "do one full epoch
    # and no early stopping"), on new streams (another seed: the same one would replay its first blocks).
    "upstream_40k_rep": DATA_40K + REPEAT_40K + COMMON + from_pair("upstream_40k", 45000)
    + ["--warmup-fraction", "0", "--epochs", "1", "--seed", "54"],
    # The WSD decay (02_sft_recipe.md step 3), from the epoch's 171,000 pair, where its validations had flattened (user,
    # 2026-12-11: "start decay now on it as the current run plateau"): its rate to 0 as 1 - sqrt over one pass of
    # `curation_decay.parquet` (decay-data.md): Tier 2, and the rows the epoch had not reached and every short turn that
    # meet Tier 2's gates but its quotas; new streams; its last AVERAGED pairs averaged when it ends.
    "upstream_40k_decay": CACHES_40K + ["--curation", "data/curation/curation_decay.parquet"] + REPEAT_40K + COMMON
    + SHORT_TURNS + from_pair("upstream_40k_rep", 171000) + [
        "--warmup-fraction", "0", "--schedule", "decay", "--epochs", "1", "--save-every", "5000",
        "--val-every", "5000", "--keep-checkpoints", str(AVERAGED), "--seed", "55"],
}
# The phone student's start (04_phone_student.md section 3), cut on the Mac: the 40k teacher's 14 spread layers and its
# depformer's layers 0, 2 and 5 as 9 slices of 1024 x 3 (cut.py, then cut_slices.py), its direction table kept.
STUDENT_40K = "weights/student_slices14_40k"
TEACHER_40K = "weights/release/40k/model.safetensors"  # grpo_40k's update 1,800 (cloud-sft.md#runs)
# Stage 1 (section 3): the whole student distilled from the 40k teacher on Tier 1, its first codebook weighted 10 and
# its acoustic codebooks' AR loss 3. On Colab's A100 (40 GB, bf16 only: cloud-sft.md#colab), 8,192-frame updates and
# the AdamW states and the teacher parked while validation translates.
STUDENT_STAGE1 = DATA_40K + REPEAT_40K + VALIDATION + EVALS + [
    "--room-share", "0.5", "--config-path", f"{STUDENT_40K}/config.json",
    "--model-weight", f"{STUDENT_40K}/model.safetensors", "--teacher-weight", TEACHER_40K,
    "--teacher-config", TOGGLE_CONFIG, "--bf16-adamw", "--batch-frames", "8192", "--park-states",
    "--first-codebook-weight", "10", "--acoustic-ar-weight", "3", "--schedule", "constant"]
# Stage 1's rate probe: 1,500 updates at each of the plan's rates, a validation every 750; the run takes the highest
# whose text and acoustic losses fall cleanly and whose FLEURS dev chrF rises.
RUNS.update({
    f"student_40k_lr{rate}": STUDENT_STAGE1 + [
        "--lr", rate, "--warmup-fraction", "0.05", "--max-steps", "1500", "--val-every", "750", "--save-every", "750",
        "--seed", "60"]
    for rate in ("1e-5", "3e-5", "5e-5")})
# Stage 1's constant phase at the probe's rate, 3e-5 (5e-5 read lower on every text measure at 1,500 updates:
# student-40k.md#stage-1), from the probe's 1,500 pair, its moments and rate: off when 2 validations (every 8,000
# updates, the plan's) bring no +0.3 chrF, at most 100,000 updates; a pair every 4,000, its decay's start.
RUNS["student_40k"] = STUDENT_STAGE1 + from_pair("student_40k_lr3e-5", 1500) + [
    "--lr", "3e-5", "--warmup-fraction", "0", "--max-steps", "100000", "--patience", "2", "--min-gain", "0.3",
    "--val-every", "8000", "--save-every", "4000", "--seed", "61"]
# Its decay (04_phone_student.md section 3, step 3), from its 88,000 pair, its gains down to ~0.4 chrF a validation
# (user, 2026-12-13: "can start the decay after the next checkpoint"; the Hub gets a run's pairs at its validations
# only, so 84,000's never got there): the rate 3e-5 to 0 as 1 - sqrt over 10,000 updates (~11% of the constant phase)
# on Tier 2 and the 40k repeat rows, a third of the streams one sentence, new streams; a pair every 1,000, the last
# AVERAGED averaged when it ends.
RUNS["student_40k_decay"] = STUDENT_STAGE1 + [
    "--curation", "data/curation/curation_anneal.parquet"] + SHORT_TURNS + from_pair("student_40k", 88000) + [
    "--lr", "3e-5", "--schedule", "decay", "--warmup-fraction", "0", "--max-steps", "10000", "--val-every", "2000",
    "--save-every", "1000", "--keep-checkpoints", str(AVERAGED), "--seed", "62"]
# The 3B whole on the phone at 4 bits (05_3b_on_phone.md step 3, by 04_phone_student.md section 4.3; qat-3b.md): the
# 40k teacher trained against the Core ML export's 4-bit tables (training.core.model.palettize, refit every 100
# updates), distilled from its own bf16 weights so that only what the tables cost is learned back, on Tier 2 and the
# 40k repeat rows, rooms in half the streams and a third one sentence. fp32 AdamW, as the plan asks: at QAT's rates
# bf16's rounded updates jitter weights across the tables' bounds. On an H200 (HF Jobs' h200): the fp32 policy, its
# gradients and moments (46.7 GiB), the palettized weights' full-precision copy (10.6), the teacher (5.8) and
# 8,192 frames' activations (~52, the SFT's): ~115 of its ~140 GiB, too much for Modal's H100 (`modal_app.segment`), so
# launched with hf_job.sh. AdamW's states and the teacher parked while validation translates. The direction table, which
# the export keeps in fp16 on the host, stays as trained (rate 0): only what the tables cost is learned back.
QAT_3B = CACHES_40K + ["--curation", "data/curation/curation_anneal.parquet"] + REPEAT_40K + SHARED + VALIDATION \
    + EVALS + SHORT_TURNS + [
        "--model-weight", TEACHER_40K, "--teacher-weight", TEACHER_40K, "--teacher-config", TOGGLE_CONFIG,
        "--palettize-bits", "4", "--palettize-refit", "100", "--batch-frames", "8192", "--park-states",
        "--condition-lr", "0", "--schedule", "constant"]
# Its rate probe (05_3b_on_phone.md, lever 2): 1,000 updates at each of 5e-7, 1e-6 and 2e-6, below the students' rates
# as the 3B's SFT ran at 3e-6, a validation every 500; the run takes the highest rate whose palettized losses and
# FLEURS dev chrF improve smoothly.
RUNS.update({
    f"qat4_3b_lr{rate}": QAT_3B + [
        "--lr", rate, "--warmup-fraction", "0.05", "--max-steps", "1000", "--val-every", "500", "--save-every", "500",
        "--seed", "70"]
    for rate in ("5e-7", "1e-6", "2e-6")})
# The run, at the probe's 1e-6 (2e-6 stalled on FLEURS dev by 1,000 updates and fell on the repeat sets: qat-3b.md#runs),
# from its 1,000 pair, its moments and its first 1,000 updates kept: cosine to 0 over 7,000 more (8,000 in all), new
# streams, a validation and a pair every 1,000; the tables frozen for the last 2,000 (--palettize-freeze-after: at
# 4 bits a late refit moves a group's 16 values just before the snap), whose pairs hold them for the snap's --tables.
RUNS["qat4_3b"] = QAT_3B + from_pair("qat4_3b_lr1e-6", 1000) + [
    "--lr", "1e-6", "--schedule", "cosine", "--warmup-fraction", "0", "--max-steps", "7000",
    "--palettize-freeze-after", "5000", "--val-every", "1000", "--save-every", "1000", "--seed", "71"]
# Its feed-forward weights at 3 bits (05_3b_on_phone.md lever 3; qat-3b.md#not-yet): the trunk's and the depformer's
# SwiGLU linears (palettize.FFN, 2,088M of the 2,850M palettized parameters) against 3-bit tables, the rest at 4, for
# the A15's frame once it throttles. From qat4_3b's best pair (6,000), its moments, at its rate (user, 2026-12-16: "Run
# only at 1e-6"): cosine over 6,000 updates, a 5% warmup as the new tables first move the weights, new streams; the
# tables frozen for the last 1,500.
RUNS["qat3ffn_3b"] = QAT_3B + from_pair("qat4_3b", 6000) + [
    "--palettize-ffn-bits", "3", "--lr", "1e-6", "--schedule", "cosine", "--warmup-fraction", "0.05",
    "--max-steps", "6000", "--palettize-freeze-after", "4500", "--val-every", "1000", "--save-every", "1000",
    "--seed", "72"]
# GRPO's rollouts (03_grpo_and_eval.md section 1): the SFT's real speech both ways under Tier 1 and its repeat rows,
# a third of the streams one sentence, scored as the SFT validates.
GRPO_DATA = DATA_40K + REPEAT_40K + SHARED + EVALS + SHORT_TURNS


def anchored(model: str) -> list[str]:
    """GRPO from the SFT checkpoint `model` (under weights/ at its path in the recovery repo), anchored to it at the
    plan's β 0.02 (03_grpo_and_eval.md section 2): the KL to the frozen start keeps EOS and the voice, which BLEU
    rewards do not score."""
    return ["--model-weight", model, "--teacher-weight", model, "--teacher-config", TOGGLE_CONFIG, "--kl-coef", "0.02"]


# The H200's sizes by its profile (grpo-speed.md#the-h200): 768 rollouts of 1,200 frames a generation batch, 4 × 1,200
# frames a micro-batch (shorter rollouts packed more to one).
GRPO_SIZES = ["--gen-frames", "921600", "--micro-batch", "4"]
# The 40k phone student's Stage 2 (04_phone_student.md section 3): on-policy distillation from the 40k teacher and
# z-scored GRPO together (--kl-coef 1 with a teacher), its Stage 1 model's config. Sized by its profile on the 40 GB
# A100 (student-40k.md#stage-2): 384 rollouts of 1,200 frames a generation batch (28.5 GiB; 512 peaked at 36.7 for 4%
# less time), micro-batch 4 (35.6 GiB; 8 ran out), AdamW's states parked.
STUDENT_GRPO = GRPO_DATA + [
    "--config-path", f"{STUDENT_40K}/config.json", "--teacher-weight", TEACHER_40K, "--teacher-config", TOGGLE_CONFIG,
    "--lr", "1e-6", "--park-states", "--gen-frames", "460800", "--micro-batch", "4"]
# A GRPO run's arguments for its fresh start, by name: `segment` runs it with `h100.sh grpo`.
GRPO_RUNS: dict[str, list[str]] = {
    # Anchored GRPO (03_grpo_and_eval.md sections 1-2) from the decay's final model, which beat the average of its last
    # 5 on FLEURS EN->VI (cloud-sft.md#runs). grpo.py's defaults are the plan's: rate 2e-7, 32 streams of 4 rollouts,
    # τ 20, a pair every 20 updates and an evaluation every 200, 2,000 updates.
    "grpo_40k": GRPO_DATA + anchored("weights/upstream_40k_decay/checkpoints/model_step103198.safetensors")
    + GRPO_SIZES,
    # Stage 2 from Stage 1's model (its decay's final, student-40k.md).
    "student_40k_grpo": STUDENT_GRPO + [
        "--model-weight", "weights/student_40k_decay/checkpoints/model_step010000.safetensors", "--seed", "63"],
    # Its branch from update 200's model, AdamW anew (grpo.py loads no AdamW states): it saved a 21.4 GB pair (the fp32
    # model and AdamW's states) every 20 updates, and the Colab VM's disk writes ~25 MB/s, so each save waited ~5 min
    # on the last, the GPU idle, ~45 s an update against the profile's 14.6. A pair at each evaluation only; new streams.
    "student_40k_grpo200": STUDENT_GRPO + [
        "--model-weight", "weights/student_40k_grpo/checkpoints/model_step000200.safetensors", "--save-every", "200",
        "--seed", "64"],
}
GRPO_BENCH_WINDOW = 20  # grpo.py's τ: the bench runs two windows, the first compiling, the second timed


def fetch_start(arguments: list[str], resumed: bool = False) -> None:
    """What a run's arguments start it from (`from_pair`'s pair, `anchored`'s model, a phone student's cut and its
    config), from the recovery repo, unless weights/ has it; for a run that resumes from a pair of its own, what it
    reads still (the model the launcher sizes the run by, the teacher, the config), not the AdamW states it started
    from."""
    from huggingface_hub import hf_hub_download

    for flag in ("--model-weight", "--teacher-weight", "--config-path", *(() if resumed else ("--optimizer-state",))):
        if flag not in arguments:
            continue
        path = Path(last_value(arguments, flag)[0])
        if not (REPO_ROOT / path).is_file():
            hf_hub_download(RUN_REPO, path.relative_to("weights").as_posix(), local_dir=REPO_ROOT / "weights")


def last_value(arguments: list[str], flag: str) -> list[str]:
    """The values of `flag`'s last occurrence, as argparse keeps them."""
    start = len(arguments) - arguments[::-1].index(flag)
    end = next((i for i in range(start, len(arguments)) if arguments[i].startswith("--")), len(arguments))
    return arguments[start:end]


def hub(command: list[str]) -> None:
    subprocess.run(command, cwd=REPO_ROOT, check=True)


def prepare() -> None:
    from huggingface_hub import hf_hub_download, snapshot_download

    weights = REPO_ROOT / "weights"
    for name in UPSTREAM_FILES:
        hf_hub_download(UPSTREAM, name, local_dir=weights)
    for name in VI6K:
        hf_hub_download(RUN_REPO, f"weights/{name}", local_dir=REPO_ROOT)
    fetch_start(FROM_START)
    toggle = weights / "upstream_3b_vi6k_direction"
    if not (toggle / "config.json").is_file():  # restart.sh's start, built once
        vi6k = "weights/upstream_3b_vi6k.safetensors"
        if not (REPO_ROOT / vi6k).is_file():
            hub([PYTHON, "-m", "training.vi_tokenizer.init_weights", "--model-weight",
                 f"weights/{UPSTREAM_FILES[1]}", "--init-map", f"weights/{VI6K[1]}", "--out", vi6k])
        hub([PYTHON, "-m", "training.core.model.direction", "--weight", vi6k, "--out-dir", str(toggle)])
    snapshot_download(RUN_REPO, repo_type="dataset", local_dir=REPO_ROOT / "data",
                      allow_patterns=["curation/*.parquet", "eval/**"])
    snapshot_download(RESTRICTED_REPO, repo_type="dataset", local_dir=REPO_ROOT / "data",
                      allow_patterns=["eval/giga-heldout/test.jsonl", "eval/giga-heldout/short.jsonl",
                                      "eval/giga-heldout/audio/**"])
    missing = [path for path in EVALS if path.endswith(".jsonl") and not (REPO_ROOT / path).is_file()]
    if missing:
        raise RuntimeError(f"no {', '.join(missing)} on the Hub: upload them to eval/ of {RUN_REPO}, or of "
                           f"{RESTRICTED_REPO} for GigaSpeech 2's (sft-evaluation.md, the sets)")
    from training.core.audio.augment import fetch_bank

    print(f"bank {fetch_bank(REPO_ROOT / 'data' / 'rirs_noises')}")


class Sampler(threading.Thread):
    """nvidia-smi every 0.5 s: (time, memory used MiB, utilization %, power W, SM clock MHz)."""

    def __init__(self) -> None:
        super().__init__(daemon=True)
        self.rows: list[tuple[float, ...]] = []
        self.stopped = threading.Event()

    def run(self) -> None:
        while not self.stopped.wait(0.5):
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu,power.draw,clocks.sm",
                                  "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
            try:
                self.rows.append((time.time(), *(float(value) for value in out.split(","))))
            except ValueError:
                pass


# The trainer under torch.profiler for `count` updates from update `start` (AdamW's steps counted by a global
# post-step hook): its kernels by self device time, and their sums by kind, in ms an update.
PROFILER = r"""
import re, runpy, sys, torch
from torch.autograd import DeviceType
from torch.optim.optimizer import register_optimizer_step_post_hook
start, count, path = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
sys.argv = ["train"] + sys.argv[4:]
state = {"n": 0, "prof": None}
KINDS = [("attention", "flash|fmha|cudnn|attention|sdpa"), ("matmul", "gemm|nvjet|xmma|cutlass|sm90_|wgmma|matmul"),
         ("optimizer", "adamw|adam|_bf16|stochastic"), ("compiled", "triton"), ("copy", "copy|memcpy|memset|cat"),
         ("other", ".")]
def hook(optimizer, args, kwargs):
    state["n"] += 1
    if state["n"] == start:
        torch.cuda.synchronize()
        state["prof"] = torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA], record_shapes=True)
        state["prof"].__enter__()
    elif state["n"] == start + count and state["prof"] is not None:
        torch.cuda.synchronize()
        prof, state["prof"] = state["prof"], None
        prof.__exit__(None, None, None)
        kernels = [e for e in prof.key_averages() if e.device_type == DeviceType.CUDA and e.self_device_time_total > 0
                   and not e.key.startswith(("##", "Optimizer."))]  # annotations, not kernels
        sums = {}
        for e in kernels:
            kind = next(k for k, pattern in KINDS if re.search(pattern, e.key, re.I))
            sums[kind] = sums.get(kind, 0) + e.self_device_time_total / 1e3 / count
        lines = [f"kernels {sum(sums.values()):.1f} ms an update over {count}"]
        lines += [f"  {k:10s} {v:8.1f} ms" for k, v in sorted(sums.items(), key=lambda kv: -kv[1])]
        for e in sorted(kernels, key=lambda e: -e.self_device_time_total)[:70]:
            lines.append(f"{e.self_device_time_total / 1e3 / count:8.2f} ms {e.count / count:6.1f}x  {e.key[:150]}")
        for title, grouped in (("ops launching them:", False), ("ops launching them, by input shapes:", True)):
            ops = [e for e in prof.key_averages(group_by_input_shape=grouped)
                   if e.device_type == DeviceType.CPU and e.self_device_time_total > 0 and not e.key.startswith("##")]
            lines.append(title)
            for e in sorted(ops, key=lambda e: -e.self_device_time_total)[:40 if grouped else 30]:
                lines.append(f"{e.self_device_time_total / 1e3 / count:8.2f} ms {e.count / count:6.1f}x  {e.key[:60]} "
                             f"{str(e.input_shapes)[:160] if grouped else ''}")
        for e in prof.key_averages(group_by_input_shape=True):  # every shape of the eager adds
            if e.key in ("aten::add", "aten::add_") and e.self_device_time_total > 0:
                lines.append(f"{e.self_device_time_total / 1e3 / count:8.2f} ms {e.count / count:6.1f}x  {e.key} "
                             f"{str(e.input_shapes)[:160]}")
        open(path, "w").write("\n".join(lines) + "\n")
        print("profile written", flush=True)
register_optimizer_step_post_hook(hook)
runpy.run_module("training.sft.train", run_name="__main__", alter_sys=True)
"""


def bench(steps: int, warm: int, profile: int, extra: list[str]) -> dict:
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,power.limit", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    out = Path(tempfile.mkdtemp(prefix="bench-"))
    log, profiled = out / "bench.log", out / "profile.txt"
    entry = ["-c", PROFILER, str(steps + 1), str(profile), str(profiled)] if profile else ["-m", "training.sft.train"]
    sampler = Sampler()
    sampler.start()
    started, first_step, lines, code, seen = time.time(), None, [], None, {}
    with log.open("w") as handle:
        trainer = subprocess.Popen([PYTHON, *entry, "--out-dir", str(out / "run"), *BENCH, *extra], cwd=REPO_ROOT,
                                   stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
        train_log = out / "run" / "train_log.jsonl"
        while (code := trainer.poll()) is None:
            time.sleep(2)
            if train_log.is_file():
                lines = [json.loads(line) for line in train_log.read_text().splitlines() if line.strip()]
                first_step = first_step or time.time()
                for line in lines:
                    seen.setdefault(line["step"], time.time())  # within the 2 s poll
                if lines and lines[-1]["step"] >= steps and (not profile or profiled.is_file()):
                    break
        if code is None:  # the bench's updates are in: the trainer stops here
            os.killpg(trainer.pid, signal.SIGTERM)
            try:
                trainer.wait(30)
            except subprocess.TimeoutExpired:
                os.killpg(trainer.pid, signal.SIGKILL)
    sampler.stopped.set()
    tail = log.read_text().splitlines()[-40:]
    if code is not None or not lines or lines[-1]["step"] < steps:
        return {"ok": False, "gpu": gpu, "exit": code, "tail": tail}
    measured = [line for line in lines if warm < line["step"] <= steps]
    seconds = sum(line["sec_per_step"] * line["log_steps"] for line in measured)
    count = sum(line["log_steps"] for line in measured)

    def mean(key: str) -> float:
        return sum(line[key] * line["log_steps"] for line in measured) / count

    first, last = seen[measured[0]["step"] - measured[0]["log_steps"]], seen[measured[-1]["step"]]
    val_log = out / "run" / "val_log.jsonl"  # a bench given --val-every: its validations
    samples = [row for row in sampler.rows if first <= row[0] <= last] or sampler.rows
    return {
        "ok": True, "gpu": gpu,
        "frames_per_s": sum(line["stream_frames"] for line in measured) / seconds,
        "padded_frames_per_s": sum(line["padded_frames"] for line in measured) / seconds,
        "s_per_step": seconds / count,
        "loss": mean("loss"), "audio_loss": mean("audio_loss"), "text_loss": mean("text_loss"),
        "grad_norm": mean("grad_norm"), "data_s_per_step": mean("data_sec_per_step"),
        "audio_tokens": sum(line["audio_tokens"] for line in measured),
        "text_tokens": sum(line["text_tokens"] for line in measured),
        "batch_fill": sum(line["stream_frames"] for line in measured) / sum(line["padded_frames"] for line in measured),
        "peak_gib": max(row[1] for row in sampler.rows) / 1024,
        "gpu_util": sum(row[2] for row in samples) / len(samples),
        "power_w": sum(row[3] for row in samples) / len(samples),
        "sm_mhz": sum(row[4] for row in samples) / len(samples),
        "startup_s": (first_step or time.time()) - started,
        "warm_s": sum(line["sec_per_step"] * line["log_steps"] for line in lines if line["step"] <= warm),
        "losses": [[line["step"], round(line["loss"], 5)] for line in lines],
        "tail": tail[-8:],
        "profile": profiled.read_text() if profile else "",
        "validations": [json.loads(line) for line in val_log.read_text().splitlines()] if val_log.is_file() else [],
    }


def pair_steps(names: Iterable[str], prefix: str = "") -> set[int]:
    """The steps of the complete model and trainer pairs among file names (`prefix` the Hub's `checkpoints/`)."""
    names = list(names)  # read twice: a generator would leave the second pass empty

    def steps(pattern: str) -> set[int]:
        return {int(match.group(1)) for name in names if (match := re.fullmatch(prefix + pattern, name))}

    return steps(r"model_step(\d+)\.safetensors") & steps(r"trainer_step(\d+)\.pt")


def hub_files(run: str) -> list[str]:
    """The files under the run's recovery prefix, relative to it; [] for an empty prefix."""
    from huggingface_hub import HfApi
    from huggingface_hub.errors import RemoteEntryNotFoundError
    from huggingface_hub.hf_api import RepoFile

    try:
        return [item.path.removeprefix(f"{run}/") for item in HfApi().list_repo_tree(RUN_REPO, run, recursive=True)
                if isinstance(item, RepoFile)]
    except RemoteEntryNotFoundError:
        return []


def restore(run: str) -> None:
    """The run's newest pair, best and logs from its recovery prefix into runs/RUN (docs/finetune.md), unless the
    run dir has them or the prefix is empty (a fresh run)."""
    from huggingface_hub import hf_hub_download

    run_dir = REPO_ROOT / "runs" / run
    if (run_dir / "run_id.json").is_file():
        return
    files = hub_files(run)
    if not files:
        return
    if "run.json" not in files:
        raise RuntimeError(f"{RUN_REPO}/{run} holds files but no run.json")

    # A run stopped before its first pair's upload (a preempted container keeps no disk) has its identity and
    # arguments alone: h100.sh continues it, and the trainer, given no pair, starts it again.
    pair = max(pair_steps(files, "checkpoints/"), default=None)
    best = max({int(match.group(1)) for path in files if (match := re.fullmatch(r"best/best_step(\d+)\.json", path))},
               default=None)
    wanted = {f"metadata/{name}": name for name in ("run_config.json", "train_args.json") if f"metadata/{name}" in files}
    if pair is not None:
        wanted |= {f"checkpoints/model_step{pair:06d}.safetensors": f"model_step{pair:06d}.safetensors",
                   f"checkpoints/trainer_step{pair:06d}.pt": f"trainer_step{pair:06d}.pt"}
    if best is not None:
        wanted |= {f"best/best_step{best:06d}.safetensors": f"best_step{best:06d}.safetensors",
                   f"best/best_step{best:06d}.json": "best.json"}
    wanted |= {path: Path(path).name for path in files if re.fullmatch(r"artifacts/[^/]+\.jsonl", path)}
    wanted["run.json"] = "run_id.json"  # last: it marks a run that continues (h100.sh), so a cut-short restore redoes
    run_dir.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(dir=REPO_ROOT / "runs", prefix=f".restore-{run}-"))
    for remote, local in wanted.items():
        path = hf_hub_download(RUN_REPO, f"{run}/{remote}", local_dir=staging)
        shutil.move(path, run_dir / local)
    shutil.rmtree(staging)
    print(f"restored {run} at pair {pair}, best {best}, {len(wanted)} files")


def score(weight: Path, out: Path, seed: str, config: str = TOGGLE_CONFIG) -> None:
    """`eval.py` on a model as a run validates it: EVALS's sets (their repeat sets too) and batch size, its config
    (the toggle's, or a phone student's), `seed`; its metrics.json and predictions.csv in `out`."""
    hub([PYTHON, "-m", "training.eval.eval", "--pairs", *last_value(EVALS, "--eval-pairs"), "--checkpoint",
         str(weight), "--config-path", config, "--batch-size", *last_value(EVALS, "--eval-batch-size"),
         "--seed", seed, "--no-write-audio", "--out-dir", str(out)])


def validate(models: list[str]) -> None:
    """Each model's teacher-forced losses on each of VALIDATION's caches, its pairs those of a run's validation."""
    from huggingface_hub import hf_hub_download

    caches = last_value(VALIDATION, "--val-cache-dir")
    pairs = caches + last_value(VALIDATION, "--pair-cache-dir")
    out = REPO_ROOT / "runs" / "validated"
    for model in models:
        weight = hf_hub_download(RUN_REPO, model, local_dir=REPO_ROOT / "runs" / "scored")
        for cache in caches:
            result = out / re.sub(r"\W+", "_", f"{model}__{cache}").strip("_") / "metrics.json"
            hub([PYTHON, "-m", "training.sft.validate", "--cache-dir", cache, "--pair-cache-dir", *pairs,
                 "--checkpoint", weight, "--config-path", TOGGLE_CONFIG, "--dtype", "bfloat16",
                 "--batch-frames", *last_value(COMMON, "--batch-frames"),
                 "--max-batches", *last_value(VALIDATION, "--val-batches"), "--out-json", str(result)])
            print("VALIDATE " + json.dumps({"model": model, **json.loads(result.read_text())}), flush=True)


def put_scores(folder: Path, path: str, models: list[str], message: str) -> None:
    """A scored folder to PATH: its `models` patterns and metrics.json on the public recovery repo, its
    predictions.csv on the restricted one, since they hold giga-heldout's rows, whose text GigaSpeech 2's terms keep
    private (short-turns.md#evaluation). The restricted one first: the public upload marks an average done."""
    from huggingface_hub import HfApi

    api = HfApi()
    api.upload_folder(repo_id=RESTRICTED_REPO, repo_type="dataset", folder_path=folder, path_in_repo=path,
                      allow_patterns=["predictions.csv", "*/predictions.csv"], commit_message=message)
    api.upload_folder(repo_id=RUN_REPO, folder_path=folder, path_in_repo=path,
                      allow_patterns=[*models, "metrics.json", "*/metrics.json"], commit_message=message)


def run_config(model: str) -> str:
    """The config a recovery-repo model's run trained with: its arguments' last `--config-path`, else the trainer's
    default (upstream's config.json), under this repo's weights/."""
    from huggingface_hub import hf_hub_download

    run = model.split("/")[0]
    arguments = json.loads(Path(hf_hub_download(RUN_REPO, f"{run}/metadata/train_args.json",
                                                local_dir=REPO_ROOT / "runs" / "scored")).read_text())
    config = last_value(arguments, "--config-path")[0] if "--config-path" in arguments else "weights/config.json"
    return config[config.index("weights/"):]  # an old box's absolute path, read here


def test(models: list[str], name: str) -> None:
    """Each model's ship-gate scores: `eval.py --laal` on TESTS (a toggle model's FLEURS dev repeat sets too) at
    grpo1400's test seed and batch of 64, so grpo1400 scored in the same call is the reference; its scores under
    tests/NAME/<model>/ (`put_scores`) as soon as it ends, so a later model's failure keeps them. Every model and
    config is fetched first: a wrong path fails before the first hour of scoring."""
    from huggingface_hub import hf_hub_download

    missing = [path for path in TESTS if not (REPO_ROOT / path).is_file()]
    if missing:
        raise RuntimeError(f"no {', '.join(missing)}: box.py prepare fetches them")
    out = REPO_ROOT / "runs" / "tests" / name
    scored = [(model, hf_hub_download(RUN_REPO, model, local_dir=REPO_ROOT / "runs" / "scored"), run_config(model))
              for model in models]
    if missing := [config for _, _, config in scored if not (REPO_ROOT / config).is_file()]:
        raise RuntimeError(f"no {', '.join(missing)}: box.py prepare builds the 3B's, a phone student's is fetched")
    for model, weight, config in scored:
        tag = re.sub(r"\W+", "_", model).strip("_")
        result = out / tag
        hub([PYTHON, "-m", "training.eval.eval", "--pairs", *TESTS, "--checkpoint", weight, "--config-path", config,
             "--batch-size", "64", "--seed", TEST_SEED, "--laal", "--no-write-audio", "--out-dir", str(result)])
        print("TEST " + json.dumps({"model": model, "config": config,
                                    "metrics": json.loads((result / "metrics.json").read_text())}), flush=True)
        put_scores(result, f"tests/{name}/{tag}", [], f"tests/{name}: {model}'s ship-gate scores")
        print(f"test: {model}'s scores under tests/{name}/{tag} (predictions on {RESTRICTED_REPO})", flush=True)


def average(run: str) -> None:
    """A finished decay branch's last AVERAGED models averaged (`training.sft.average`), it and the final model
    scored by `eval.py` as the run validates (its sets, batch size and seed), and both scores and the average put on
    the recovery repo under RUN/average/ (`put_scores`: predictions on the restricted one; 02_sft_recipe.md step 3): the
    better one goes on to GRPO. Models missing locally (after a preemption in the last saves) are fetched from the
    recovery repo's checkpoints/."""
    from huggingface_hub import hf_hub_download

    files = hub_files(run)
    if any(path.startswith("average/") for path in files):
        return
    run_dir, arguments = REPO_ROOT / "runs" / run, RUNS[run]
    local_models = {step: run_dir / f"model_step{step:06d}.safetensors"
                    for step in pair_steps(path.name for path in run_dir.iterdir())}
    latest_remote = max(pair_steps(files, "checkpoints/"), default=-1)
    remote_models = {int(match.group(1)): path for path in files
                     if (match := re.fullmatch(r"checkpoints/model_step(\d+)\.safetensors", path))
                     and int(match.group(1)) <= latest_remote}
    steps = sorted(set(local_models) | set(remote_models))[-AVERAGED:]
    if len(steps) < AVERAGED:
        raise RuntimeError(f"{run} has models {steps} (local and Hub), fewer than {AVERAGED}")
    out = run_dir / "average"
    averaged = out / f"average_step{steps[0]:06d}-{steps[-1]:06d}.safetensors"
    with tempfile.TemporaryDirectory(dir=run_dir, prefix=".average-") as downloaded:
        models = [
            local_models[step] if step in local_models
            else Path(hf_hub_download(RUN_REPO, f"{run}/{remote_models[step]}", local_dir=downloaded))
            for step in steps
        ]
        hub([PYTHON, "-m", "training.sft.average", "--out", str(averaged), *map(str, models)])
        config = last_value(arguments, "--config-path")[0] if "--config-path" in arguments else TOGGLE_CONFIG
        for name, weight in (("final", models[-1]), ("average", averaged)):
            score(weight, out / name, *last_value(arguments, "--seed"), config)
    put_scores(out, f"{run}/average", ["*.safetensors"],
               f"{run}: the average of its last {AVERAGED} models, and its and the final's scores")
    print(f"average: {averaged.name} and its scores on {RUN_REPO}/{run}/average (predictions on {RESTRICTED_REPO})",
          flush=True)


# GRPO under torch.profiler in its first window, which the bench does not time: `count` generation steps from the
# window's step `start` (moshi's LMGen.step, its CUDA graphs' kernels each shown) and update `update` (its
# micro-batches with the teacher's forwards, the clipping and AdamW's step): each range's kernels by kind and the
# largest, in ms a step or an update, beside its wall time under the profiler.
GRPO_PROFILER = r"""
import re, runpy, sys, time, torch
from moshi.models.lm import LMGen
from torch.autograd import DeviceType
from torch.optim.optimizer import register_optimizer_step_post_hook
from training.grpo import grpo_rollout
start, count, update, path = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
sys.argv = ["grpo"] + sys.argv[5:]
KINDS = [("attention", "flash|fmha|cudnn|attention|sdpa"), ("matmul", "gemm|nvjet|xmma|cutlass|sm90_|wgmma|matmul"),
         ("optimizer", "adam|multi_tensor"), ("compiled", "triton"), ("copy", "copy|memcpy|memset|cat"), ("other", ".")]
state = {"windows": 0, "steps": 0, "updates": 0, "prof": None, "started": 0.0, "lines": []}
def begin():
    torch.cuda.synchronize()
    state["started"] = time.time()
    state["prof"] = torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA])
    state["prof"].__enter__()
def end(title, per):
    torch.cuda.synchronize()
    wall = (time.time() - state["started"]) * 1e3 / per
    prof, state["prof"] = state["prof"], None
    prof.__exit__(None, None, None)
    kernels = [e for e in prof.key_averages() if e.device_type == DeviceType.CUDA and e.self_device_time_total > 0
               and not e.key.startswith(("##", "Optimizer."))]
    sums = {}
    for e in kernels:
        kind = next(k for k, pattern in KINDS if re.search(pattern, e.key, re.I))
        sums[kind] = sums.get(kind, 0) + e.self_device_time_total / 1e3 / per
    lines = [f"{title}: kernels {sum(sums.values()):.2f} ms of {wall:.2f} ms wall, over {per}"]
    lines += [f"  {k:10s} {v:9.2f} ms" for k, v in sorted(sums.items(), key=lambda kv: -kv[1])]
    for e in sorted(kernels, key=lambda e: -e.self_device_time_total)[:40]:
        lines.append(f"{e.self_device_time_total / 1e3 / per:9.3f} ms {e.count / per:7.1f}x  {e.key[:140]}")
    state["lines"] += lines
    open(path, "w").write("\n".join(state["lines"]) + "\n")
    print(f"profiled {title}", flush=True)
sample_window = grpo_rollout.sample_window
def windowed(*args, **kwargs):
    state["windows"] += 1
    return sample_window(*args, **kwargs)
grpo_rollout.sample_window = windowed
step = LMGen.step
def stepped(self, *args, **kwargs):
    if state["windows"] != 1 or state["updates"]:
        return step(self, *args, **kwargs)
    state["steps"] += 1
    if state["steps"] == start:
        begin()
    out = step(self, *args, **kwargs)
    if state["steps"] == start + count - 1:
        end("generation", count)
    return out
LMGen.step = stepped
def hook(optimizer, args, kwargs):
    state["updates"] += 1
    if state["updates"] == update - 1:
        begin()
    elif state["updates"] == update:
        end("update", 1)
register_optimizer_step_post_hook(hook)
runpy.run_module("training.grpo.grpo", run_name="__main__", alter_sys=True)
"""
GRPO_PROFILED = ("600", "50", "10")  # generation steps 600-649 of the first window, its 10th update


def segment(run: str, hours: float) -> int:
    restore(run)
    fresh = not (REPO_ROOT / "runs" / run / "run_id.json").is_file()
    arguments = GRPO_RUNS.get(run) or RUNS.get(run)
    if fresh:
        if arguments is None:
            raise SystemExit(f"{run} is on no recovery prefix and has no arguments in RUNS or GRPO_RUNS")
        fetch_start(arguments)
    else:  # on a new machine (a container keeps no disk) its start's files are not there yet; with no pair of its
        # own, the trainer starts it again from its start's AdamW states too
        run_dir = REPO_ROOT / "runs" / run
        fetch_start(json.loads((run_dir / "train_args.json").read_text()),
                    resumed=bool(pair_steps(path.name for path in run_dir.iterdir())))
    env = {**os.environ, "HIBIKI_HF_REPO": RUN_REPO}
    command = "grpo" if run in GRPO_RUNS else "run"
    launcher = subprocess.Popen(["bash", "training/launch/h100.sh", command, run, *(arguments if fresh else [])],
                                cwd=REPO_ROOT, env=env, start_new_session=True)
    deadline = time.time() + hours * 3600
    while launcher.poll() is None and time.time() < deadline:
        time.sleep(30)
    if launcher.poll() is None:
        print(f"segment: {hours} h done, stopping {run} (its final sync uploads the newest pair)", flush=True)
        launcher.send_signal(signal.SIGTERM)
        launcher.wait()
        # The next segment restores from the Hub: a final upload that failed would cost it every update since.
        local = max(pair_steps(path.name for path in (REPO_ROOT / "runs" / run).iterdir()), default=None)
        remote = max(pair_steps(hub_files(run), "checkpoints/"), default=None)
        if local is not None and (remote is None or remote < local):
            print(f"segment: pair {local} is not on the Hub (its newest: {remote}); the final sync failed", flush=True)
            return 1
        return STOPPED
    if launcher.returncode == 0 and run in RUNS and "--schedule" in RUNS[run] and last_value(RUNS[run], "--schedule") == ["decay"]:
        average(run)
    return launcher.returncode


def grpo_profile(start: str, extra: list[str]) -> None:
    """`grpo_profile.py` on GRPO's data from the SFT checkpoint `start`, anchored to it, with `nvidia-smi` sampled
    beside it: its profile.json and the samples' peak memory and mean utilization, on one line. `extra` overrides
    (a phone student's `--config-path`, its `--teacher-weight` and `--kl-coef`), and what it names is fetched too."""
    arguments = anchored(start)
    fetch_start(arguments + extra)
    out = Path(tempfile.mkdtemp(prefix="grpo-profile-"))
    sampler = Sampler()
    sampler.start()
    data = DATA_40K + REPEAT_40K + SHORT_TURNS + ["--config-path", TOGGLE_CONFIG]
    status = subprocess.run([PYTHON, "-m", "training.grpo.grpo_profile", "--out-dir", str(out), *data, *arguments,
                             *extra], cwd=REPO_ROOT).returncode
    sampler.stopped.set()
    profile = out / "profile.json"
    print("PROFILE " + json.dumps({
        "exit": status, "profile": json.loads(profile.read_text()) if profile.is_file() else None,
        "peak_gib": max((row[1] for row in sampler.rows), default=0) / 1024,
        "gpu_util": sum(row[2] for row in sampler.rows) / max(1, len(sampler.rows))}), flush=True)


def grpo_bench(run: str, extra: list[str], profile: bool) -> dict:
    """GRPO_RUNS[run] for two windows from its start (its evaluations at the start and the end, a pair saved after
    each window, as the run saves them), its output stamped as it comes, `nvidia-smi` beside it: the second window's
    seconds an update plus an evaluation's share of the run's (one every --eval-every updates), and what checks that
    a variant keeps the run's math (the windows' first ratios, the KL to the anchor, rewards, evaluations). With
    `profile`, the first window runs under GRPO_PROFILER at GRPO_PROFILED."""
    arguments = GRPO_RUNS[run] + ["--tau", str(GRPO_BENCH_WINDOW), "--updates", str(2 * GRPO_BENCH_WINDOW), *extra]
    fetch_start(arguments)
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,power.limit", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    out = Path(tempfile.mkdtemp(prefix="grpo-bench-"))
    profiled = out / "profile.txt"
    entry = ["-c", GRPO_PROFILER, *GRPO_PROFILED, str(profiled)] if profile else ["-m", "training.grpo.grpo"]
    sampler = Sampler()
    sampler.start()
    started, stamps, evaluated = time.time(), {}, {}
    with (out / "bench.log").open("w") as log:
        trainer = subprocess.Popen([PYTHON, *entry, "--out-dir", str(out / "run"), *arguments],
                                   cwd=REPO_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                   errors="replace", env={**os.environ, "TORCH_LOGS": "recompiles"})
        for line in trainer.stdout:
            log.write(line)
            if match := re.match(r"update=(\d+) ", line):
                stamps[int(match[1])] = time.time()
            elif match := re.match(r"val step=(\d+) took", line):
                evaluated[int(match[1])] = time.time()
        code = trainer.wait()
    sampler.stopped.set()
    tail = (out / "bench.log").read_text().splitlines()[-40:]
    first, last = GRPO_BENCH_WINDOW, 2 * GRPO_BENCH_WINDOW
    if code != 0 or first not in stamps or last not in stamps:
        return {"ok": False, "gpu": gpu, "exit": code, "tail": tail}
    updates = [json.loads(line) for line in (out / "run" / "train_log.jsonl").read_text().splitlines()]
    evaluations = [json.loads(line) for line in (out / "run" / "val_log.jsonl").read_text().splitlines()]
    timed = [item for item in updates if first < item["step"] <= last]
    window = stamps[last] - stamps[first]
    eval_s = sum(item["seconds"] for item in evaluations) / len(evaluations)
    eval_every = json.loads((out / "run" / "run_config.json").read_text())["eval_every"]
    samples = [row for row in sampler.rows if stamps[first] <= row[0] <= stamps[last]]
    return {
        "ok": True, "gpu": gpu,
        "s_per_update": window / GRPO_BENCH_WINDOW + eval_s / eval_every,
        "window_s": window, "first_window_s": stamps[first] - evaluated[0], "eval_s": eval_s,
        "startup_s": evaluated[0] - evaluations[0]["seconds"] - started,
        "generate_s": timed[0]["window_generate_s"], "move_s": timed[0]["window_move_s"],
        "reward_wait_s": timed[0]["window_reward_wait_s"], "old_logprob_s": timed[0]["window_old_logprob_s"],
        "update_s": sum(item["sec_per_update"] for item in timed) / len(timed),
        "peak_gib": max(row[1] for row in sampler.rows) / 1024,
        "gpu_util": sum(row[2] for row in samples) / len(samples),
        "power_w": sum(row[3] for row in samples) / len(samples),
        "sm_mhz": sum(row[4] for row in samples) / len(samples),
        "updates": updates,
        "evaluations": [{"step": item["step"], "seconds": item["seconds"], **{
            name: {key: metrics[key] for key in ("chrf", "bleu", "mean_length_ratio", "median_end_offset_s",
                                                 "health_eligible")}
            for name, metrics in item["free_running"].items()}} for item in evaluations],
        "tail": tail[-8:],
        "profile": profiled.read_text() if profiled.is_file() else "",
        "recompiles": [line for line in (out / "bench.log").read_text().splitlines() if "Recompiling" in line],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare")
    timed = commands.add_parser("bench")
    timed.add_argument("--steps", type=int, default=300)
    timed.add_argument("--warm", type=int, default=100)
    timed.add_argument("--profile", type=int, default=0)
    timed.add_argument("extra", nargs="*", help="trainer arguments after --")
    part = commands.add_parser("segment")
    part.add_argument("run")
    part.add_argument("--hours", type=float, required=True)
    scored = commands.add_parser("score")
    scored.add_argument("models", nargs="+", help="models' paths in the recovery repo")
    scored.add_argument("--out", type=Path, required=True)
    scored.add_argument("--seed", required=True)
    validated = commands.add_parser("validate")
    validated.add_argument("models", nargs="+", help="models' paths in the recovery repo")
    tested = commands.add_parser("test")
    tested.add_argument("models", nargs="+", help="models' paths in the recovery repo")
    tested.add_argument("--name", required=True, help="the recovery repo's tests/NAME/ for their scores")
    profiled = commands.add_parser("grpo-profile")
    profiled.add_argument("start")
    profiled.add_argument("extra", nargs="*", help="grpo_profile.py arguments after --")
    grpo_timed = commands.add_parser("grpo-bench")
    grpo_timed.add_argument("run", choices=sorted(GRPO_RUNS))
    grpo_timed.add_argument("--profile", action="store_true", help="the first window under torch.profiler")
    grpo_timed.add_argument("extra", nargs="*", help="grpo.py arguments after --")
    args = parser.parse_args()
    if args.command == "bench" and not BENCH_LOG_EVERY <= args.warm < args.steps:
        parser.error(f"--warm must be at least {BENCH_LOG_EVERY} (the first logged update) and below --steps")
    if args.command == "prepare":
        prepare()
    elif args.command == "bench":
        print("BENCH " + json.dumps(bench(args.steps, args.warm, args.profile, args.extra)), flush=True)
    elif args.command == "grpo-profile":
        grpo_profile(args.start, args.extra)
    elif args.command == "grpo-bench":
        print("GRPO_BENCH " + json.dumps(grpo_bench(args.run, args.extra, args.profile)), flush=True)
    elif args.command == "score":
        from huggingface_hub import hf_hub_download

        for model in args.models:
            score(Path(hf_hub_download(RUN_REPO, model, local_dir=REPO_ROOT / "runs" / "scored")),
                  args.out / model.replace("/", "__"), args.seed)
    elif args.command == "validate":
        validate(args.models)
    elif args.command == "test":
        test(args.models, args.name)
    else:
        sys.exit(segment(args.run, args.hours))


if __name__ == "__main__":
    main()
