"""A cloud container's side of the 3B's SFT, the same on Modal (`modal_app.py`) and HF Jobs (`hf_job.sh`), run from
the repo root with `h100.sh install`'s .venv ([cloud-sft](../../docs/agent-memory/cloud-sft.md)):

  python -m training.cloud.box prepare                 # weights, the start pair, curation, eval sets, noise bank
  python -m training.cloud.box bench [--steps N] [--warm N] [--profile N] [-- TRAINER ARGS]
  python -m training.cloud.box segment RUN --hours H   # restore RUN from the Hub, run it for H hours, stop it

`prepare` fetches what a run reads into weights/ and data/ (a step already done is skipped): upstream's files,
the vi6k tokenizer and its init map from the recovery repo's weights/, the toggle's start built from them as
`restart.sh` builds it, the 108,000 pair of `upstream_stable` (the bench's start), the curations and the evaluation
sets from the cache repo, and the noise bank.

`bench` trains `upstream_stable`'s command from that pair (its AdamW moments too) at its constant 3e-6 and
8,192-frame updates, stops after `--steps` updates and prints one JSON line: real stream frames a second over the
updates after `--warm`, their loss and gradient norm (the same batches every time: the plan is seeded), and
`nvidia-smi` every 0.5 s. With `--profile N`, N updates after `--steps` run under torch.profiler and the line holds
their kernels.

`segment` is one provider's share of a run: the run's pair, best and logs from its recovery prefix when the Hub has
them and the run dir does not (docs/finetune.md's replacement pod), then `h100.sh run RUN` (a fresh run takes
RUNS[RUN]'s arguments, and the pair they start it from is fetched first), SIGTERM after `--hours` (the launcher's final sync uploads the newest pair). Exit 0 when the
run ended by itself, 3 when the hours ran out and the newest pair is on the Hub, 1 when it is not, else the
launcher's status.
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

from training.paths import REPO_ROOT

RUN_REPO = "huybik/hibiki-zero-vi-full-sft"  # HIBIKI_HF_REPO, and the dataset of caches, curations, eval sets
UPSTREAM = "kyutai/hibiki-zero-3b-pytorch-bf16"
UPSTREAM_FILES = ("config.json", "hibiki-pytorch-77f82164@110.safetensors", "mimi-pytorch-e351c8d8@125.safetensors",
                  "tokenizer_spm_48k_multi6_2.model")
VI6K = ("tokenizer_spm_48k_multi6_2_vi6k.model", "tokenizer_spm_48k_multi6_2_vi6k_init.json")
PYTHON = sys.executable
STOPPED = 3  # segment's exit when its hours ran out

T, H, E = "hf://datasets/anquachdev/mimi-en-vi-speech-20k", f"hf://datasets/{RUN_REPO}", "data/eval"
COMMON = [
    "--config-path", "weights/upstream_3b_vi6k_direction/config.json", "--room-share", "0.5",
    "--val-cache-dir", f"{H}/en-vi-grounded-v2/validation", f"{H}/en-vi/en-vi-grounded-v2/validation",
    "--eval-pairs", *(f"{E}/{name}.jsonl" for name in (
        "fleurs-vi/dev", "fleurs-en/dev", "multimed-vi/select", "en-vi-val/cv27", "en-vi-val/libriheavy",
        "en-vi-val-noisy/cv27", "en-vi-val-noisy/libriheavy", "en-vi-val-en/cv27", "en-vi-val-en/libriheavy",
        "en-vi-val-en-noisy/cv27", "en-vi-val-en-noisy/libriheavy")),
    "--eval-batch-size", "256", "--keep-checkpoints", "1",
    "--bf16-adamw", "--batch-frames", "8192", "--lr", "3e-6", "--schedule", "constant",
]
# restart.sh upstream-stable's data, the bench's.
UPSTREAM_STABLE = [
    "--cache-dir", f"{T}/giga", f"{T}/pho", f"{T}/vivoice", f"{H}/en-vi/en-vi-grounded-v2-noisy/train",
    "--pair-cache-dir", f"{H}/en-vi-grounded-v2-noisy/train", f"{T}/en-vi/vivoice-noisy", f"{T}/en-vi/giga",
    f"{T}/en-vi/pho",
    "--repeat-cache-dir", f"{H}/en-vi-grounded-v2-noisy/train", f"{T}/en-vi/vivoice-noisy",
    "--curation", "data/curation/curation.parquet", *COMMON, "--seed", "53",
]
BENCH_LOG_EVERY = 10  # the bench's timing starts where the update logged at --warm ended


def from_pair(run: str, step: int) -> list[str]:
    """A fresh run's start from `run`'s pair at `step`, its model and AdamW moments, under weights/ at their path in
    the recovery repo (`fetch_start` brings them)."""
    return ["--model-weight", f"weights/{run}/checkpoints/model_step{step:06d}.safetensors",
            "--optimizer-state", f"weights/{run}/checkpoints/trainer_step{step:06d}.pt"]


FROM_START = from_pair("upstream_stable", 108000)  # the bench's start, and the 40k continuation's
BENCH = UPSTREAM_STABLE + FROM_START + [
    "--warmup-fraction", "0", "--max-steps", "100000", "--val-every", "0", "--save-every", "0", "--log-every",
    str(BENCH_LOG_EVERY)]
# The 40k caches beside the curated first data (upstream-sft.md#decision).
DATA_40K = [
    "--cache-dir", f"{T}/giga", f"{T}/pho", f"{T}/vivoice", f"{H}/en-vi/en-vi-grounded-v2-noisy/train",
    f"{T}/yodas", f"{T}/yodas_more", f"{T}/yodas2", f"{T}/vietspeech", f"{T}/en-vi/yodas_en",
    "--pair-cache-dir", f"{H}/en-vi-grounded-v2-noisy/train", f"{T}/en-vi/vivoice-noisy", f"{T}/en-vi/giga",
    f"{T}/en-vi/pho", f"{T}/en-vi/yodas", f"{T}/en-vi/yodas_more", f"{T}/en-vi/yodas2", f"{T}/en-vi/vietspeech",
    f"{T}/yodas_en",
    "--curation", "data/curation/curation-40k.parquet",
]
# The first data's repeat folders: English from Common Voice and Libriheavy, Vietnamese from vivoice (333 h).
REPEAT_FIRST = ["--repeat-cache-dir", f"{H}/en-vi-grounded-v2-noisy/train", f"{T}/en-vi/vivoice-noisy"]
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
    "upstream_40k_rep": DATA_40K + REPEAT_FIRST + [f"{T}/en-vi/yodas", f"{T}/en-vi/yodas_more", f"{T}/en-vi/yodas2"]
    + COMMON + from_pair("upstream_40k", 45000) + ["--warmup-fraction", "0", "--epochs", "1", "--seed", "54"],
}


def fetch_start(arguments: list[str]) -> None:
    """The pair a run's arguments start it from (`from_pair`), from the recovery repo, unless weights/ has it."""
    from huggingface_hub import hf_hub_download

    for flag in ("--model-weight", "--optimizer-state"):
        path = Path(arguments[arguments.index(flag) + 1])
        if not (REPO_ROOT / path).is_file():
            hf_hub_download(RUN_REPO, path.relative_to("weights").as_posix(), local_dir=REPO_ROOT / "weights")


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
        hub([PYTHON, "-m", "training.finetune.direction", "--weight", vi6k, "--out-dir", str(toggle)])
    snapshot_download(RUN_REPO, repo_type="dataset", local_dir=REPO_ROOT / "data",
                      allow_patterns=["curation/*.parquet", "eval/**"])
    from training.audio.augment import fetch_bank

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
runpy.run_module("training.finetune.train", run_name="__main__", alter_sys=True)
"""


def bench(steps: int, warm: int, profile: int, extra: list[str]) -> dict:
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,power.limit", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    out = Path(tempfile.mkdtemp(prefix="bench-"))
    log, profiled = out / "bench.log", out / "profile.txt"
    entry = ["-c", PROFILER, str(steps + 1), str(profile), str(profiled)] if profile else ["-m", "training.finetune.train"]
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


def segment(run: str, hours: float) -> int:
    restore(run)
    fresh = not (REPO_ROOT / "runs" / run / "run_id.json").is_file()
    if fresh:
        if run not in RUNS:
            raise SystemExit(f"{run} is on no recovery prefix and has no arguments in RUNS")
        fetch_start(RUNS[run])
    env = {**os.environ, "HIBIKI_HF_REPO": RUN_REPO}
    launcher = subprocess.Popen(["bash", "training/h100.sh", "run", run, *(RUNS[run] if fresh else [])],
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
    return launcher.returncode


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
    args = parser.parse_args()
    if args.command == "bench" and not BENCH_LOG_EVERY <= args.warm < args.steps:
        parser.error(f"--warm must be at least {BENCH_LOG_EVERY} (the first logged update) and below --steps")
    if args.command == "prepare":
        prepare()
    elif args.command == "bench":
        print("BENCH " + json.dumps(bench(args.steps, args.warm, args.profile, args.extra)), flush=True)
    else:
        sys.exit(segment(args.run, args.hours))


if __name__ == "__main__":
    main()
