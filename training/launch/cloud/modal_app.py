"""The 3B's SFT on Modal ([cloud-sft](../../../docs/agent-memory/cloud-sft.md)): one H100 for the trainer,
the image `h100.sh install`'s pinned env, and the volume `hibiki` for what every run reads (`box.py prepare`'s
weights/ and data/) and the cache codes a bench fetches. Each function runs `training.launch.cloud.box` in a container. Run
from the repo root with the `.env`'s HF tokens in the environment and the credits' Modal profile
(`MODAL_PROFILE=connect`):

  modal run training/launch/cloud/modal_app.py::prep                    # box.py prepare onto the volume
  modal run training/launch/cloud/modal_app.py::manifests --folders "hf://... hf://...; hf://..."  # build, push manifests
  modal run training/launch/cloud/modal_app.py::bench [--out F] [--profile N] [--extra "ARGS"]  # box.py bench, this code
  modal run training/launch/cloud/modal_app.py::grpo_bench [--run NAME] [--out F] [--profile] [--extra "ARGS"]  # grpo-bench on
                                                                  # an H200, this code
  modal run training/launch/cloud/modal_app.py::score --models "RUN/checkpoints/F ..." --out DIR [--seed N]  # eval.py, as a
                                                                  # run validates, on the recovery repo's checkpoints
  modal run training/launch/cloud/modal_app.py::measure --curation PATH --jobs "CORPUS ...[@REGEX]; ..."  # the audio pass
                                                                  # for a curation table's rows, a container a job
  modal run --detach training/launch/cloud/modal_app.py::train --run NAME --commit SHA --hours H  # H hours of a run

`train` runs `box.py segment` on a clone of the run's commit (its recovery prefix's run.json once it has one), its
fetched codes on the container's disk, until `hours` from the launch (the credits' budget): segments under Modal's
24 h timeout, each stopped by its hours spawning the next. A preempted segment restarts on the same deadline.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import modal

LOCAL_REPO = Path(__file__).resolve().parents[3] if modal.is_local() else Path("/")  # the image is built locally
ENV_ROOT = "/opt/hibiki"  # the image's checkout of h100.sh alone, and its .venv
PYTHON = f"{ENV_ROOT}/.venv/bin/python"
MOUNTED = "/root/hibiki"  # this checkout's code, mounted at each start
# The code a container runs (a copy of MOUNTED, or a clone of the run's commit), where a box keeps it: the eval sets
# name their audio by that path.
WORK = Path("/workspace/hibiki-zero")
VOL = Path("/vol")
REPO_URL = "https://github.com/huybik/live-speech"
RUN_REPO = "huybik/hibiki-zero-vi-full-sft"
SEGMENT_HOURS = 22.5  # under Modal's 24 h timeout, with the final sync's upload after it
MIN_HOURS = 1.0  # a shorter segment would spend most of itself starting (restore, compile, warm-up)

app = modal.App("hibiki-sft")
volume = modal.Volume.from_name("hibiki", create_if_missing=True)
secrets = [modal.Secret.from_local_environ(["HF_TOKEN", "HF_TOKEN_AN"])]
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "curl", "build-essential", "cmake", "pkg-config", "procps")
    .run_commands("pip install -q --upgrade 'uv>=0.9'")  # the base image's 0.7 knows only 3.14.0b3
    .add_local_file(LOCAL_REPO / "training" / "launch" / "h100.sh", f"{ENV_ROOT}/training/launch/h100.sh", copy=True)
    .run_commands(f"bash {ENV_ROOT}/training/launch/h100.sh install")
    .pip_install("huggingface_hub")  # `segment` reads a run's run.json in the image's own Python, not the .venv
    .env({"HF_HUB_DISABLE_PROGRESS_BARS": "1", "PYTHONUNBUFFERED": "1"})
)
code_image = image.add_local_dir(
    LOCAL_REPO, MOUNTED,
    ignore=[".git", ".claude", ".auto", ".ruff_cache", "**/__pycache__", "data", "weights", "runs", "translations",
            "inference/core/assets", "inference/swift", "inference/macos", "app", ".venv", ".env", "*.profraw"],
)


def link(path: Path, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.symlink_to(target, target_is_directory=True)


def workdir(commit: str | None, hub: Path) -> None:
    """WORK: a copy of the mounted checkout, or a clone at `commit`; with the image's .venv, the volume's weights/
    and data/ and the fetched cache codes under `hub`."""
    if commit:
        subprocess.run(["git", "clone", "-q", "--filter=blob:none", REPO_URL, str(WORK)], check=True)
        subprocess.run(["git", "-C", str(WORK), "checkout", "-q", commit], check=True)
    else:
        shutil.copytree(MOUNTED, WORK)
    (WORK / ".venv").symlink_to(f"{ENV_ROOT}/.venv", target_is_directory=True)
    link(WORK / "weights", VOL / "weights")
    for name in ("eval", "curation", "rirs_noises"):
        link(WORK / "data" / name, VOL / "data" / name)
    link(WORK / "data" / "hub", hub)


def box(*args: str, **kwargs) -> subprocess.CompletedProcess:
    """`python -m training.launch.cloud.box ARGS` in WORK, with the container's CPU quota as h100.sh cpus gives a box."""
    cpus = subprocess.run([PYTHON, "-c", "from training.core.paths import cpu_budget; print(max(1, int(cpu_budget())))"],
                          cwd=WORK, check=True, capture_output=True, text=True).stdout.strip()
    env = {**os.environ, "OMP_NUM_THREADS": cpus, "MAX_JOBS": cpus, "TORCHINDUCTOR_COMPILE_THREADS": cpus}
    return subprocess.run([PYTHON, "-m", "training.launch.cloud.box", *args], cwd=WORK, env=env, **kwargs)


@app.function(image=code_image, cpu=8, memory=32768, timeout=4 * 3600, volumes={VOL: volume}, secrets=secrets)
def prepare() -> None:
    workdir(None, VOL / "data" / "hub")
    box("prepare", check=True)
    volume.commit()


@app.function(image=code_image, cpu=8, memory=32768, timeout=6 * 3600, volumes={VOL: volume}, secrets=secrets)
def manifest(folders: list[str]) -> None:
    """Build and push the manifests of cache folders (`manifest.py build --push`), on the volume's hub."""
    workdir(None, VOL / "data" / "hub")
    subprocess.run([PYTHON, "-m", "training.core.data.manifest", "build", "--push", *folders], cwd=WORK, check=True)
    volume.commit()


# The audio pass: its CPU workers decode, the GPU embeds (curation.md, Audio; the embedding bound it at 136-176 rows/s
# a container on 2026-12-11, decay-data.md). The cores' limit sets its workers (`cpu_budget`).
@app.function(image=code_image, gpu="L40S", cpu=(32, 32), memory=98304, timeout=8 * 3600, volumes={VOL: volume},
              secrets=secrets)
def audio_pass(curation: str, corpora: list[str], only: str) -> None:
    """`curate_audio.py` on `corpora`'s shards (those `only` matches) for the rows of `curation`, a table on the
    volume, from the Hub's measures (curation/measures.tar), so it measures the rows they lack; the files it adds,
    even when it fails, go to the measures/ folder beside the table."""
    from huggingface_hub import hf_hub_download

    workdir(None, VOL / "data" / "hub")
    tar = hf_hub_download(RUN_REPO, "curation/measures.tar", repo_type="dataset")
    subprocess.run(["tar", "-xf", tar, "-C", "/root"], check=True)
    root = Path("/root/measures")
    before = set(root.rglob("*.parquet"))
    try:
        subprocess.run([PYTHON, "-m", "training.curation.curate_audio", "--root", str(root), "--curation",
                        str(VOL / curation), "--corpora", *corpora, *(["--only", only] if only else []),
                        "--device", "cuda"], cwd=WORK, check=True)
    finally:
        out = (VOL / curation).parent / "measures"
        for path in sorted(set(root.rglob("*.parquet")) - before):
            (out / path.parent.name).mkdir(parents=True, exist_ok=True)
            shutil.copy(path, out / path.parent.name / path.name)
        volume.commit()


@app.function(image=code_image, gpu="H100!", cpu=8, memory=65536, timeout=2 * 3600, volumes={VOL: volume},
              secrets=secrets)
def evaluate(models: list[str], seed: int, out: str) -> None:
    """`box.py score`: the recovery repo's `models` scored as a run validates, under `out` on the volume."""
    workdir(None, VOL / "data" / "hub")
    box("prepare", check=True)
    try:
        box("score", *models, "--out", str(VOL / out), "--seed", str(seed), check=True)
    finally:
        volume.commit()


@app.function(image=code_image, gpu="H100!", cpu=12, memory=81920, timeout=3600, volumes={VOL: volume},
              secrets=secrets)
def bench_run(steps: int, warm: int, profile: int, extra: list[str]) -> dict:
    workdir(None, VOL / "data" / "hub")  # the fetched codes stay for the next bench
    out = box("bench", "--steps", str(steps), "--warm", str(warm), "--profile", str(profile), "--", *extra,
              capture_output=True, text=True)
    volume.commit()
    line = next((line for line in out.stdout.splitlines() if line.startswith("BENCH ")), None)
    if line is None:
        return {"ok": False, "tail": (out.stdout + out.stderr).splitlines()[-40:]}
    return json.loads(line[6:])


# The GRPO run's GPU, the H200 it runs on (HF Jobs' h200), its 23 CPUs at most, and the host memory a GRPO run pins
# (h100.sh sizes: ~100 GiB for the 3B anchored to itself), Modal's least disk for its two pairs. The volume keeps the
# start model and the fetched codes.
@app.function(image=code_image, gpu="H200", cpu=(12, 23), memory=(110592, 196608), ephemeral_disk=512 * 1024,
              timeout=3600, volumes={VOL: volume}, secrets=secrets)
def grpo_bench_run(run: str, extra: list[str], profile: bool) -> dict:
    workdir(None, VOL / "data" / "hub")
    out = box("grpo-bench", run, *(["--profile"] if profile else []), "--", *extra, capture_output=True, text=True)
    volume.commit()
    line = next((line for line in out.stdout.splitlines() if line.startswith("GRPO_BENCH ")), None)
    if line is None:
        return {"ok": False, "tail": (out.stdout + out.stderr).splitlines()[-40:]}
    return json.loads(line[11:])


# CPU and memory as (request, limit): Modal bills the larger of the request and what the container uses, and at 16
# cores and 128 GiB reserved they would add ~40% to the H100's $4.29 an hour (pricing, 2026-12-10).
@app.function(image=image, gpu="H100!", cpu=(8, 16), memory=(65536, 196608), ephemeral_disk=800 * 1024,
              timeout=24 * 3600, volumes={VOL: volume}, secrets=secrets)
def segment(run: str, commit: str, deadline: float) -> int:
    """One segment of `run` (box.py segment) to SEGMENT_HOURS or `deadline` (Unix time), then the next while the
    deadline leaves MIN_HOURS."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError

    try:  # a started run continues on its own commit
        commit = json.loads(Path(hf_hub_download(RUN_REPO, f"{run}/run.json")).read_text())["commit"]
    except EntryNotFoundError:
        pass
    hours = min(SEGMENT_HOURS, (deadline - time.time()) / 3600)
    if hours < MIN_HOURS:
        print(f"{run}: {hours:.2f} h to its deadline, no segment", flush=True)
        return 3
    workdir(commit, Path("/root/hub"))
    status = box("segment", run, "--hours", f"{hours:.2f}").returncode
    left = (deadline - time.time()) / 3600
    print(f"segment of {run} on {commit} ended with {status}; {left:.1f} h to its deadline", flush=True)
    if status == 3 and left >= MIN_HOURS:
        segment.spawn(run, commit, deadline)
    return status


@app.local_entrypoint()
def prep() -> None:
    prepare.remote()


@app.local_entrypoint()
def manifests(folders: str) -> None:
    """`folders` space-separated, in groups split by ";", each group in a container of its own."""
    for call in [manifest.spawn(group.split()) for group in folders.split(";") if group.strip()]:
        call.get()


@app.local_entrypoint()
def measure(curation: str, jobs: str) -> None:
    """The audio pass (`audio_pass`) for the rows of `curation`, a table on the volume: `jobs` split by ";", each
    "CORPUS ...[@REGEX]" in a container of its own."""
    calls = []
    for job in filter(str.strip, jobs.split(";")):
        corpora, _, only = job.partition("@")
        calls.append(audio_pass.spawn(curation, corpora.split(), only.strip()))
    for call in calls:
        call.get()


@app.local_entrypoint()
def bench(steps: int = 300, warm: int = 100, extra: str = "", out: str = "", profile: int = 0) -> None:
    result = bench_run.remote(steps, warm, profile, extra.split())
    if out:
        Path(out).write_text(json.dumps(result, indent=1) + "\n")
    print("\n".join(result.pop("tail")))
    print(result.pop("profile", ""))
    result.pop("losses", None)
    for validation in result.pop("validations", []):
        print("validation", json.dumps(validation))
    print("bench", json.dumps(result))
    if result["ok"]:
        for key in ("frames_per_s", "s_per_step", "loss", "grad_norm", "peak_gib", "power_w", "gpu_util", "sm_mhz",
                    "batch_fill", "startup_s", "warm_s", "data_s_per_step"):
            print(f"METRIC {key}={result[key]:.6g}")


@app.local_entrypoint()
def grpo_bench(run: str = "grpo_40k", extra: str = "", out: str = "", profile: bool = False) -> None:
    result = grpo_bench_run.remote(run, extra.split(), profile)
    if out:
        Path(out).write_text(json.dumps(result, indent=1) + "\n")
    print("\n".join(result.pop("tail")))
    print(result.pop("profile", ""))
    result.pop("updates", None)
    for line in result.pop("recompiles", []):
        print("recompile", line[:400])
    for evaluation in result.pop("evaluations", []):
        print("evaluation", json.dumps(evaluation))
    print("grpo_bench", json.dumps(result))
    if result["ok"]:
        for key in ("s_per_update", "window_s", "first_window_s", "eval_s", "startup_s", "generate_s", "move_s",
                    "reward_wait_s", "old_logprob_s", "update_s", "peak_gib", "gpu_util", "power_w", "sm_mhz"):
            print(f"METRIC {key}={result[key]:.6g}")


@app.local_entrypoint()
def score(models: str, out: str, seed: int = 55) -> None:
    """`evaluate` on `models`, space-separated paths in the recovery repo."""
    evaluate.remote(models.split(), seed, out)


@app.local_entrypoint()
def train(run: str, commit: str, hours: float) -> None:
    segment.spawn(run, commit, time.time() + hours * 3600)
