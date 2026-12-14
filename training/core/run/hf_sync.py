#!/usr/bin/env python
"""Maintain rolling disaster-recovery checkpoints in a public HF model repo.

The trainer saves a pair every --save-every steps, often enough to bound what a preemption loses;
a pair is 37.5 GB, so while training runs only the pairs at its validation steps are uploaded.
The final sync, once the training process has exited, uploads the newest pair whatever its step.
The logs go up with each pair and on the final sync. Pruned files' storage is freed as they go (`purge_pruned`).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import time
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import RemoteEntryNotFoundError
from huggingface_hub.hf_api import RepoFile

from training.core.run.run_files import checkpoint_pairs, load_best_state

POLL_S = 60
REMOTE_KEEP = 2
STAGE_ROOT = ".hf_sync"
REMOTE_ROOT = os.environ.get("HIBIKI_HF_PREFIX", "full_run").strip("/")
if not REMOTE_ROOT or ".." in REMOTE_ROOT.split("/"):
    raise ValueError("HIBIKI_HF_PREFIX must be a non-empty relative repository path")
STAGED_PAIR = re.compile(r"checkpoint_step(\d+)$")
STAGED_BEST = re.compile(r"best_step(\d+)$")
RUN_METADATA = ("run_config.json", "train_args.json")
RUN_ARTIFACTS = (
    "train_log.jsonl",
    "val_log.jsonl",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sync rolling recovery checkpoints to a public HF model repo."
    )
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("repo", help="Existing public model repo as owner/name.")
    parser.add_argument(
        "--watch-pid",
        type=int,
        help="Poll while this training PID lives, then sync the newest final pair and exit.",
    )
    return parser.parse_args()


def remote_path(path: str) -> str:
    return f"{REMOTE_ROOT}/{path}"


def remote_files(repo: str) -> dict[str, int]:
    """The run's files under its prefix with their sizes, from the tree listing, which pages
    through any repo: `model_info`'s siblings stop at 10,000 files, and past that a run's own
    uploads never verify."""
    prefix = f"{REMOTE_ROOT}/"
    try:
        items = list(HfApi().list_repo_tree(repo, path_in_repo=REMOTE_ROOT, recursive=True))
    except RemoteEntryNotFoundError:  # nothing uploaded under the prefix yet
        return {}
    return {item.path.removeprefix(prefix): item.size for item in items if isinstance(item, RepoFile)}


def remote_pairs(files: dict[str, int]) -> list[int]:
    models = {
        int(match.group(1))
        for path in files
        if (match := re.fullmatch(r"checkpoints/model_step(\d+)\.safetensors", path))
    }
    trainers = {
        int(match.group(1))
        for path in files
        if (match := re.fullmatch(r"checkpoints/trainer_step(\d+)\.pt", path))
    }
    return sorted(models & trainers)


def remote_best_steps(files: dict[str, int]) -> list[int]:
    models = {
        int(match.group(1))
        for path in files
        if (match := re.fullmatch(r"best/best_step(\d+)\.safetensors", path))
    }
    markers = {
        int(match.group(1))
        for path in files
        if (match := re.fullmatch(r"best/best_step(\d+)\.json", path))
    }
    return sorted(models & markers)


def staged_pair_matches(files: dict[str, int], stage: Path, step: int) -> bool:
    model = stage / f"model_step{step:06d}.safetensors"
    trainer = stage / f"trainer_step{step:06d}.pt"
    return (
        files.get(f"checkpoints/{model.name}") == model.stat().st_size
        and files.get(f"checkpoints/{trainer.name}") == trainer.stat().st_size
    )


def staged_best_matches(files: dict[str, int], stage: Path, step: int) -> bool:
    model = stage / f"best_step{step:06d}.safetensors"
    marker = stage / "best.json"
    return (
        files.get(f"best/{model.name}") == model.stat().st_size
        and files.get(f"best/best_step{step:06d}.json") == marker.stat().st_size
    )


def stage_files(run_dir: Path, kind: str, step: int, sources: tuple[Path, ...]) -> Path:
    root = run_dir / STAGE_ROOT
    root.mkdir(exist_ok=True)
    target = root / f"{kind}_step{step:06d}"
    if target.is_dir():
        return target
    temp = root / f".{target.name}.tmp"
    if temp.exists():
        shutil.rmtree(temp)
    temp.mkdir()
    try:
        for source in sources:
            os.link(source, temp / source.name)
        temp.replace(target)
    except BaseException:
        shutil.rmtree(temp, ignore_errors=True)
        raise
    return target


def remove_stage(path: Path) -> None:
    # Renamed first: a kill mid-removal leaves a .tmp that clean_staging removes, never a stage
    # missing a file.
    temporary = path.with_name(f".{path.name}.tmp")
    shutil.rmtree(temporary, ignore_errors=True)
    path.replace(temporary)
    shutil.rmtree(temporary)


def clean_staging(run_dir: Path) -> None:
    root = run_dir / STAGE_ROOT
    if not root.is_dir():
        return
    for path in root.glob(".*.tmp"):
        shutil.rmtree(path)


def upload_pair(repo: str, stage: Path, step: int) -> None:
    model = stage / f"model_step{step:06d}.safetensors"
    trainer = stage / f"trainer_step{step:06d}.pt"
    remote_model = f"checkpoints/{model.name}"
    remote_trainer = f"checkpoints/{trainer.name}"
    print(f"Uploading recovery checkpoint step {step}...", flush=True)
    api = HfApi()
    api.upload_file(
        path_or_fileobj=model,
        path_in_repo=remote_path(remote_model),
        repo_id=repo,
        commit_message=f"Upload recovery model step {step}",
    )
    # The trainer is the pair's commit marker: publish it only after the model.
    api.upload_file(
        path_or_fileobj=trainer,
        path_in_repo=remote_path(remote_trainer),
        repo_id=repo,
        commit_message=f"Upload recovery trainer step {step}",
    )
    files = remote_files(repo)
    expected = {remote_model: model.stat().st_size, remote_trainer: trainer.stat().st_size}
    if any(files.get(path) != size for path, size in expected.items()):
        raise RuntimeError(f"remote checkpoint verification failed for step {step}")
    remove_stage(stage)
    print(f"Synced recovery checkpoint step {step}.", flush=True)


def upload_best(repo: str, stage: Path, step: int) -> None:
    model = stage / f"best_step{step:06d}.safetensors"
    marker = stage / "best.json"
    remote_model = f"best/{model.name}"
    remote_marker = f"best/best_step{step:06d}.json"
    print(f"Uploading best checkpoint step {step}...", flush=True)
    api = HfApi()
    api.upload_file(
        path_or_fileobj=model,
        path_in_repo=remote_path(remote_model),
        repo_id=repo,
        commit_message=f"Upload best model step {step}",
    )
    api.upload_file(
        path_or_fileobj=marker,
        path_in_repo=remote_path(remote_marker),
        repo_id=repo,
        commit_message=f"Upload best metadata step {step}",
    )
    files = remote_files(repo)
    expected = {
        remote_model: model.stat().st_size,
        remote_marker: marker.stat().st_size,
    }
    if any(files.get(path) != size for path, size in expected.items()):
        raise RuntimeError(f"remote best-checkpoint verification failed for step {step}")
    remove_stage(stage)
    print(f"Synced best checkpoint step {step}.", flush=True)


def prune_remote_pairs(repo: str, model_keep: int = REMOTE_KEEP) -> bool:
    files = remote_files(repo)
    complete = remote_pairs(files)
    keep_trainers = set(complete[-REMOTE_KEEP:])
    latest = complete[-1] if complete else -1
    completed_models = sorted(
        int(match.group(1))
        for path in files
        if (match := re.fullmatch(r"checkpoints/model_step(\d+)\.safetensors", path))
        and int(match.group(1)) <= latest
    )
    keep_models_set = keep_trainers | set(completed_models[-max(REMOTE_KEEP, model_keep):])
    trainer_deletes: list[str] = []
    model_deletes: list[str] = []
    for path in files:
        trainer_match = re.fullmatch(r"checkpoints/trainer_step(\d+)\.pt", path)
        model_match = re.fullmatch(r"checkpoints/model_step(\d+)\.safetensors", path)
        if trainer_match and int(trainer_match.group(1)) not in keep_trainers:
            trainer_deletes.append(path)
        if model_match and int(model_match.group(1)) not in keep_models_set:
            model_deletes.append(path)
    # Remove trainer commit markers first so interruption leaves no usable-looking orphan.
    if trainer_deletes:
        HfApi().delete_files(
            repo, [remote_path(path) for path in trainer_deletes],
            commit_message="Prune old recovery trainers",
        )
    if model_deletes:
        HfApi().delete_files(
            repo, [remote_path(path) for path in model_deletes],
            commit_message="Prune old recovery models",
        )
    return bool(trainer_deletes or model_deletes)


def prune_remote_best(repo: str) -> bool:
    files = remote_files(repo)
    complete = remote_best_steps(files)
    keep = complete[-1] if complete else None
    marker_deletes: list[str] = []
    model_deletes: list[str] = []
    for path in files:
        marker = re.fullmatch(r"best/best_step(\d+)\.json", path)
        model = re.fullmatch(r"best/best_step(\d+)\.safetensors", path)
        if marker and int(marker.group(1)) != keep:
            marker_deletes.append(path)
        if model and int(model.group(1)) != keep:
            model_deletes.append(path)
    if marker_deletes:
        HfApi().delete_files(
            repo,
            [remote_path(path) for path in marker_deletes],
            commit_message="Prune old best metadata",
        )
    if model_deletes:
        HfApi().delete_files(
            repo,
            [remote_path(path) for path in model_deletes],
            commit_message="Prune old best models",
        )
    return bool(marker_deletes or model_deletes)


def purge_pruned(repo: str) -> None:
    """Free the storage of the run's deleted files. A deleted file's LFS object stays in the repo
    and counts against the account's storage: pruned pairs had grown the recovery repo to 5.5 TB
    for 1.7 TB of files by 2026-11-22, when the Hub refused every upload. Only objects first pushed
    under this run's prefix go, and only those no file on main still holds (a promoted best is its
    pair's model byte for byte, and another run may hold the same bytes)."""
    api = HfApi()
    # Objects first, then the tree: a file committed in between is in the tree, its object kept.
    prefix = f"{REMOTE_ROOT}/"
    objects = [obj for obj in api.list_lfs_files(repo) if obj.filename.startswith(prefix)]
    tree = api.list_repo_tree(repo, recursive=True)
    files = [item for item in tree if isinstance(item, RepoFile)]
    # A stored file listed without its LFS hash would look dead: refuse rather than delete it.
    unhashed = [item.path for item in files if item.xet_hash is not None and item.lfs is None]
    if unhashed:
        raise RuntimeError(f"{len(unhashed)} files list a Xet hash but no LFS hash: {unhashed[:3]}")
    live = {item.lfs.sha256 for item in files if item.lfs is not None}
    dead = [obj for obj in objects if obj.file_oid not in live]
    if dead:
        # Old commits keep their pointers: no history rewrite under other runs' concurrent commits.
        api.permanently_delete_lfs_files(repo, dead, rewrite_history=False)
        freed_gb = sum(obj.size for obj in dead) / 1e9
        print(f"Freed {len(dead)} pruned objects, {freed_gb:.1f} GB.", flush=True)


def sync_run_metadata(run_dir: Path, repo: str, files: dict[str, int]) -> None:
    api = HfApi()
    for name in RUN_METADATA:
        source = run_dir / name
        if not source.is_file():
            continue
        destination = f"metadata/{name}"
        if files.get(destination) == source.stat().st_size:
            continue
        api.upload_file(
            path_or_fileobj=source,
            path_in_repo=remote_path(destination),
            repo_id=repo,
            commit_message=f"Upload run metadata {name}",
        )
        if remote_files(repo).get(destination) != source.stat().st_size:
            raise RuntimeError(f"remote run metadata verification failed for {name}")


def compact_artifact_paths(run_dir: Path) -> list[Path]:
    return [run_dir / name for name in RUN_ARTIFACTS if (run_dir / name).is_file()]


def sync_run_artifacts(run_dir: Path, repo: str) -> None:
    paths = compact_artifact_paths(run_dir)
    if not paths:
        return
    # Snapshot logs before uploading: the trainer appends to train_log.jsonl during upload_folder,
    # so verifying against live files in run_dir would spuriously fail on size mismatch.
    root = run_dir / STAGE_ROOT
    root.mkdir(exist_ok=True)
    stage = root / ".artifacts.tmp"
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir()
    try:
        staged: list[tuple[Path, str, int]] = []
        for path in paths:
            relative = path.relative_to(run_dir).as_posix()
            copy = stage / relative
            shutil.copy2(path, copy)
            staged.append((copy, relative, copy.stat().st_size))
        HfApi().upload_folder(
            folder_path=stage,
            path_in_repo=remote_path("artifacts"),
            repo_id=repo,
            allow_patterns=[relative for _, relative, _ in staged],
            commit_message="Upload training logs",
        )
        files = remote_files(repo)
        mismatches = {
            relative: (size, files.get(f"artifacts/{relative}"))
            for _, relative, size in staged
            if files.get(f"artifacts/{relative}") != size
        }
        if mismatches:
            raise RuntimeError(f"remote training-log verification failed: {mismatches}")
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    print(f"Synced {len(paths)} training logs.", flush=True)


def upload_cadence(run_dir: Path) -> int:
    """The steps whose pairs are uploaded during training: the run's validation cadence."""
    config = run_dir / "run_config.json"
    if not config.is_file():
        return 0
    values = json.loads(config.read_text(encoding="utf-8"))
    return int(values["val_every"] or values["save_every"])


def keep_models(run_dir: Path) -> int:
    """How many newest completed model weights to keep on the Hub: at least REMOTE_KEEP, or the
    run's `keep_checkpoints` when larger (so a preempted decay branch still has its last models
    for checkpoint averaging)."""
    config = run_dir / "run_config.json"
    if not config.is_file():
        return REMOTE_KEEP
    values = json.loads(config.read_text(encoding="utf-8"))
    return max(REMOTE_KEEP, int(values.get("keep_checkpoints", 0)))


def sync_once(run_dir: Path, repo: str, final: bool) -> None:
    clean_staging(run_dir)
    files = remote_files(repo)
    sync_run_metadata(run_dir, repo, files)
    files = remote_files(repo)
    uploaded = set(remote_pairs(files))
    local_pairs = checkpoint_pairs(run_dir)
    stage_root = run_dir / STAGE_ROOT
    staged_paths = list(stage_root.iterdir()) if stage_root.is_dir() else []
    staged_pairs = {
        int(match.group(1)): path
        for path in staged_paths
        if (match := STAGED_PAIR.fullmatch(path.name))
    }
    for step, stage in list(staged_pairs.items()):
        if step in uploaded and staged_pair_matches(files, stage, step):
            remove_stage(stage)
            del staged_pairs[step]
        elif step in uploaded:
            uploaded.remove(step)
    remote_latest = max(uploaded, default=-1)
    cadence = upload_cadence(run_dir)
    wanted = [
        pair
        for pair in local_pairs
        if pair[0] > remote_latest and (final or (cadence and pair[0] % cadence == 0))
    ]
    newest_pair = max([*staged_pairs, *(pair[0] for pair in wanted)], default=None)
    for step, stage in staged_pairs.items():
        if step != newest_pair or step < remote_latest:
            remove_stage(stage)
    uploaded_pair = newest_pair is not None and newest_pair > remote_latest
    if uploaded_pair:
        stage = staged_pairs.get(newest_pair)
        if stage is None:
            _, model, trainer = next(pair for pair in wanted if pair[0] == newest_pair)
            stage = stage_files(run_dir, "checkpoint", newest_pair, (model, trainer))
        upload_pair(repo, stage, newest_pair)
    pruned = prune_remote_pairs(repo, keep_models(run_dir))

    files = remote_files(repo)
    uploaded_best = set(remote_best_steps(files))
    staged_paths = list(stage_root.iterdir()) if stage_root.is_dir() else []
    staged_best = {
        int(match.group(1)): path
        for path in staged_paths
        if (match := STAGED_BEST.fullmatch(path.name))
    }
    for step, stage in list(staged_best.items()):
        if step in uploaded_best and staged_best_matches(files, stage, step):
            remove_stage(stage)
            del staged_best[step]
        elif step in uploaded_best:
            uploaded_best.remove(step)
    remote_best = max(uploaded_best, default=-1)
    local_best = load_best_state(run_dir)
    candidates = [*staged_best]
    if local_best is not None and int(local_best["step"]) > remote_best:
        candidates.append(int(local_best["step"]))
    newest_best = max(candidates, default=None)
    for step, stage in staged_best.items():
        if step != newest_best or step < remote_best:
            remove_stage(stage)
    if newest_best is not None and newest_best > remote_best:
        stage = staged_best.get(newest_best)
        if stage is None:
            assert local_best is not None and int(local_best["step"]) == newest_best
            model = run_dir / str(local_best["model"])
            stage = stage_files(
                run_dir, "best", newest_best, (model, run_dir / "best.json")
            )
        upload_best(repo, stage, newest_best)
    pruned = prune_remote_best(repo) or pruned
    # The logs go up with each pair too: a machine lost without its final sync (a preempted cloud container) then
    # keeps every validation before the pair, and the resumed run validates the pair's own step again.
    if final or uploaded_pair:
        sync_run_artifacts(run_dir, repo)
    # The final sync also frees what an interrupted prune or the logs it replaced left behind,
    # after the logs' upload, so a failed purge never keeps them off the Hub.
    if pruned or final:
        purge_pruned(repo)


def process_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def validate_run_identity(run_dir: Path, repo: str) -> None:
    local = run_dir / "run_id.json"
    if not local.is_file():
        raise RuntimeError("missing local run_id.json")
    remote = Path(hf_hub_download(repo, remote_path("run.json")))
    if remote.read_bytes() != local.read_bytes():
        raise RuntimeError("local run identity does not match the disaster-recovery repo")


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    if not run_dir.is_dir():
        raise FileNotFoundError(f"run directory does not exist: {run_dir}")
    info = HfApi().model_info(args.repo)
    if info.private:
        raise RuntimeError("disaster-recovery model repo must be public")
    validate_run_identity(run_dir, args.repo)

    if args.watch_pid is None:
        sync_once(run_dir, args.repo, final=True)
        return

    failures = 0
    while process_alive(args.watch_pid):
        try:
            sync_once(run_dir, args.repo, final=False)
            failures = 0
        except Exception as exc:  # noqa: BLE001 - retry transient network failures during training
            failures += 1
            if failures == 3:
                raise RuntimeError("checkpoint sync failed three consecutive times") from exc
            print(f"Sync failed, will retry: {exc}", flush=True)
        time.sleep(POLL_S)

    for attempt in range(1, 4):
        try:
            sync_once(run_dir, args.repo, final=True)
            return
        except Exception as exc:  # noqa: BLE001 - give the final upload bounded retries
            if attempt == 3:
                raise
            print(f"Final sync failed ({attempt}/3), will retry: {exc}", flush=True)
            time.sleep(POLL_S)


if __name__ == "__main__":
    main()
