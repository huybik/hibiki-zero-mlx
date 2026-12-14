"""Each cache shard's codes, brought onto the box as a run's plan reaches them.

A run plans its rows from their folders' manifests (`manifest.py`) and walks its shards a block at
a time (`streams.plan_blocks`). `Fetcher` starts this module as a child process, which downloads
the shards in the plan's order from where the run starts, checks each against its manifest's
SHA-256, writes its codes to `<folder>/.codes/<stem>.<SHA-256 prefix>.bin` (every row's [33, T]
int32 codes back to back, in row order, what `rows.Codes` reads) and drops the download. The run
moves to a block only once its codes are on disk (`Fetcher.reach`), and logs what it waits for.

Codes stay on disk as a cache for later blocks, epochs and runs while the disk holds them. The
fetcher keeps free what the run still has to write (h100.sh exports its whole need,
`HIBIKI_RUN_DISK_GIB`, less what its directory holds; at least MIN_FREE_GIB) by deleting the codes
needed furthest ahead: another plan's first, then this plan's latest, never the block the run is
in, the one before it (its last batches may still be assembling) or the next (`reach` may move
there before the fetcher looks again), its pinned shards, or what another running fetcher on the
box protects so (`.fetchers/<pid>.json`). Fetching waits for that room. A block that cannot fit
even so stops the run.

    VI-EN  folder A  [a3 a1 a4 | a2 a6 a5 | ...]       each folder's shards in a seeded order,
    EN-VI  folder B  [b2 b5 | b1 b3 | b4 ...]           interleaved by their rows' hours
    blocks           [a3 b2 a1 b5 a4][a2 b1 a6 b3 a5]... cut at BLOCK_BYTES of codes
    fetched          ^^^^^^^^^^^^^^^^^^^^^ ...           in plan order, ahead of the run
"""
from __future__ import annotations

import concurrent.futures
import contextlib
import fcntl
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from training.core.data.manifest import HUB_ROOT, CacheFolder, load_payload
from training.core.hub import read_file
from training.core.paths import log

WORKERS = 8  # shards downloading at once: one Hub connection ran 2-4 MB/s on a slow line, 8 its ~9.3 MB/s
MIN_FREE_GIB = 20.0  # kept free at least, and all that is outside h100.sh, which exports a run's need
POLL_S = 2.0  # at most between looks at the run's position; a finished download is followed sooner,
LOOP_S = 0.5  # but no sooner than this after the last look, which lists the disk and the run's directory
WAIT_LOG_S = 60.0
FETCHERS = HUB_ROOT / ".fetchers"  # each live fetcher's protected codes, <pid>.json


@dataclass(frozen=True)
class Shard:
    """A shard whose codes a run reads."""

    repo: str
    folder: str  # its folder's path in `repo`
    revision: str  # the commit its folder was listed at, which it is fetched at
    name: str  # shard_<stem>.pt
    sha256: str
    size: int  # the .pt's bytes
    rows: int  # cache rows
    codes_bytes: int

    @property
    def codes(self) -> Path:
        return HUB_ROOT / self.repo / self.folder / ".codes" / f"{Path(self.name).stem}.{self.sha256[:16]}.bin"

    def fetched(self) -> bool:
        """Whether its codes are on disk whole (a file of another size is a write a crash cut short)."""
        try:
            return self.codes.stat().st_size == self.codes_bytes
        except FileNotFoundError:
            return False

    def __str__(self) -> str:
        return f"{CacheFolder(self.repo, self.folder)}/{self.name}"


def write_codes(shard: Shard) -> None:
    """Download the shard, check it and write its codes."""
    data = read_file(shard.repo, f"{shard.folder}/{shard.name}", revision=shard.revision)
    if (digest := hashlib.sha256(data).hexdigest()) != shard.sha256:
        raise RuntimeError(f"{shard}: SHA-256 {digest}, its manifest {shard.sha256}")
    payload = load_payload(data)
    del data
    codes = [sample["codes"].reshape(-1).numpy() for sample in payload.pop("samples")]
    if len(codes) != shard.rows or sum(len(part) for part in codes) * 4 != shard.codes_bytes:
        raise RuntimeError(f"{shard} holds other rows than its manifest")
    shard.codes.parent.mkdir(parents=True, exist_ok=True)
    # Written in the fetcher's own folder (`main`), which is deleted once it is gone, so a write cut off leaves nothing.
    temporary = Path(tempfile.gettempdir()) / shard.codes.name
    with open(temporary, "wb") as handle:
        (np.concatenate(codes) if codes else np.empty(0, np.int32)).tofile(handle)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.rename(shard.codes)


class Fetcher:
    """The child process that fetches a plan's codes (`run`), and the run's side: where its plan
    is (`reach`) and waiting for codes. `blocks` index `shards`; position p is block p mod
    len(blocks) (an epoch replays them), from `start` (a resume's) up to `end`; `pinned` shards
    (validation's) come first and stay."""

    def __init__(self, shards: list[Shard], blocks: list[list[int]], start: int, end: int, pinned: list[Shard],
                 state_dir: Path):
        self.shards = list(dict.fromkeys(shards + pinned))
        number = {shard: index for index, shard in enumerate(self.shards)}
        self.blocks = [[number[shards[index]] for index in block] for block in blocks]
        self.pinned = [number[shard] for shard in dict.fromkeys(pinned)]
        self.state_dir = state_dir
        state_dir.mkdir(parents=True, exist_ok=True)
        plan = {"shards": [asdict(shard) for shard in self.shards], "blocks": self.blocks, "pinned": self.pinned,
                "end": end, "parent": os.getpid()}
        (state_dir / "fetch.json").write_text(json.dumps(plan))
        self._low = start
        self._high = start
        self._position(start, start)
        # Its own process group, which `close` ends with its downloads (curl).
        self.process = subprocess.Popen([sys.executable, "-m", "training.core.data.fetch", str(state_dir)],
                                        start_new_session=True)

    def _position(self, low: int, high: int) -> None:
        temporary = self.state_dir / ".fetch_position.tmp"
        temporary.write_text(f"{low} {high}")
        temporary.rename(self.state_dir / "fetch_position")

    def _wait(self, indices: list[int], what: str) -> None:
        started = logged = time.time()
        while missing := [index for index in indices if not self.shards[index].fetched()]:
            if self.process.poll() is not None:
                raise RuntimeError(f"the fetcher exited with code {self.process.returncode} (its error is in the log above)")
            if time.time() - logged >= WAIT_LOG_S:
                logged = time.time()
                log(f"[fetch] waiting for {what}: {len(indices) - len(missing)} of {len(indices)} shards on disk, "
                    f"{sum(self.shards[index].codes_bytes for index in missing) / 1e9:.1f} GB to come")
            time.sleep(1.0)
        if time.time() - started >= 1.0:
            log(f"[fetch] waited {(time.time() - started) / 60:.1f} min for {what}")

    def reach(self, position: int) -> None:
        """The run is at `position`: fetch from there, and wait for its block's codes."""
        self._low = self._high = position
        self._position(position, position)
        self._wait(self.blocks[position % len(self.blocks)], f"block {position % len(self.blocks)}")

    def wait_block(self, position: int) -> None:
        """Wait for `position`'s block without advancing the eviction floor (for DataLoader prefetch)."""
        if position > self._high:
            self._high = position
            self._position(self._low, self._high)
        self._wait(self.blocks[position % len(self.blocks)], f"block {position % len(self.blocks)}")

    def advance(self, position: int) -> None:
        """The consumer has reached `position`: blocks before `position - 1` may now be evicted."""
        if position > self._low:
            self._low = position
            self._high = max(self._high, position)
            self._position(self._low, self._high)

    def reach_blocks(self, positions: list[int]) -> None:
        """Protect and wait for every block in `positions` at once (a multi-block GRPO window)."""
        unique = sorted(set(positions))
        if not unique:
            return
        self._low, self._high = unique[0], unique[-1]
        self._position(self._low, self._high)
        for position in unique:
            self._wait(self.blocks[position % len(self.blocks)], f"block {position % len(self.blocks)}")

    def wait_pinned(self) -> None:
        self._wait(self.pinned, "the pinned shards")

    def close(self) -> None:
        if self.process.poll() is None:
            os.killpg(self.process.pid, signal.SIGTERM)
            self.process.wait()


def held(directory: Path) -> int:
    """The bytes of the files under `directory`, each inode once (a run's promoted model is a hard
    link to one of its pairs), as h100.sh's preflight counts a run's own disk."""
    sizes = {}
    for root, _, names in os.walk(directory):
        for name in names:
            try:
                stat = os.lstat(os.path.join(root, name))
            except FileNotFoundError:
                continue
            sizes[(stat.st_dev, stat.st_ino)] = stat.st_size
    return sum(sizes.values())


class Stopped(Exception):
    """SIGTERM (`Fetcher.close`, a container's stop): end cleanly."""


def running(pid: str) -> bool:
    """Whether the fetcher of this PID runs: it holds its `.fetchers/<pid>.lock` for its life, and
    any exit, a kill included, releases it, so a PID come round again is never taken for it."""
    try:
        handle = os.open(FETCHERS / f"{pid}.lock", os.O_RDONLY)
    except FileNotFoundError:
        return False
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    finally:
        os.close(handle)  # which releases a lock taken here
    return False


def protected_elsewhere() -> set[Path]:
    """The codes other running fetchers on the box protect (`run`); a stopped one's record goes."""
    paths: set[Path] = set()
    for record in FETCHERS.glob("*.json"):
        if record.stem == str(os.getpid()):
            continue
        if not running(record.stem):
            record.unlink(missing_ok=True)
            continue
        with contextlib.suppress(FileNotFoundError, json.JSONDecodeError):
            paths.update(Path(path) for path in json.loads(record.read_text()))
    return paths


def run(state_dir: Path) -> None:
    """Keep the plan's codes on disk ahead of the run (`Fetcher`), until the run exits."""
    plan = json.loads((state_dir / "fetch.json").read_text())
    shards = [Shard(**item) for item in plan["shards"]]
    blocks, pinned, end, parent = plan["blocks"], plan["pinned"], plan["end"], plan["parent"]
    run_need = float(os.environ.get("HIBIKI_RUN_DISK_GIB", 0)) * 2**30  # the run's state_dir is its out-dir
    index_of = {shard.codes: index for index, shard in enumerate(shards)}
    block_of = {index: number for number, block in enumerate(blocks) for index in block}
    record = FETCHERS / f"{os.getpid()}.json"
    pool = ThreadPoolExecutor(WORKERS)
    flight: dict[int, Future] = {}  # shard: its download
    started: dict[int, float] = {}  # block: when its first shard was asked for
    pending: dict[int, set[int]] = {}  # block: its shards not yet on disk
    protecting: list[str] | None = None
    looked = 0.0
    while os.getppid() == parent:
        time.sleep(max(0.0, looked + LOOP_S - time.time()))
        looked = time.time()
        parts = (state_dir / "fetch_position").read_text().split()
        position = int(parts[0])
        high = int(parts[1]) if len(parts) > 1 else position
        for index, future in list(flight.items()):
            if future.done():
                future.result()  # a failed shard stops the fetcher, and the run at its next wait
                del flight[index]
                number = block_of.get(index)
                if number is not None and number in pending:
                    pending[number].discard(index)
                    if not pending[number]:
                        seconds = time.time() - started.pop(number)
                        size = sum(shards[member].codes_bytes for member in blocks[number])
                        log(f"[fetch] block {number} of {len(blocks)} on disk: {len(blocks[number])} shards, "
                            f"{size / 1e9:.1f} GB of codes in {seconds / 60:.1f} min ({size / 1e6 / max(seconds, 1):.1f} MB/s)")
                        del pending[number]
        # Each shard's next use: pinned ones now, then the blocks from the one before the run's on
        # (kept, not fetched: the run has left it, its last batches may still be assembling).
        upcoming: dict[int, int] = {index: -1 for index in pinned}
        for at in range(max(position - 1, 0), end):
            for index in blocks[at % len(blocks)] if blocks else ():
                upcoming.setdefault(index, at)
            if len(upcoming) == len(shards):
                break
        # What this run reads now or next (including prefetched blocks up to `high`), which no other fetcher deletes.
        mine = sorted(str(shards[index].codes) for index, use in upcoming.items() if use <= high + 1)
        if mine != protecting:
            temporary = record.with_name(f".{record.name}.tmp")
            temporary.write_text(json.dumps(mine))
            temporary.rename(record)
            protecting = mine
        others = protected_elsewhere()
        on_disk: dict[Path, int] = {}
        for path in HUB_ROOT.glob("**/.codes/*.bin"):
            with contextlib.suppress(FileNotFoundError):  # another fetcher may delete it meanwhile
                on_disk[path] = path.stat().st_size
        for index, shard in enumerate(shards):  # a write a crash cut short is fetched again
            if on_disk.get(shard.codes, shard.codes_bytes) != shard.codes_bytes:
                shard.codes.unlink(missing_ok=True)
                del on_disk[shard.codes]
        reserve = max(run_need - held(state_dir), MIN_FREE_GIB * 2**30)
        free = shutil.disk_usage(HUB_ROOT).free - sum(shards[index].size + shards[index].codes_bytes
                                                       for index in flight)
        # Codes nobody needs soon, furthest use first: another plan's, then this plan's latest.
        victims = sorted(((upcoming.get(index_of.get(path, -1), end + 1), path) for path in on_disk
                          if upcoming.get(index_of.get(path, -1), end + 1) > high and path not in others),
                         reverse=True)

        def make_room(need: float, before: int) -> bool:
            nonlocal free
            while free - need < reserve and victims and victims[0][0] > before:
                _, path = victims.pop(0)
                path.unlink(missing_ok=True)
                free += on_disk[path]
                log(f"[fetch] evicted {path.relative_to(HUB_ROOT)} ({on_disk[path] / 1e9:.2f} GB), {free / 2**30:.0f} GiB free")
            return free - need >= reserve

        make_room(0, high + 1)  # a run's checkpoints grew into the room
        missing = sorted((use, index) for index, use in upcoming.items()
                         if (use < 0 or use >= position) and index not in flight and shards[index].codes not in on_disk)
        for use, index in missing[: max(0, WORKERS - len(flight))]:
            shard = shards[index]
            if not make_room(shard.size + shard.codes_bytes, use):
                if not flight and use <= high:
                    raise RuntimeError(f"no room for {shard} ({shard.codes_bytes / 1e9:.1f} GB of codes) beside the "
                                       f"run's {reserve / 2**30:.0f} GiB, its current blocks and what other "
                                       f"runs' fetchers on the box protect")
                break
            free -= shard.size + shard.codes_bytes
            flight[index] = pool.submit(write_codes, shard)
            number = block_of.get(index)
            if number is not None and number not in pending:
                started[number] = time.time()
                pending[number] = {member for member in blocks[number] if shards[member].codes not in on_disk}
        if flight:  # back as soon as a download ends, to start the next
            concurrent.futures.wait(list(flight.values()), timeout=POLL_S,
                                    return_when=concurrent.futures.FIRST_COMPLETED)
        else:
            time.sleep(POLL_S)
    pool.shutdown(wait=False, cancel_futures=True)


def main() -> None:
    """`run`, its downloads in its own folder (`hub.read_file` writes each to a temporary file),
    which a fetcher no longer running left behind is deleted from; at the end its downloads
    (curl, in its process group) stop too."""
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

    def stop(*_: object) -> None:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)  # once: a second must not cut the cleanup short
        raise Stopped

    signal.signal(signal.SIGTERM, stop)
    pid = str(os.getpid())
    FETCHERS.mkdir(parents=True, exist_ok=True)
    lock = os.open(FETCHERS / f"{pid}.lock", os.O_RDWR | os.O_CREAT, 0o644)
    fcntl.flock(lock, fcntl.LOCK_EX)  # held for its life (`running`)
    downloads = HUB_ROOT / ".downloads"
    downloads.mkdir(parents=True, exist_ok=True)
    mine = downloads / pid
    for left in downloads.iterdir():
        # This PID's folder is a stopped fetcher's whose PID came round again (a container restart).
        if left == mine or not running(left.name):
            shutil.rmtree(left, ignore_errors=True)
    mine.mkdir()
    tempfile.tempdir = str(mine)
    code = 0
    try:
        run(Path(sys.argv[1]))
    except Stopped:
        pass
    except BaseException:
        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    os.killpg(0, signal.SIGTERM)
    shutil.rmtree(mine, ignore_errors=True)
    (FETCHERS / f"{pid}.json").unlink(missing_ok=True)
    (FETCHERS / f"{pid}.lock").unlink(missing_ok=True)
    os.killpg(0, signal.SIGTERM)  # a curl a download thread started again since
    os._exit(code)


if __name__ == "__main__":
    main()
