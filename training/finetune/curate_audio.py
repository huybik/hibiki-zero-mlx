"""Audio measures of the rows the curation's text gates keep (`curate.py`), for its gates that need
the audio ([curation](../../docs/agent-memory/curation.md#audio)), on a CUDA box:

    python -m training.finetune.curate_audio --root /workspace/curate --curation curation.parquet
        [--corpora en_speech vivoice pho giga] [--shards N] [--workers N]

For each shard (the EN-VI dataset's at `EN_VI_REVISION`, its English recording and its VieNeu
Vietnamese; a tranche shard's segments and en_audio parts, its Vietnamese recording and its VoxCPM2
English), parquets `<root>/<corpus>/<shard>[.<n>].parquet`, a row per id with both clips:

    real_bw_hz, tts_bw_hz  each clip's bandwidth as Mimi hears it (`audio.bandwidth`)
    speaker_sim            cosine of WeSpeaker embeddings of the two clips' speech (`voice_scores`)
    real_hnr_db, tts_hnr_db
                           each clip's harmonics-to-noise ratio (`voice_scores.hnr_db`): either
                           is a target one way
    halves_sim             cosine of the recording's first and second half of speech: a second
                           voice in it lowers it

NaN where a clip (or a half) has under a second of speech; null where a measure has no use, so
was not taken: a GigaSpeech 2 recording's bandwidth and HNR (it is never a target), and the halves
of a corpus with one reader a recording (`curate.HALVES`); every measure of a row whose clip does
not decode (`measure`). A rerun measures only the rows the
root lacks, so it resumes, and after a gate's change measures the rows it newly keeps: a shard
already written gets its missing rows in `<shard>.<n>.parquet` (`shard_ids`). Shards download (`hub.read_columns`) a few ahead; each row's clips are decoded
and measured in a worker process, and their embeddings taken in batches on the GPU while the
workers measure the next rows.
`HF_TOKEN_AN` in the environment (the tranche repo is gated).
"""
from __future__ import annotations

import argparse
import multiprocessing
import os
import re
import time
from collections import defaultdict, deque
from collections.abc import Iterator
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import soxr

from training.audio.bandwidth import bandwidth_hz
from training.audio.decode import Rejected, decode
from training.finetune import voice_scores
from training.finetune.curate import (HALVES, NOT_TARGETS, TEXT_GATES, TRANCHE, en_speech_shards, hub_files,
                                      tranche_shards)
from training.hub import read_columns
from training.paths import EN_VI_REPO, EN_VI_REVISION, cpu_budget, exit_with_parent, log
from training.tranche import repo

CORPORA = ("en_speech", *TRANCHE)
NEVER_TARGET = {corpus for corpus, why in NOT_TARGETS.items() if why == "noisy target"}
RATE = voice_scores.RATE
MIN_SPEECH = int(voice_scores.MIN_SPEECH_S * RATE)
CHUNK = 2048  # rows embedded together (~8,000 clips, ~2 GB)
AHEAD = 4  # shards downloading at once, a stream each (a GigaSpeech 2 shard is ~3 GB)
MEASURES = ["real_bw_hz", "tts_bw_hz", "speaker_sim", "real_hnr_db", "tts_hnr_db", "halves_sim"]
SCHEMA = pa.schema([("id", pa.string()), ("real_bw_hz", pa.int32()), ("tts_bw_hz", pa.int32()),
                    *((key, pa.float32()) for key in MEASURES[2:])])


def shards(corpus: str) -> list[str]:
    """The shards the curation reads (`curate.py`)."""
    return en_speech_shards() if corpus == "en_speech" else tranche_shards(corpus, hub_files(repo.REPO))


def shard_ids(corpus: str, name: str) -> list[str]:
    """A shard's ids, from its id column alone."""
    if corpus == "en_speech":
        return read_columns(EN_VI_REPO, name, ["id"], EN_VI_REVISION, repo.an_token())["id"].to_pylist()
    return read_columns(repo.REPO, f"{corpus}/segments/{name}", ["id"], token=repo.an_token())["id"].to_pylist()


def written(root: Path, corpus: str, name: str) -> dict[int, Path]:
    """The measures `run` wrote of a shard, by number: `<stem>.parquet` 0, `<stem>.<n>.parquet` n
    (whole names: GigaSpeech 2's `1` must not take `10`'s)."""
    stem = Path(name).stem
    pattern = re.compile(rf"{re.escape(stem)}(?:\.(\d+))?\.parquet")
    return {int(match.group(1) or 0): path for path in (root / corpus).glob(f"{stem}*.parquet")
            if (match := pattern.fullmatch(path.name))}


def read_shard(corpus: str, name: str, skip: set[str], done: frozenset[str]) -> list[tuple[str, bytes, bytes]]:
    """(id, recording's bytes, TTS clip's bytes) of each row with both that is in neither `skip`
    nor `done`."""
    if corpus == "en_speech":
        t = read_columns(EN_VI_REPO, name, ["id", "en_audio", "vi_audio"], EN_VI_REVISION, repo.an_token())
        real, tts = t["en_audio"], t["vi_audio"]
    else:
        token = repo.an_token()
        segments = read_columns(repo.REPO, f"{corpus}/segments/{name}", ["id", "audio"], token=token)
        voiced = read_columns(repo.REPO, f"{corpus}/en_audio/{name}", ["id", "en_audio"], token=token)
        if not segments["id"].equals(voiced["id"]):
            raise RuntimeError(f"{corpus}/en_audio/{name} does not hold the segments' rows in their order")
        t, real, tts = segments, segments["audio"], voiced["en_audio"]
    rows = zip(t["id"].to_pylist(), real.combine_chunks().field("bytes").to_pylist(),
               tts.combine_chunks().field("bytes").to_pylist(), strict=True)
    return [row for row in rows if row[1] and row[2] and row[0] not in skip and row[0] not in done]


def measure(row: tuple[str, bytes, bytes]
            ) -> tuple[str, int | None, int | None, float | None, float | None, np.ndarray, np.ndarray]:
    """Worker: a row's bandwidths, each clip's HNR (NaN under a second of speech; None for a
    recording NEVER_TARGET), and the speech of the recording and of the TTS clip, at 16 kHz, to
    embed. A clip the cache builds reject (`decode.Rejected`) gives its row no measure and no
    speech: written so, it is not tried again, and its target meets `curate`'s clarity gate (no
    cache holds it)."""
    row_id, real_bytes, tts_bytes = row
    try:
        real, real_rate = decode(real_bytes)
        tts, tts_rate = decode(tts_bytes)
    except Rejected as exc:
        log(f"{row_id}: {exc}; its measures left null")
        nothing = np.zeros(0, dtype=np.float32)
        return row_id, None, None, None, None, nothing, nothing
    real16 = soxr.resample(real, real_rate, RATE).astype(np.float32)
    tts16 = soxr.resample(tts, tts_rate, RATE).astype(np.float32)
    real_speech, tts_speech = voice_scores.speech(real16), voice_scores.speech(tts16)
    tts_hnr = voice_scores.hnr_db(tts16) if len(tts_speech) >= MIN_SPEECH else np.nan
    if row_id.split("/")[0] in NEVER_TARGET:
        real_bw = real_hnr = None
    else:
        real_bw = bandwidth_hz(real, real_rate)
        real_hnr = voice_scores.hnr_db(real16) if len(real_speech) >= MIN_SPEECH else np.nan
    return row_id, real_bw, bandwidth_hz(tts, tts_rate), real_hnr, tts_hnr, real_speech, tts_speech


def cosine(embeddings: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise cosine of the embeddings at indices a and b: NaN where either is -1 (under a
    second), null where either is -2 (not taken)."""
    out = np.full(len(a), np.nan, dtype=np.float32)
    ok = (a >= 0) & (b >= 0)
    out[ok] = np.sum(embeddings[a[ok]] * embeddings[b[ok]], axis=1)
    return pa.array(out, mask=(a == -2) | (b == -2))


def embed(measured: list[tuple], device: str) -> pa.Table:
    """The chunk's measures, the embeddings of each row's recording, TTS clip and (in HALVES) the
    recording's two halves taken in one call (`voice_scores.embeddings`), those under a second
    left out."""
    clips, index = [], np.full((len(measured), 4), -1, dtype=np.int64)
    for row, (row_id, *_, real, tts) in enumerate(measured):
        half = len(real) // 2
        kinds = (real, tts, real[:half], real[half:]) if row_id.split("/")[0] in HALVES else (real, tts)
        index[row, len(kinds):] = -2
        for kind, clip in enumerate(kinds):
            if len(clip) >= MIN_SPEECH:
                index[row, kind] = len(clips)
                clips.append(clip)
    vectors = voice_scores.embeddings(clips, device) if clips else np.zeros((0, 256), np.float32)
    return pa.table({
        "id": [m[0] for m in measured],
        "real_bw_hz": pa.array([m[1] for m in measured], pa.int32()),
        "tts_bw_hz": pa.array([m[2] for m in measured], pa.int32()),
        "speaker_sim": cosine(vectors, index[:, 0], index[:, 1]),
        "real_hnr_db": pa.array([m[3] for m in measured], pa.float32()),
        "tts_hnr_db": pa.array([m[4] for m in measured], pa.float32()),
        "halves_sim": cosine(vectors, index[:, 2], index[:, 3]),
    }, SCHEMA)


class Stream:
    """Every shard's rows measured, a chunk of CHUNK rows at a time, in order: two chunks stay queued
    on the workers across shards' ends, so they measure on while a chunk is embedded, and no more
    than two chunks' clips (~1 MB a row) wait in memory. Shards download AHEAD at a time."""

    def __init__(self, plan: list[tuple[str, str, frozenset[str]]], skip: set[str], pool: ProcessPoolExecutor,
                 readers: ThreadPoolExecutor):
        self.plan, self.skip, self.pool, self.readers = plan, skip, pool, readers
        self.hub_s = 0.0  # time spent waiting on a download

    def read(self, item: tuple[str, str, frozenset[str]]) -> Future:
        corpus, name, done = item
        return self.readers.submit(read_shard, corpus, name, self.skip, done)

    def __iter__(self) -> Iterator[tuple[tuple[str, str, frozenset[str]], bool, list[tuple]]]:
        """(the shard, whether this is its last chunk, the chunk's measured rows)."""
        # A download leaves the queue as its rows are taken, so each shard's audio (~240 MB an
        # English shard) is freed once its chunks are measured.
        reads = deque(self.read(item) for item in self.plan[:AHEAD])
        queued: deque = deque()
        for number, item in enumerate(self.plan):
            began = time.time()
            rows = reads.popleft().result()
            self.hub_s += time.time() - began
            if number + AHEAD < len(self.plan):
                reads.append(self.read(self.plan[number + AHEAD]))
            for start in range(0, max(len(rows), 1), CHUNK):
                chunk = rows[start : start + CHUNK]
                queued.append((item, start + CHUNK >= len(rows), self.pool.map(measure, chunk, chunksize=8)))
                if len(queued) > 2:
                    shard, last, measured = queued.popleft()
                    yield shard, last, list(measured)
        while queued:
            shard, last, measured = queued.popleft()
            yield shard, last, list(measured)


def worker() -> None:
    """A worker's start: it exits with the pass, and on Linux takes only CPU time no other process
    wants (SCHED_IDLE). The process feeding the GPU then never waits on its own workers: at an equal
    nice beside 17 of them it launched a batch in ~28 ms against ~20 alone, and embedded 3.5x slower."""
    exit_with_parent()
    if hasattr(os, "SCHED_IDLE"):
        os.sched_setscheduler(0, os.SCHED_IDLE, os.sched_param(0))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--curation", type=Path, required=True,
                        help="curate.py's table: the rows a text gate leaves out are not measured")
    parser.add_argument("--corpora", nargs="+", choices=CORPORA, default=list(CORPORA))
    parser.add_argument("--shards", type=int, help="at most this many shards a corpus (a profile)")
    parser.add_argument("--workers", type=int, default=max(1, int(cpu_budget()) - 2))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    gates = pq.read_table(args.curation, columns=["id", "vi_en"])
    skip = set(gates["id"].filter(pc.is_in(gates["vi_en"].cast(pa.string()), pa.array(TEXT_GATES))).to_pylist())
    plan = []
    with ThreadPoolExecutor(16) as checks:
        for corpus in args.corpora:
            names = shards(corpus)
            done = [frozenset(pc.unique(pa.concat_arrays([pq.read_table(path, columns=["id"])["id"].combine_chunks()
                                                          for path in paths.values()])).to_pylist()) if paths else None
                    for paths in (written(args.root, corpus, name) for name in names)]
            ids = checks.map(lambda item: shard_ids(corpus, item[0]) if item[1] is not None else [], zip(names, done))
            todo = [(corpus, name, shard_done or frozenset()) for name, shard_done, shard in zip(names, done, ids)
                    if shard_done is None or any(row not in skip and row not in shard_done for row in shard)]
            plan += todo[: args.shards]
    log(f"{len(plan)} shards to measure ({sum(bool(item[2]) for item in plan)} for rows their measures lack), "
        f"{args.workers} workers, {len(skip):,} rows a text gate leaves out")
    # The workers fork before the shards' downloads start and before CUDA does: a fork copies
    # neither's state half made (planning's id reads leave fsspec's IO thread, which no worker
    # uses). A forking pool starts every worker at its first task.
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("fork"), initializer=worker) as pool:
        pool.submit(int).result()
        with ThreadPoolExecutor(AHEAD) as readers:
            run(plan, skip, pool, readers, args.root, args.device)


def run(plan: list[tuple[str, str, frozenset[str]]], skip: set[str], pool: ProcessPoolExecutor, readers: ThreadPoolExecutor,
        root: Path, device: str) -> None:
    stream, parts = Stream(plan, skip, pool, readers), defaultdict(list)
    began, rows, embed_s = time.time(), 0, 0.0
    for (corpus, name, _), last, measured in stream:
        start = time.time()
        parts[corpus, name].append(embed(measured, device))
        embed_s += time.time() - start
        if not last:
            continue
        shard = parts.pop((corpus, name))
        table = pa.concat_tables(shard)
        before = written(root, corpus, name)
        out = root / corpus / f"{Path(name).stem}.{max(before) + 1}.parquet" if before else \
            root / corpus / f"{Path(name).stem}.parquet"
        out.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, out.with_suffix(".tmp"))
        out.with_suffix(".tmp").rename(out)
        rows += table.num_rows
        seconds = time.time() - began
        log(f"{corpus}/{Path(name).name}: {table.num_rows:,} rows; {rows / seconds:.0f} rows/s since the start, "
            f"of whose {seconds:.0f} s {stream.hub_s:.0f} waited on the Hub and {embed_s:.0f} embedded")


if __name__ == "__main__":
    main()
