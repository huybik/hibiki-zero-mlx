"""Audio measures of the rows the curation's pre-audio gates keep (`curate.py`), for its gates that
need the audio ([curation](../../docs/agent-memory/curation.md#audio)), on CUDA or MPS:

    python -m training.curation.curate_audio --root /workspace/curate --curation curation-40k.parquet
        [--corpora en_speech vivoice pho giga yodas ...] [--shards CORPUS=N ...] [--only REGEX] [--workers N]
        [--under-s S] [--device cuda|mps] [--ane]

For each shard (the EN-VI dataset's at `EN_VI_REVISION`, its English recording and its VieNeu
Vietnamese; a tranche shard's segments part, its recording, and its voiced part, `en_audio` of a
Vietnamese source, VoxCPM2's English in the first tranche and VieNeu's in the 40k sources, `vi_audio`
of yodas_en, VieNeu's Vietnamese), parquets `<root>/<corpus>/<shard>[.<n>].parquet`, a row per id
with both clips:

    real_bw_hz, tts_bw_hz  real recording's bandwidth as Mimi hears it (`audio.bandwidth`);
                           `tts_bw_hz` is null (48 kHz TTS is not gated on bandwidth)
    speaker_sim            cosine of WeSpeaker embeddings of the two clips' speech (`voice_scores`)
    real_hnr_db, tts_hnr_db
                           each clip's harmonics-to-noise ratio (`audio.hnr.hnr_db`); `real_hnr_db`
                           and `real_bw_hz` are null for `NEVER_TARGET` corpora (GigaSpeech 2, PhoAudiobook)
    halves_sim             cosine of the recording's first and second half of speech: a second
                           voice in it lowers it (`curate.HALVES`: the YouTube and podcast corpora)

The 40k sources' rows serve Tier 2 alone (`curate.py anneal`), so the pass skips those it cannot
keep in the direction they train (their recording the source): Tier 1 leaves them out there, or
their CER is over Tier 2's. `--shards CORPUS=N` measures N of a corpus's shards spread evenly over
them, a sample (the 40k sources') or a profile; `--under-s S` only the rows whose recording is shorter than S (Tier
2's short turns beyond the sample).

Speed (see the curation note's Audio section):
- Skips rows dropped by `PRE_AUDIO_GATES` in BOTH directions, `tts_bw_hz` everywhere, and real
  bandwidth and HNR on `giga` and `pho` (`NEVER_TARGET = set(NOT_TARGETS)`).
- Workers ship `int16` PCM over IPC pipes (2x smaller than float32).
- On CUDA (CPU workers bound), HNR runs on the GPU (`voice_scores.hnr_db_batch`); elsewhere in the
  workers (exact 1024-point FFT).
- Embeddings from `voice_scores.pooled_stats`: length buckets (`EMBED_BUCKETS_S`), masked pooling,
  a float16 ResNet with BatchNorm folded; with `--ane` on a Mac, ~72% of the audio on the Neural
  Engine (`speaker_ane.py`) beside MPS. A HALVES recording's whole statistics are combined from its
  halves' (`DERIVE_WHOLE`), not a third pass over the same audio.
- On a Mac run it at `nice -n 10`: from ~15 up macOS puts it on the efficiency cores (workers 108
  rows/s at 19 against 402 at 10).

A rerun measures only the wanted rows the root lacks (the curation's, of the corpora asked, its gates passed, under
`--under-s`), so it resumes, and after a gate's change measures the rows it newly keeps: a shard already written gets
its missing rows in `<shard>.<n>.parquet`; a shard with no such row is not read.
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

from training.core.audio.bandwidth import bandwidth_hz
from training.core.audio.decode import Rejected, decode
from training.core.audio.hnr import hnr_db
from training.core.data import repo
from training.core.hub import read_columns, read_file
from training.core.paths import EN_VI_REPO, EN_VI_REVISION, cpu_budget, exit_with_parent, log
from training.core.scoring import voice_scores
from training.curation.curate import (
    HALVES,
    NOT_TARGETS,
    PARTS,
    PRE_AUDIO_GATES,
    SOURCES_40K,
    TRANCHE,
    VIETNAMESE,
    en_speech_shards,
    hub_files,
    over_anneal_cer,
    parts_40k,
    recording_s,
    tranche_shards,
)

CORPORA = ("en_speech", *TRANCHE, *SOURCES_40K)
EN_SPEECH = ("cv27", "libriheavy")  # the corpora of en_speech's rows (`en_speech_shards`)
# Corpora whose real recording is never a target (both GigaSpeech 2 and PhoAudiobook): skip real
# bandwidth and real HNR completely.
NEVER_TARGET = set(NOT_TARGETS)
RATE = voice_scores.RATE
MIN_SPEECH = int(voice_scores.MIN_SPEECH_S * RATE)
CHUNK = 2048  # rows embedded together
AHEAD = 3  # shards downloading at once, a stream each (a GigaSpeech 2 shard is ~0.92 GB; downloads waited only at the start at 4)
MEASURES = ["real_bw_hz", "tts_bw_hz", "speaker_sim", "real_hnr_db", "tts_hnr_db", "halves_sim"]
SCHEMA = pa.schema([("id", pa.string()), ("real_bw_hz", pa.int32()), ("tts_bw_hz", pa.int32()),
                    *((key, pa.float32()) for key in MEASURES[2:])])

# A HALVES recording's whole statistics from its halves' (`embed`); off only to check it against a pass
# over the whole recording.
DERIVE_WHOLE = True
_GPU_HNR = False  # set in worker initializer: True on CUDA so workers skip CPU HNR


def _to_i16(x: np.ndarray) -> np.ndarray:
    return np.clip(x * 32767.0, -32768.0, 32767.0).astype(np.int16)


def shards(corpus: str) -> list[str]:
    """The shards the curation reads (`curate.py`)."""
    if corpus == "en_speech":
        return en_speech_shards()
    return tranche_shards(corpus, hub_files(repo.REPO), parts_40k(corpus) if corpus in SOURCES_40K else PARTS)


def spread(names: list[str], n: int) -> list[str]:
    """`n` of `names` (all of them if fewer) spread evenly over them, the first included, each once."""
    n = min(n, len(names))
    return [names[i * len(names) // n] for i in range(n)]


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


def _columns(repo_id: str, path: str, columns: list[str], revision: str | None = None) -> pa.Table:
    """`columns` of a dataset parquet read for its audio: the file downloaded whole in one stream
    (`hub.read_file`, ~3x `read_columns` on the Mac's line), then read in memory."""
    data = read_file(repo_id, path, revision, repo.an_token())
    return pq.read_table(pa.BufferReader(data), columns=columns)


def read_shard(corpus: str, name: str, wanted: set[str], done: frozenset[str]) -> list[tuple[str, bytes, bytes]]:
    """(id, recording's bytes, TTS clip's bytes) of each row with both that is `wanted` and not `done`."""
    if corpus == "en_speech":
        t = _columns(EN_VI_REPO, name, ["id", "en_audio", "vi_audio"], EN_VI_REVISION)
        real, tts = t["en_audio"], t["vi_audio"]
    else:
        segments = _columns(repo.REPO, f"{corpus}/segments/{name}", ["id", "audio"])
        if not segments.num_rows:  # a tar without captions (yodas 0077): its voiced part's columns are typed null
            return []
        part = "vi_audio" if repo.SOURCES[corpus].lang == "en" else "en_audio"
        voiced = _columns(repo.REPO, f"{corpus}/{part}/{name}", ["id", part])
        if not segments["id"].equals(voiced["id"]):
            raise RuntimeError(f"{corpus}/{part}/{name} does not hold the segments' rows in their order")
        t, real, tts = segments, segments["audio"], voiced[part]
    rows = zip(t["id"].to_pylist(), real.combine_chunks().field("bytes").to_pylist(),
               tts.combine_chunks().field("bytes").to_pylist(), strict=True)
    return [row for row in rows if row[1] and row[2] and row[0] in wanted and row[0] not in done]


def measure(row: tuple[str, bytes, bytes]):
    """Worker: decode both clips, compute real bandwidth (when needed) and CPU HNR (when `_GPU_HNR`
    is False), and return int16 speech slices for GPU embedding (plus raw 16 kHz int16 slices for
    GPU HNR when `_GPU_HNR` is True)."""
    row_id, real_bytes, tts_bytes = row
    empty = np.zeros(0, dtype=np.int16)
    try:
        real, real_rate = decode(real_bytes)
        tts, tts_rate = decode(tts_bytes)
    except Rejected as exc:
        log(f"{row_id}: {exc}; its measures left null")
        return row_id, None, None, None, empty, empty, empty, empty
    real16 = soxr.resample(real, real_rate, RATE).astype(np.float32) if real_rate != RATE else np.asarray(real, np.float32)
    tts16 = soxr.resample(tts, tts_rate, RATE).astype(np.float32) if tts_rate != RATE else np.asarray(tts, np.float32)
    real_speech, tts_speech = voice_scores.speech(real16), voice_scores.speech(tts16)
    never_target = row_id.split("/")[0] in NEVER_TARGET
    real_bw = None if never_target else bandwidth_hz(real, real_rate)
    if _GPU_HNR:
        real_hnr = None if never_target else np.nan
        tts_hnr = np.nan
        real_raw = empty if (never_target or len(real_speech) < MIN_SPEECH) else _to_i16(real16)
        tts_raw = empty if len(tts_speech) < MIN_SPEECH else _to_i16(tts16)
    else:
        tts_hnr = hnr_db(tts16) if len(tts_speech) >= MIN_SPEECH else np.nan
        real_hnr = None if never_target else (hnr_db(real16) if len(real_speech) >= MIN_SPEECH else np.nan)
        real_raw = tts_raw = empty
    return row_id, real_bw, real_hnr, tts_hnr, _to_i16(real_speech), _to_i16(tts_speech), real_raw, tts_raw


def cosine(a: np.ndarray, b: np.ndarray, ok: np.ndarray, taken: np.ndarray) -> pa.Array:
    """Row-wise cosine of unit embeddings a and b where `ok`, NaN elsewhere (under a second of
    speech), null where not `taken` (a measure of no use)."""
    out = np.full(len(a), np.nan, dtype=np.float32)
    out[ok] = np.sum(a[ok] * b[ok], axis=1)
    return pa.array(out, mask=~taken)


def embed(measured: list[tuple], device: str, gpu_hnr: bool, ane=None) -> pa.Table:
    """The chunk's measures. The speaker embeddings are taken in one call (`voice_scores.pooled_stats`)
    of each row's TTS clip and recording, and in HALVES of the recording's two halves: there, when
    both halves have a second of speech, the whole recording's statistics are its halves' combined
    (`voice_scores.combine`) instead of a third pass over the same audio (29% of GigaSpeech 2's)."""
    n = len(measured)
    clips: list[np.ndarray] = []
    at = np.full((n, 4), -1, dtype=np.int64)  # clips' places: recording, TTS clip, first and second half
    derived = np.zeros(n, dtype=bool)  # the recording's statistics combined from its halves'
    halves_taken = np.zeros(n, dtype=bool)

    def add(row: int, kind: int, clip: np.ndarray) -> None:
        if len(clip) >= MIN_SPEECH:
            at[row, kind] = len(clips)
            clips.append(clip)

    for row, (row_id, _, _, _, real, tts, _, _) in enumerate(measured):
        add(row, 1, tts)
        if row_id.split("/")[0] in HALVES:
            halves_taken[row] = True
            half = len(real) // 2
            add(row, 2, real[:half])
            add(row, 3, real[half:])
            if DERIVE_WHOLE and at[row, 2] >= 0 and at[row, 3] >= 0:
                derived[row] = True
                continue
        add(row, 0, real)
    stats = voice_scores.pooled_stats(clips, device, ane=ane)
    lengths = np.array([len(clip) for clip in clips], dtype=np.int64)
    real_stats = np.zeros((n, stats.shape[1]), dtype=np.float32)
    direct = at[:, 0] >= 0
    real_stats[direct] = stats[at[direct, 0]]
    if derived.any():
        h1, h2 = at[derived, 2], at[derived, 3]
        steps = voice_scores.steps(lengths)
        real_stats[derived] = voice_scores.combine(stats[h1], steps[h1], stats[h2], steps[h2])
    # A row with no clip of a kind points at row 0, masked out below; one zero row when no clip at all.
    unit = voice_scores.head(stats) if len(stats) else np.zeros((1, 256), dtype=np.float32)
    pick = lambda kind: unit[np.maximum(at[:, kind], 0)]  # noqa: E731
    real_ok, tts_ok = direct | derived, at[:, 1] >= 0
    real_emb = voice_scores.head(real_stats)
    speaker_sim = cosine(real_emb, pick(1), real_ok & tts_ok, np.ones(n, dtype=bool))
    halves_sim = cosine(pick(2), pick(3), (at[:, 2] >= 0) & (at[:, 3] >= 0), halves_taken)

    if gpu_hnr:
        hnr_clips, hnr_slots = [], []
        real_hnr_vals: list[float | None] = [m[2] for m in measured]
        tts_hnr_vals: list[float | None] = [m[3] for m in measured]
        for row, (_, _, r_hnr, _, _, _, r_raw, t_raw) in enumerate(measured):
            if r_hnr is not None and len(r_raw) >= MIN_SPEECH:
                hnr_slots.append((0, row))
                hnr_clips.append(r_raw)
            if len(t_raw) >= MIN_SPEECH:
                hnr_slots.append((1, row))
                hnr_clips.append(t_raw)
        if hnr_clips:
            vals = voice_scores.hnr_db_batch(hnr_clips, device)
            for (kind, row), val in zip(hnr_slots, vals, strict=True):
                if kind == 0:
                    real_hnr_vals[row] = float(val)
                else:
                    tts_hnr_vals[row] = float(val)
    else:
        real_hnr_vals = [m[2] for m in measured]
        tts_hnr_vals = [m[3] for m in measured]

    return pa.table({
        "id": [m[0] for m in measured],
        "real_bw_hz": pa.array([m[1] for m in measured], pa.int32()),
        "tts_bw_hz": pa.nulls(n, pa.int32()),
        "speaker_sim": speaker_sim,
        "real_hnr_db": pa.array(real_hnr_vals, pa.float32()),
        "tts_hnr_db": pa.array(tts_hnr_vals, pa.float32()),
        "halves_sim": halves_sim,
    }, SCHEMA)


class Stream:
    """Every shard's rows measured, a chunk of CHUNK rows at a time, in order: two chunks stay queued
    on the workers across shards' ends, so they measure on while a chunk is embedded, and no more
    than two chunks' clips wait in memory. Shards download AHEAD at a time."""

    def __init__(self, plan: list[tuple[str, str, frozenset[str]]], wanted: set[str], pool: ProcessPoolExecutor,
                 readers: ThreadPoolExecutor):
        self.plan, self.wanted, self.pool, self.readers = plan, wanted, pool, readers
        self.hub_s = 0.0  # time spent waiting on a download

    def read(self, item: tuple[str, str, frozenset[str]]) -> Future:
        corpus, name, done = item
        return self.readers.submit(read_shard, corpus, name, self.wanted, done)

    def __iter__(self) -> Iterator[tuple[tuple[str, str, frozenset[str]], bool, list[tuple]]]:
        """(the shard, whether this is its last chunk, the chunk's measured rows)."""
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


def interleave(plan: list[tuple[str, str, frozenset[str]]]) -> list[tuple[str, str, frozenset[str]]]:
    """The plan with the shards measured before (for the few rows their measures lack: a median 53 of
    PhoAudiobook's ~1,270 after the gates' audit) spread evenly among the new ones: a revisit downloads
    its whole shard's audio and embeds little, so in a run of them the pass waits on the Hub, and
    between new shards their downloads overlap the embedding. Each corpus's shards keep their order."""
    fresh = [item for item in plan if not item[2]]
    again = [item for item in plan if item[2]]
    if not fresh or not again:
        return plan
    out, taken = [], 0
    for k, item in enumerate(fresh, 1):
        out.append(item)
        due = len(again) * k // len(fresh)
        out += again[taken:due]
        taken = due
    return out


def worker(gpu_hnr: bool) -> None:
    """A worker's start: it exits with the pass, and on Linux takes only CPU time no other process
    wants (SCHED_IDLE). The process feeding the GPU then never waits on its own workers."""
    global _GPU_HNR
    _GPU_HNR = gpu_hnr
    exit_with_parent()
    if hasattr(os, "SCHED_IDLE"):
        os.sched_setscheduler(0, os.SCHED_IDLE, os.sched_param(0))


def main() -> None:
    # pyarrow's default pool (mimalloc on macOS) keeps what it frees (6 shard reads: 234 MB to 1.7 GB);
    # the system pool hands it to malloc, which curate_mac.sh sets to return it.
    pa.set_memory_pool(pa.system_memory_pool())
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--curation", type=Path, required=True,
                        help="curate.py's table: rows dropped by pre-audio gates in BOTH directions are skipped, "
                             "and the 40k sources' rows Tier 2 cannot keep in the direction they train")
    parser.add_argument("--corpora", nargs="+", choices=CORPORA, default=list(CORPORA))
    parser.add_argument("--shards", nargs="+", default=[], metavar="CORPUS=N",
                        help="N shards of CORPUS spread evenly over its shards (a sample or a profile)")
    parser.add_argument("--only", help="a regex a shard's name must match (a profile)")
    parser.add_argument("--under-s", type=float,
                        help="measure only rows whose recording is shorter than this many seconds")
    parser.add_argument("--workers", type=int, default=max(1, int(cpu_budget()) - 2))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--ane", action="store_true",
                        help="on a Mac (--device mps): run most speaker embeddings on the Neural Engine (speaker_ane.py)")
    args = parser.parse_args()
    counts = {corpus: int(n) for corpus, n in (item.split("=") for item in args.shards)}
    if unknown := set(counts) - set(args.corpora):
        parser.error(f"--shards names corpora --corpora lacks: {sorted(unknown)}")
    gpu_hnr = torch_device_type(args.device) == "cuda"
    gates = pq.read_table(args.curation, columns=["id", "corpus", "cer", "vi_en", "en_vi", "en_s", "vi_s"])
    pre = pa.array(sorted(PRE_AUDIO_GATES))
    both_dropped = pc.and_(
        pc.is_in(gates["vi_en"].cast(pa.string()), pre),
        pc.is_in(gates["en_vi"].cast(pa.string()), pre),
    ).to_numpy(zero_copy_only=False)
    row_corpus = gates["corpus"].to_numpy(zero_copy_only=False)
    left_out = {column: pc.is_valid(gates[column]).to_numpy(zero_copy_only=False) for column in ("vi_en", "en_vi")}
    trained_out = np.where(np.isin(row_corpus, VIETNAMESE), left_out["vi_en"], left_out["en_vi"])
    tier2_out = np.isin(row_corpus, SOURCES_40K) & (
        trained_out | over_anneal_cer(row_corpus, gates["cer"].to_numpy(zero_copy_only=False)))
    too_long = recording_s(gates) >= args.under_s if args.under_s else np.zeros(len(row_corpus), dtype=bool)
    # Rows of the shards the curation lacks are never measured, so no rerun waits on them; en_speech's rows are
    # its sources'.
    named = [name for corpus in args.corpora for name in (EN_SPEECH if corpus == "en_speech" else (corpus,))]
    wanted = set(gates["id"].filter(pa.array(np.isin(row_corpus, named) & ~(both_dropped | tier2_out | too_long)))
                 .to_pylist())
    plan = []
    with ThreadPoolExecutor(64) as checks:  # id reads are latency-bound: 16 planned 1,330 shards in ~24 min
        for corpus in args.corpora:
            names = [name for name in shards(corpus) if not args.only or re.search(args.only, name)]
            if corpus in counts:
                names = spread(names, counts[corpus])
            done = [frozenset(pc.unique(pa.concat_arrays([pq.read_table(path, columns=["id"])["id"].combine_chunks()
                                                          for path in paths.values()])).to_pylist()) if paths else None
                    for paths in (written(args.root, corpus, name) for name in names)]
            ids = checks.map(lambda name: shard_ids(corpus, name), names)
            todo = [(corpus, name, shard_done or frozenset()) for name, shard_done, shard in zip(names, done, ids)
                    if any(row in wanted and row not in (shard_done or ()) for row in shard)]
            plan += todo
    plan = interleave(plan)
    log(f"{len(plan)} shards to measure ({sum(bool(item[2]) for item in plan)} for rows their measures lack), "
        f"{args.workers} workers, {len(wanted):,} rows wanted, gpu_hnr={gpu_hnr}")
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("fork"),
                             initializer=worker, initargs=(gpu_hnr,)) as pool:
        pool.submit(int).result()
        ane = None
        if args.ane:
            from training.core.scoring.speaker_ane import SpeakerANE

            ane = SpeakerANE()
        with ThreadPoolExecutor(AHEAD) as readers:
            run(plan, wanted, pool, readers, args.root, args.device, gpu_hnr, ane)


def torch_device_type(device: str) -> str:
    import torch

    return torch.device(device).type


def run(plan: list[tuple[str, str, frozenset[str]]], wanted: set[str], pool: ProcessPoolExecutor, readers: ThreadPoolExecutor,
        root: Path, device: str, gpu_hnr: bool, ane=None) -> None:
    stream, parts = Stream(plan, wanted, pool, readers), defaultdict(list)
    began, rows, embed_s = time.time(), 0, 0.0
    for (corpus, name, _), last, measured in stream:
        start = time.time()
        parts[corpus, name].append(embed(measured, device, gpu_hnr, ane))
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
