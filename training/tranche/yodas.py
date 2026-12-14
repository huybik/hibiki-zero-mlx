#!/usr/bin/env python
"""YODAS3 as tranche sources (`ingest segments yodas`, its Vietnamese; `ingest segments yodas_en`, its English): rows
cut from its videos at their captions' word times, transcribed by Qwen3-ASR
([tranche-yodas](../../docs/agent-memory/tranche-yodas.md)).

Each audio tar of `espnet/yodas3.1`'s data/<lang> (~550 videos, ~157 h, a <video>.json and <video>.webm
each) is downloaded while the one before it is cut. A video's captions are YouTube's ASR: unpunctuated
and often wrong, but timed word by word. So they only place the rows: runs of words no more than
RUN_GAP_S apart and with no tag ("[âm nhạc]", "[Music]") between them, the longest first up to the source's CAP_S a
video (a longer run cut at a pause), are decoded alone and cut into rows of ROW_S at the quietest point of the widest
pause between two words, a SHORT_SHARE of the cuts to SHORT_S-ROW_S[0] instead; a run too short for one, a turn of
SHORT_S or more, is a row whole. Every row is heard by
the ASR server (`asr.Client`, its language detected; a video's other rows only if one of a few probe rows is heard in
the source's language), whose transcript becomes the row's `text`; its CER against the caption (`asr.cer`, in the
source's language) is the row's check. Written per tar, both pushed in one commit as they come:
  <root>/<source>/segments/<tar>.parquet   the segments' schema (repo.SCHEMA); doc the video, speaker none
  <root>/<source>/asr_<lang>/<tar>.parquet the transcript again (asr_<lang>), its language, its CER against the
                                           caption (the gates' `cer`, as every source's asr_vi), the video's
                                           estimated bandwidth (bandwidth_hz) and the row's level spread
                                           (spread_db: its loud and quiet frames apart, a clean recording's
                                           pauses far below its speech), for the clean-target gate
keeping the rows the source's gate passes (`filters.GATES` at its `max_cer`, the caption standing as the transcript).
"""
from __future__ import annotations

import argparse
import io
import json
import math
import random
import re
import subprocess
import tarfile
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterator
from concurrent.futures import (
    FIRST_COMPLETED,
    Future,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    wait,
)
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from typing import NamedTuple

import numpy as np

from training.core.data.repo import log

RATE = 24_000  # Mimi's rate: the rows are stored at it
# Rows are cut to these lengths: 16 s keeps a row's English (~1.2x the Vietnamese, VieNeu ~12% slower) under the
# trainer's 280 frames, where 22.4 s lost 18.8% of the pilot's VieNeu rows, and leaves long rows room for their delay
# (docs/upstream_3b_plan/01_data_and_curation.md, §4.1).
ROW_S = (5.0, 16.0)
SHORT_S = 2.0  # a run shorter than a row, a turn on its own between pauses or tags, is kept whole from this long (plan, 2)
# Whole short runs are ~1% of a tar's hours (YODAS3 en 0000: 0.42 of 40.4 h), so this share of the cuts in a longer run
# ends a row of SHORT_S to ROW_S[0] at its widest pause: 0.3 gave 9.4% (en 0001) and 9.6% (vi 0024) of the hours under
# 5 s, so 0.35 for the plan's 10-15%.
SHORT_SHARE = 0.35
# A video's rows at most: many voices and topics rather than a few long videos. Vietnamese is scarce (YODAS3's tars
# 0023-0079 hold ~2,860 h of caption runs under 20 min a video, ~4,400 h under 60), English plentiful.
# `yodas_more` takes what `yodas` left of the same tars (TAKEN_FROM): runs past its cap, each video's to 10 h.
CAP_S = {"yodas": 3600.0, "yodas_en": 1200.0, "yodas_more": 36000.0}
TAKEN_FROM = {"yodas_more": "yodas"}  # the source whose rows' spans a source leaves alone
TAKEN_PAD_S = 0.5  # a word starting this close before a taken span is the span's
PIECE_S = 1200.0  # a run is decoded and cut at most this long at a time: an hours-long livestream run held 15+ GB
PIECE_PAUSE_S = 1.0  # a piece ends at a pause this long where it can, room for both rows' tail and lead windows
RUN_GAP_S = 2.0  # word starts further apart end a run
MIN_PAUSE_S = 0.33  # a cut needs this between two word starts: a word's own length (~0.29 s at 3.4 syllables/s) plus a gap
WORD_S = 0.2  # a cut's window starts this long after the earlier word's start
LEAD_S = (0.5, 0.02)  # a run's first row starts at the quietest point this long before to just before its first word
TAIL_S = (0.25, 1.2)  # its last row ends at the quietest point this long after its last word starts
FRAME, HOP = 480, 240  # 20 ms energy frames, 10 ms apart, at RATE
SEEK_S = 1.0  # a run's audio is decoded from this long before its span: the Opus decoder settles within 80 ms of a seek
TAG = re.compile(r"^\s*(\[[^\]]*\]\s*)+$")  # "[âm nhạc]", "[tiếng cười]", "[ __ ]": no speech, or censored
MAX_TAG_SHARE = 0.2  # videos whose cues are more often tags are music, not speech
IN_FLIGHT = 2  # videos queued per cutting process
ASR_IN_FLIGHT = 512  # the server's batch (`restart.sh asr-ingest`'s --max-num-seqs)
PROBE_ROWS = 3  # a video's rows heard first, spread over it: its others only if one is in the source's language
PUSHES = 4  # commits uploading at once
# The Hub takes 128 commits an hour per repo, the tranche's stages' together: YODAS2's shards come every ~20 s, so
# a commit holds every shard written since the last, at most one every PUSH_EVERY_S.
PUSH_EVERY_S = 300
# Shards fetching at once, ahead of the one cut: a YODAS2 shard (~1.5 GB) took one aria2c ~17-20 s, as long as its
# cutting and hearing (data-40k.md#state).
FETCHES = 2
ASR_TRIES = 3  # the server drops an idle keep-alive connection now and then: sent again at once


def caption(meta: dict) -> tuple[list[tuple[float, str]], list[float], float]:
    """A video's caption words as (start in seconds, word), the starts of its tags, and the share of
    its cues that are tags alone (a censored word inside a spoken cue splits its run, but is speech)."""
    words, tags, cues, tag_cues = [], [], meta["transcript"] or [], 0
    for cue in cues:
        if TAG.match(cue["text"]):
            tags.append(cue["start"] / 1000)
            tag_cues += 1
        for w in cue.get("words") or []:
            t, word = (cue["start"] + w["t"]) / 1000, w["w"].strip()
            if TAG.match(word):
                tags.append(t)
            elif word:
                words.append((t, word))
    words.sort(key=lambda w: w[0])
    return words, sorted(tags), tag_cues / max(len(cues), 1)


def runs_of(words: list[tuple[float, str]], tags: list[float], gap: float = RUN_GAP_S) -> list[list[tuple[float, str]]]:
    """The caption's runs: words no more than `gap` apart with no tag between them."""
    runs, k = [], 0
    for i, (t, w) in enumerate(words):
        while k < len(tags) and tags[k] <= t:
            k += 1
        tag_between = i and k > 0 and tags[k - 1] > words[i - 1][0]
        if not runs or t - words[i - 1][0] > gap or tag_between:
            runs.append([])
        runs[-1].append((t, w))
    return runs


def capped(run: list[tuple[float, str]], room: float) -> tuple[list[tuple[float, str]], float | None]:
    """A run of more than `room` seconds (a livestream can be hours of unbroken words) cut before the
    last word after a pause that keeps it within room (or the first such word past it), and the
    start of that word, which bounds the run's end; a shorter run whole, with no bound."""
    t0 = run[0][0]
    if run[-1][0] - t0 <= room:
        return run, None
    pauses = [j for j in range(1, len(run)) if run[j][0] - run[j - 1][0] >= MIN_PAUSE_S]
    within = [j for j in pauses if run[j][0] - t0 <= room]
    j = within[-1] if within else pauses[0] if pauses else None
    return (run, None) if j is None else (run[:j], run[j][0])


def untaken(runs: list[list[tuple[float, str]]], taken: list[tuple[float, float]]
            ) -> tuple[list[list[tuple[float, str]]], list[tuple[float, float]]]:
    """The runs' words outside the spans another source already cut from the video (`taken`, sorted, apart), each
    run broken where a span falls and into pieces of at most PIECE_S, with each piece's bounds (lo, hi) from the
    spans around it: its rows may not reach into a taken span."""
    from bisect import bisect_right

    starts, ends = [a for a, _ in taken], [b for _, b in taken]
    out, limits = [], []

    def emit(words: list[tuple[float, str]]) -> None:
        while words:
            room = words[0][0] + PIECE_S
            fits = [j for j in range(1, len(words)) if words[j][0] <= room]
            if words[-1][0] <= room or not fits:
                piece = words
            else:  # the last pause of PIECE_PAUSE_S within reach, else the widest
                gaps = [(words[j][0] - words[j - 1][0], j) for j in fits]
                wide = [j for gap, j in gaps if gap >= PIECE_PAUSE_S]
                piece = words[:wide[-1] if wide else max(gaps)[1]]
            i = bisect_right(starts, piece[0][0]) - 1  # the last span starting before it
            k = bisect_right(starts, piece[-1][0])  # the first span starting after it
            out.append(piece)
            limits.append((ends[i] if i >= 0 else 0.0, starts[k] if k < len(starts) else math.inf))
            words = words[len(piece):]

    for run in runs:
        part = []
        for t, w in run:
            i = bisect_right(starts, t + TAKEN_PAD_S) - 1
            if i >= 0 and t <= ends[i]:  # in a taken span
                emit(part)
                part = []
            elif part and i >= 0 and starts[i] > part[-1][0]:  # a span between this word and the one before
                emit(part)
                part = [(t, w)]
            else:
                part.append((t, w))
        emit(part)
    return out, limits


def quietest(pcm: np.ndarray, off: float, a: float, b: float) -> float:
    """The middle of the quietest 20 ms frame between a and b seconds of pcm, audio from `off` seconds."""
    if b <= a:  # the window's bound comes first (the next run starts within it): cut there
        return b
    i, j = max(0, int((a - off) * RATE)), min(len(pcm), int((b - off) * RATE))
    if j - i < FRAME:
        return (a + b) / 2
    n = (j - i - FRAME) // HOP + 1
    frames = pcm[i:i + (n - 1) * HOP + FRAME]
    energy = np.lib.stride_tricks.sliding_window_view(frames, FRAME)[::HOP]
    return off + (i + int((energy ** 2).mean(axis=1).argmin()) * HOP + FRAME // 2) / RATE


def cut_run(pcm: np.ndarray, off: float, run: list[tuple[float, str]], lo: float, hi: float,
            row_s: tuple[float, float], rng: random.Random) -> list[tuple[float, float, str]]:
    """One run's rows (start, end, caption words) within [lo, hi], from its audio pcm (from `off`
    seconds): each ends at the widest pause that leaves it row_s long (a SHORT_SHARE of them, drawn
    from rng, SHORT_S to row_s[0] long where such a pause is in reach), preferring cuts that strand
    no tail shorter than a row."""
    start = max(0.0, off, quietest(pcm, off, max(lo, run[0][0] - LEAD_S[0]), run[0][0] - LEAD_S[1]))
    end = quietest(pcm, off, run[-1][0] + TAIL_S[0], min(hi, run[-1][0] + TAIL_S[1]))
    t = [w[0] for w in run]

    def widest(s: float, i0: int, a: float, b: float) -> int | None:
        """The word a row from s, a to b seconds long, ends before: the widest pause in reach."""
        best, best_score = None, -1.0
        for j in range(i0 + 1, len(run)):  # a cut before word j falls in [t[j - 1] + WORD_S, t[j]]
            if t[j - 1] + WORD_S - s > b:
                break
            pause = t[j] - t[j - 1]
            if pause < MIN_PAUSE_S or t[j - 1] + WORD_S - s < a or t[j] - s > b:
                continue
            score = pause - (1.0 if 0 < end - t[j] < row_s[0] else 0.0)
            if score > best_score:
                best, best_score = j, score
        return best

    rows, s, i0 = [], start, 0
    while True:
        if end - s <= row_s[1]:
            if end - s >= row_s[0]:
                rows.append((s, end, " ".join(w for _, w in run[i0:])))
            return rows
        best = widest(s, i0, SHORT_S, row_s[0]) if row_s[0] > SHORT_S and rng.random() < SHORT_SHARE else None
        if best is None:
            best = widest(s, i0, *row_s)
        if best is None:  # no pause in reach: skip to the next one and start a row there
            nxt = next((j for j in range(i0 + 1, len(run)) if t[j] - s > row_s[1] and t[j] - t[j - 1] >= MIN_PAUSE_S), None)
            if nxt is None:
                return rows
            s, i0 = quietest(pcm, off, t[nxt - 1] + WORD_S, t[nxt]), nxt
            continue
        c = quietest(pcm, off, t[best - 1] + WORD_S, t[best])
        rows.append((s, c, " ".join(w for _, w in run[i0:best])))
        s, i0 = c, best


def decode(container, stream, a: float, b: float) -> tuple[np.ndarray, float]:
    """A video's audio from SEEK_S before a to just past b seconds, mono at RATE, and the time its
    first sample is at: only the chosen runs are decoded, not the hours of video around them.
    Resampled by soxr: PyAV's AudioResampler starts a thread per host CPU, as training.core.audio.decode says."""
    import soxr

    container.seek(int(max(0.0, a - SEEK_S) / stream.time_base), stream=stream)
    chunks, off = [], None
    for frame in container.decode(stream):
        off = frame.time if off is None else off
        chunks.append(frame.to_ndarray())
        if frame.time > b:
            break
    if not chunks:
        return np.zeros(0, np.float32), a
    pcm = np.concatenate(chunks, axis=-1)
    pcm = pcm.mean(axis=0) if pcm.shape[0] > 1 else pcm[0]
    return soxr.resample(pcm, stream.codec_context.sample_rate, RATE).astype(np.float32, copy=False), off


def spread_db(clip: np.ndarray) -> float:
    """A clip's spread between its loud and quiet 20 ms frames, dB (the 95th minus the 10th percentile of their
    levels), as VieNeu's denoiser gate measures a reference (`engine.level_spread`)."""
    n = len(clip) // FRAME
    if n < 2:
        return 0.0
    db = 10 * np.log10(np.square(clip[: n * FRAME].reshape(n, FRAME), dtype=np.float64).mean(axis=1) + 1e-12)
    lo, hi = np.percentile(db, [10, 95])
    return round(float(hi - lo), 2)


def video_rows(source: str, tar: str, index: int, meta: dict, webm: bytes, row_s: tuple[float, float],
               taken: list[tuple[float, float]] | None = None) -> tuple[list[dict], str]:
    """A video's rows, each with its Ogg Opus (`audio`), the 16 kHz WAV the ASR hears (`wav`) and its quality
    columns (`bandwidth_hz`, `spread_db`), and why it gives none ("" when it gives some); with `taken`, only from
    the caption outside those spans (`untaken`). In a cutting process."""
    import av

    from training.core.audio.decode import encode_opus
    from training.tranche.asr import wav_16k

    words, tags, tag_share = caption(meta)
    if not words:
        return [], "no caption words"
    if tag_share > MAX_TAG_SHARE:
        return [], "music"
    runs = runs_of(words, tags)  # every run bounds its neighbours' rows, the short ones too
    limits = None
    if taken is not None:
        runs, limits = untaken(runs, taken)
    span = lambda r: r[-1][0] - r[0][0] + TAIL_S[0]  # noqa: E731 - a run's length at the least
    usable = [k for k, r in enumerate(runs) if span(r) >= SHORT_S]
    if not usable:
        return [], "no run long enough"
    # The longest runs first, until the video's cap.
    cap = CAP_S[source]
    order = sorted(usable, key=lambda k: runs[k][0][0] - runs[k][-1][0])
    chosen, total = {}, 0.0  # run index -> the run, cut to the cap, and the bound of its end
    for k in order:
        if total >= cap:
            break
        run, bound = capped(runs[k], cap - total + row_s[1])
        chosen[k] = run, bound
        total += run[-1][0] - run[0][0]
    cuts = []  # in time order: the runs' and each run's rows
    rng = random.Random(meta["id"])  # the short cuts' draws, the same on a rerun
    with av.open(io.BytesIO(webm)) as container:
        stream = container.streams.audio[0]
        stream.codec_context.thread_count = 1  # ffmpeg's default is a thread per host CPU
        for k in sorted(chosen):
            run, bound = chosen[k]
            # A chosen neighbour's rows reach into the gap (its tail or lead window); one never cut
            # bounds at its own words, so a short run past a tag does not take this run's last word.
            lo = runs[k - 1][-1][0] + (TAIL_S[0] if k - 1 in chosen else WORD_S) if k else 0.0
            hi = (bound if bound is not None else runs[k + 1][0][0] - (LEAD_S[0] if k + 1 in chosen else 0.0)
                  if k + 1 < len(runs) else math.inf)
            if limits:
                lo, hi = max(lo, limits[k][0]), min(hi, limits[k][1])
            pcm, off = decode(container, stream, max(lo, run[0][0] - LEAD_S[0]), min(hi, run[-1][0] + TAIL_S[1]))
            hi = min(hi, off + len(pcm) / RATE)  # a video shorter than its captions
            lengths = row_s if span(run) >= row_s[0] else (SHORT_S, row_s[1])  # a short run: one row, whole
            cuts += [(a, b, text, pcm, off) for a, b, text in cut_run(pcm, off, run, lo, hi, lengths, rng)]
    rows, kept = [], 0.0
    bandwidth = meta.get("estimated_bandwidth_hz")
    for a, b, text, pcm, off in cuts:
        if kept >= cap or len(rows) == 10_000:  # a row's seq is the video's index * 10,000 + its own
            break
        clip = pcm[int((a - off) * RATE):int((b - off) * RATE)]
        if len(clip) < SHORT_S * RATE:  # a video shorter than its captions
            continue
        kept += len(clip) / RATE
        k = len(rows)
        rows.append({"id": f"{source}/{tar}/{meta['id']}/{k:03d}", "source": source, "doc": f"{source}/{tar}/{meta['id']}",
                     "seq": index * 10_000 + k, "speaker": None, "start_s": round(a, 3), "end_s": round(b, 3),
                     "caption": text, "duration_s": round(len(clip) / RATE, 3), "source_rate": RATE,
                     "audio": {"bytes": encode_opus(clip, RATE), "path": f"{source}_{tar}_{meta['id']}_{k:03d}.opus"},
                     "wav": wav_16k(clip, RATE), "bandwidth_hz": None if bandwidth is None else int(bandwidth),
                     "spread_db": spread_db(clip)})
    return rows, "" if rows else "no row in its runs"


def download(url: str, dst: Path) -> Path:
    """aria2c over 8 connections: the 5090 box's Hub link gave one curl stream ~40 MB/s and aria2c a whole 8.5 GB tar
    in under 30 s (2026-11-28), against cutting's ~1.5-3 min a tar. Never resumed: a partial file of 8 connections has
    holes, which a resume without aria2c's control file (lost to a hard kill) would take as downloaded. With the
    tranche account's token, which a gated corpus (VietSpeech) needs, given on aria2c's stdin (its input file's
    options), never its command line: a failed run's traceback printed it (2026-11-30)."""
    from training.core.data.repo import an_token

    if dst.exists():  # left by a run that stopped before cutting it: only a whole download is renamed to dst
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + ".part")
    for stale in (part, part.with_name(part.name + ".aria2")):
        stale.unlink(missing_ok=True)
    subprocess.run(["aria2c", "-q", "-x8", "-s8", "--file-allocation=none", "--max-tries=20", "--retry-wait=5",
                    "-d", str(part.parent), "-i", "-"], check=True,
                   input=f"{url}\n  out={part.name}\n  header=Authorization: Bearer {an_token()}\n", text=True)
    part.replace(dst)
    return dst


def hear_video(rows: list[dict], language: str, hearer, pool: ThreadPoolExecutor) -> list[Future]:
    """A video's rows' clips heard (`asr.Client.hear`, the language detected) in `pool`, a future per
    row. PROBE_ROWS of them, spread over the video, go first; the others only once one of those is
    heard in `language`, else their futures give None: a video captioned as Vietnamese but spoken in
    Thai (7.5% of YODAS3 vi tar 0000's rows) costs the ASR its probes, not all its rows."""
    wavs = [row.pop("wav") for row in rows]
    step = max(1, math.ceil(len(rows) / PROBE_ROWS))
    probes = list(range(0, len(rows), step))
    rest = [i for i in range(len(rows)) if i % step]
    futures: list[Future] = [Future() for _ in rows]
    left, lock = [len(probes)], threading.Lock()

    def send(i: int, then) -> None:
        wav, wavs[i] = wavs[i], None  # held only until sent, as the WAVs of a whole tar are GBs
        pool.submit(hearer.hear, wav).add_done_callback(partial(then, i))

    def heard(i: int, done: Future) -> None:
        if done.cancelled():  # the pool shut down: the row's future cancelled too, or the finish waits on it forever
            futures[i].cancel()
        elif (exc := done.exception()) is not None:
            futures[i].set_exception(exc)
        else:
            futures[i].set_result(done.result())

    def probed(i: int, done: Future) -> None:
        heard(i, done)
        with lock:
            left[0] -= 1
            if left[0]:
                return
        try:
            spoken = any(futures[j].exception() is None and futures[j].result()[0] == language for j in probes)
            for j in rest:
                if spoken:
                    send(j, heard)
                else:
                    wavs[j] = None
                    futures[j].set_result(None)
        except Exception as exc:  # the pool shut down (the stage failed): the rows fail rather than hang
            for j in rest:
                if not futures[j].done():
                    futures[j].set_exception(exc)

    for i in probes:
        send(i, probed)
    return futures


def taken_spans(source: str, tar: str) -> dict[str, list[tuple[float, float]]]:
    """Each video's rows' spans in TAKEN_FROM[source]'s parquet of the same tar on the Hub, sorted. Only those
    columns' chunks are read (`HfFileSystem`, as translate.py reads text: `hub.read_columns` needs aiohttp, which the
    ingest env lacks)."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    from training.core.data.repo import REPO, an_token

    with HfFileSystem(token=an_token()).open(f"datasets/{REPO}/{TAKEN_FROM[source]}/segments/{tar}.parquet", "rb", cache_type="none") as fh:
        t = pq.ParquetFile(fh).read(columns=["doc", "start_s", "end_s"])
    spans: dict[str, list[tuple[float, float]]] = {}
    for doc, a, b in zip(*(t.column(c).to_pylist() for c in ("doc", "start_s", "end_s")), strict=True):
        spans.setdefault(doc.rsplit("/", 1)[1], []).append((a, b))
    return {video: sorted(s) for video, s in spans.items()}


def tar_videos(source: str, tar: Path, row_s: tuple[float, float]) -> Iterator[tuple]:
    """The cutting jobs of a downloaded YODAS3 tar: (video_rows, its arguments) per video, in the tar's order; a
    source with TAKEN_FROM gets each video's taken spans."""
    taken = taken_spans(source, tar.stem) if source in TAKEN_FROM else None
    with tarfile.open(tar, "r|") as members:
        meta, index = None, 0
        for member in members:
            data = members.extractfile(member).read()
            if member.name.endswith(".json"):
                meta = json.loads(data)
                continue
            if meta is None or Path(member.name).stem != meta["id"]:
                raise ValueError(f"{tar.name}: {member.name} has no metadata before it")
            yield (video_rows, source, tar.stem, index, meta, data, row_s,
                   None if taken is None else taken.get(meta["id"], []))
            meta, index = None, index + 1


class Corpus(NamedTuple):
    """How a source's corpus is read: a shard file's name, its fetch, a fetched shard's cutting jobs and the CER of a
    row's transcript against its caption."""
    name: Callable[[str], str]
    fetch: Callable[[Callable[[str], str], str, Path], Path]
    jobs: Callable[[str, Path, tuple[float, float]], Iterator[tuple]]
    cer: Callable[[str, str, str], float]


def corpus(source: str) -> Corpus:
    """YODAS3's tars, whose word-timed captions are a row's own words; YODAS2's shards, whose cue-timed captions
    reach past a row (yodas2.py); or VietSpeech's parquets of single sentences (vietspeech.py)."""
    from training.tranche import asr, vietspeech, yodas2

    whole = lambda url_of, f, scratch: download(url_of(f), scratch / Path(f).name)  # noqa: E731
    if source == "yodas2":
        return Corpus(yodas2.shard_name, yodas2.fetch, yodas2.shard_videos, asr.cer_within)
    if source == "vietspeech":
        return Corpus(lambda f: Path(f).stem, whole, vietspeech.shard_jobs, asr.cer)
    return Corpus(lambda f: Path(f).stem, whole, tar_videos, asr.cer)


def tar_shard(source: str, name: str, jobs: Iterator[tuple], cutters: ProcessPoolExecutor, workers: int, hearer,
              asr_pool: ThreadPoolExecutor, finisher: ThreadPoolExecutor, root: Path) -> Future[str]:
    """Cut one fetched shard (its cutting jobs, `Corpus.jobs`) and send its rows to the ASR. Returns once it is cut,
    with the future (in `finisher`) that gates the heard rows, writes the shard's segments and asr parquets and gives
    its stats line: the next shard is cut while the ASR hears this one's last rows."""
    from training.core.data.filters import LANGUAGES
    from training.core.data.repo import SOURCES

    language = LANGUAGES[SOURCES[source].lang]
    began = time.monotonic()
    videos, why = 0, Counter()
    pending: set[Future] = set()
    heard: list[tuple[dict, Future]] = []

    def settle(finished: set[Future]) -> None:
        for done in finished:
            rows, reason = done.result()
            why[reason or "rows"] += 1
            docs: dict[str, list[dict]] = {}  # a job's videos, probed each on its own: one, or VietSpeech's rows
            for row in rows:
                docs.setdefault(row["doc"], []).append(row)
            for doc in docs.values():
                heard.extend(zip(doc, hear_video(doc, language, hearer, asr_pool), strict=True))

    for job in jobs:
        pending.add(cutters.submit(*job))
        videos += 1
        # Whichever video is done first: an hours-long one ahead would idle the other cutters.
        while len(pending) >= IN_FLIGHT * workers:
            finished, pending = wait(pending, return_when=FIRST_COMPLETED)
            settle(finished)
    settle(wait(pending).done)
    cut_s = time.monotonic() - began
    return finisher.submit(finish_tar, source, name, root, heard, videos, why, began, cut_s)


def finish_tar(source: str, name: str, root: Path, heard: list[tuple[dict, Future]], videos: int, why: Counter,
               began: float, cut_s: float) -> str:
    import pyarrow as pa
    import pyarrow.parquet as pq

    from training.core.data.filters import GATES
    from training.core.data.repo import SCHEMA, SOURCES

    src = SOURCES[source]
    score = corpus(source).cer
    heard_col = f"asr_{src.lang}"
    kept, asr_rows, reasons, cers = [], [], Counter(), []
    for row, future in heard:
        if (got := future.result()) is None:
            reasons["unheard"] += 1  # its video's probes were in another language
            continue
        language, text = got
        words = row.pop("caption")
        quality = {"bandwidth_hz": row.pop("bandwidth_hz"), "spread_db": row.pop("spread_db")}
        cer = score(words, text, src.lang)
        cers.append(cer)
        gate = {"language": language, "cer": cer, heard_col: text, "text": words}
        if reason := GATES[src.lang](gate, src.max_cer):
            reasons["magnitudes" if reason.startswith("the ASR") else reason.split(" ")[0]] += 1
            continue
        kept.append(row | {"text": text})
        asr_rows.append({"id": row["id"], heard_col: text, "language": language, "cer": cer} | quality)
    kept.sort(key=lambda r: r["seq"])
    order = {r["id"]: k for k, r in enumerate(kept)}
    asr_rows.sort(key=lambda r: order[r["id"]])
    col = lambda key, kind: pa.array([r[key] for r in asr_rows], kind)  # noqa: E731
    # The asr part first: a tar's segments, which mark it done, then mean its asr part is there too.
    for part, table in ((heard_col, pa.table({"id": col("id", pa.string()), heard_col: col(heard_col, pa.string()),
                                              "language": col("language", pa.string()), "cer": col("cer", pa.float32()),
                                              "bandwidth_hz": col("bandwidth_hz", pa.int32()),
                                              "spread_db": col("spread_db", pa.float32())})),
                        ("segments", pa.Table.from_pylist(kept, schema=SCHEMA))):
        dst = root / source / part / f"{name}.parquet"
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".part")
        pq.write_table(table, tmp, compression="zstd")
        tmp.replace(dst)
    hours = sum(r["duration_s"] for r in kept) / 3600
    short = sum(r["duration_s"] for r in kept if r["duration_s"] < ROW_S[0]) / 3600
    cers.sort()
    q = lambda p: cers[min(len(cers) - 1, int(p * len(cers)))] if cers else float("nan")  # noqa: E731
    return (f"{source} {name}: {videos} videos ({dict(why)}), {len(heard)} rows cut, {len(kept)} kept ({hours:.2f} h, "
            f"{short:.2f} h under {ROW_S[0]:g} s), "
            f"dropped {dict(reasons)}; CER p25/p50/p75/p90 {q(.25):.3f}/{q(.5):.3f}/{q(.75):.3f}/{q(.9):.3f}; "
            f"cut in {cut_s:.0f} s, all in {time.monotonic() - began:.0f} s")


def segments(args: argparse.Namespace) -> None:
    """Every picked tar whose segments are neither written nor on the Hub: one is cut while the next FETCHES
    download and the one before is heard to its end and written; each written tar's two files go to the Hub with
    those written since the last commit (at most one every PUSH_EVERY_S), and its segments are then deleted here.
    First pushes what an earlier run wrote but did not push. Cutting a tar again would not give the same rows (the
    ASR's batches vary), so a tar on the Hub, which translation and voice may have read, is never cut again."""
    import os

    from huggingface_hub import HfApi

    from training.core.data.repo import REPO, SOURCES, an_token, push_files, retried, shard_files
    from training.core.paths import cpu_budget
    from training.tranche import asr

    source = args.source
    src = SOURCES[source]
    reader = corpus(source)
    hub = set(HfApi(token=an_token()).list_repo_files(REPO, repo_type="dataset"))

    def upload(paths: list[str], what: str) -> None:
        """Commit these files, then delete the segments among them: ~0.75 GB a tar, 335 English tars would not fit
        the box's disk, and the later stages read them from the Hub (translation only their text columns)."""
        retried(what, push_files, args.root, paths, what)
        for path in paths:
            if "/segments/" in path:
                (args.root / path).unlink()
    heard = f"asr_{src.lang}"
    parts = (heard, "segments")
    has = lambda part, stem: (f"{source}/{part}/{stem}.parquet" in hub  # noqa: E731
                              or (args.root / source / part / f"{stem}.parquet").exists())
    files = shard_files(source)
    picked = [reader.name(files[i]) for i in range(len(files))[args.shards]]
    file_of = {reader.name(f): f for f in files}
    if half := [stem for stem in picked if has("segments", stem) and not has(heard, stem)]:
        raise SystemExit(f"{source}: tars {half} have segments but no {heard}, here or on the Hub; "
                         "delete their segments (and anything made from them) to cut them again")
    todo = [stem for stem in picked if not has("segments", stem)]
    log(f"{source}: {len(todo)} of {len(picked)} picked tars to cut, of {len(files)}")
    if args.push and (unpushed := [f"{source}/{part}/{p.name}" for part in parts
                                   for p in sorted((args.root / source / part).glob("*.parquet"))
                                   if f"{source}/{part}/{p.name}" not in hub]):
        upload(unpushed, f"{source}: earlier tars")
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    # Room beside the cutters for the main process (the ASR client, ~1 core) and the ASR server's EngineCore (1) and API
    # processes (~1.3): past the quota the whole container is throttled, the EngineCore with it, and the GPU waits.
    workers = args.workers or max(1, int(cpu_budget()) - 5)
    cutters = ProcessPoolExecutor(workers, mp_context=get_context("spawn"))
    asr_pool = ThreadPoolExecutor(ASR_IN_FLIGHT)
    hearer = asr.Client(asr.URL, ASR_IN_FLIGHT, tries=ASR_TRIES, pause_s=0)
    fetch = ThreadPoolExecutor(FETCHES, thread_name_prefix="download")
    finisher = ThreadPoolExecutor(1, thread_name_prefix="finish")
    pusher = ThreadPoolExecutor(PUSHES, thread_name_prefix="push")
    scratch = args.root / source / ".download"
    url = lambda f: f"https://huggingface.co/datasets/{src.repo}/resolve/{src.revision}/{f}"  # noqa: E731
    pushed: list[Future] = []
    waiting: list[str] = []  # written, not yet in a commit: a shard's two files go in the same one
    last_push = [time.monotonic()]

    def push_waiting(now: bool) -> None:
        if waiting and (now or time.monotonic() - last_push[0] >= PUSH_EVERY_S):
            names = sorted({Path(f).stem for f in waiting})
            pushed.append(pusher.submit(upload, list(waiting), f"{source} {names[0]}..{names[-1]}"))
            waiting.clear()
            last_push[0] = time.monotonic()

    def written(name: str, done: Future[str]) -> None:
        log(done.result())
        for push in [p for p in pushed if p.done()]:  # a push that failed its retries stops the stage
            pushed.remove(push)
            push.result()
        if args.push:
            waiting.extend(f"{source}/{part}/{name}.parquet" for part in parts)
            push_waiting(now=False)

    try:
        fetched = {k: fetch.submit(reader.fetch, url, file_of[todo[k]], scratch) for k in range(min(FETCHES, len(todo)))}
        last = None  # the tar before and its finish, heard and written while this one is cut
        for k, name in enumerate(todo):
            shard = fetched.pop(k).result()
            if k + FETCHES < len(todo):  # only FETCHES ahead: a YODAS3 tar is ~9 GB of disk
                fetched[k + FETCHES] = fetch.submit(reader.fetch, url, file_of[todo[k + FETCHES]], scratch)
            cut = name, tar_shard(source, name, reader.jobs(source, shard, ROW_S), cutters, workers, hearer, asr_pool,
                            finisher, args.root)
            for got in scratch.glob(f"{name}.*"):  # the shard and anything fetched beside it
                got.unlink()
            if last:
                written(*last)
            last = cut
        if last:
            written(*last)
        push_waiting(now=True)
        for push in pushed:
            push.result()
    finally:
        cutters.shutdown(wait=False, cancel_futures=True)
        asr_pool.shutdown(wait=False, cancel_futures=True)
        fetch.shutdown(wait=False, cancel_futures=True)
        finisher.shutdown(wait=False, cancel_futures=True)
        pusher.shutdown(wait=False, cancel_futures=True)
