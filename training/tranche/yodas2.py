"""YODAS2's Vietnamese as a tranche source (`ingest segments yodas2`): rows cut from its videos at the pauses of their
audio, transcribed by Qwen3-ASR ([data-40k](../../docs/agent-memory/data-40k.md#yodas2)).

A shard of `espnet/yodas2`'s data/vi{000,100,101} is ~50 whole videos, ~10 h of 24 kHz WAV, in audio/<N>.tar.gz (one
gzip stream, inflated to a plain tar as it is fetched, so each cutting process reads its own video from it) with
their captions in text/<N>.json. The captions are timed by cue alone: YouTube's display
chunks of ~2.7 s (uploaders' subtitle lines in vi000), whose edges sit in a pause no more often than their middles do
(22% of either within 0.16 s of a frame 20 dB under the speech median, shard vi100/00000210). So the cues only mark
the speech: runs of them with no tag or interjections alone between (`speech`), the longest first up to CAP_S a video, are cut into rows
at quiet stretches of their audio (`pauses`), the widest in reach, the rest as YODAS3's (`yodas.ROW_S`, `SHORT_SHARE`,
`SHORT_S`), each run within half the gap to its neighbours. A row's caption is the words of its run's cues timed by
their place in their cue, MARGIN_S beyond either edge, and its check is its transcript's CER against the stretch of
that caption it matches best, which must hold all words timed well inside the row (`asr.cer_within`).
Rows, parts and gates are YODAS3's (yodas.py's `finish_tar`); a shard is named `<subset>-<N>` (`vi100-00000210`).
YODAS2 gives no bandwidth estimate, so each row's is measured as curation measures a target's (`core/audio/bandwidth.py`).
"""
from __future__ import annotations

import io
import json
import random
import tarfile
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from training.tranche.yodas import (
    FRAME,
    LEAD_S,
    MAX_TAG_SHARE,
    RATE,
    RUN_GAP_S,
    SHORT_S,
    SHORT_SHARE,
    TAG,
    download,
    quietest,
    spread_db,
)

CAP_S = 3600.0  # a video's rows at most: the Vietnamese pool is short, so YODAS3's from tar 0023
MARGIN_S = 1.0  # a row's caption reaches this far past its edges (a word's time is only its place in its cue)
INNER_S = 0.5  # its words timed this far inside its edges (a quarter of a short row) its transcript must hold
PAUSE_S = 0.12  # a quiet stretch this long is a pause a row may end at: ~5.6 per 10 s of speech, half of them 0.25 s
# Interjections alone: YouTube's Vietnamese ASR writes music and unclear sound as "ừ ừ", "à à" (shard vi100/00000210)
FILLERS = frozenset("ừ à ờ ơ ạ á ồ ô ừm ờm hừ hử ư".split())
EDGE_S = 0.5  # a run's first row starts at the quietest point this long before its first cue's start, its last row
# ends at the quietest point this long after its last cue's end


def shard_name(file: str) -> str:
    """`data/vi100/audio/00000210.tar.gz` -> `vi100-00000210`: the subsets number their shards alike."""
    parts = Path(file).parts
    return f"{parts[1]}-{parts[-1].split('.')[0]}"


def fetch(url_of, file: str, scratch: Path) -> Path:
    """A shard's audio as a plain tar and, beside it, its captions (text/<N>.json, renamed <shard>.json). Inflated
    here, in the fetch's thread (zlib lets go of the GIL: ~7 s a 1.6 GB shard, `gzip -dc` 12): read as one stream
    in the main process, inflating and handing ~2 GB of WAV to the cutters held it at a full core, the bound of a
    shard at ~20 s, with the cutters and the GPU idle half the time (2026-11-29)."""
    import zlib

    name = shard_name(file)
    download(url_of(file.replace("/audio/", "/text/").replace(".tar.gz", ".json")), scratch / f"{name}.json")
    tar = scratch / f"{name}.tar"
    if tar.exists():  # only a whole inflate is renamed to it
        return tar
    gz = download(url_of(file), scratch / f"{name}.tar.gz")
    part = tar.with_name(tar.name + ".part")
    inflate = zlib.decompressobj(31)  # gzip framing
    with open(gz, "rb") as src, open(part, "wb") as dst:
        while chunk := src.read(1 << 22):
            dst.write(inflate.decompress(chunk))
        dst.write(inflate.flush())
    if not inflate.eof:
        raise RuntimeError(f"{gz.name}: the gzip stream ends early")
    part.replace(tar)
    gz.unlink()
    return tar


def cues_of(text: dict[str, str]) -> list[tuple[float, float, str]]:
    """A video's captions (`<video>-<k>-<start>-<end>`, times in 10 ms) -> (start s, end s, text) in time order."""
    cues = []
    for key, words in text.items():
        _, a, b = key.rsplit("-", 2)
        cues.append((int(a) / 100, int(b) / 100, words))
    return sorted(cues)


def speech(text: str) -> bool:
    """A cue of words, not a tag or interjections alone."""
    words = text.lower().split()
    return bool(words) and not TAG.match(text) and not set(words) <= FILLERS


def runs_of(cues: list[tuple[float, float, str]]) -> list[list[tuple[float, float, str]]]:
    """Runs of speech cues (`speech`) no more than RUN_GAP_S apart, with no other cue between them."""
    runs, last = [], None
    for cue in cues:
        if not speech(cue[2]):
            last = None
            continue
        if last is not None and cue[0] - last <= RUN_GAP_S:
            runs[-1].append(cue)
            last = max(last, cue[1])  # uploaders' subtitle lines may overlap
        else:
            runs.append([cue])
            last = cue[1]
    return runs


def end_of(run: list[tuple[float, float, str]]) -> float:
    return max(c[1] for c in run)


def capped(run: list[tuple[float, float, str]], room: float) -> list[tuple[float, float, str]]:
    """The run's cues ending within `room` seconds of its start (its first at least): what is left of a video's cap."""
    return [c for c in run if c[1] - run[0][0] <= room] or run[:1]


def pauses(pcm: np.ndarray, off: float) -> list[tuple[float, float]]:
    """A run's quiet stretches of PAUSE_S or more, in seconds of the video: its 20 ms frames at most 6 dB over its
    5th percentile or 30 dB under its 90th, whichever is louder (the floor of a noisy recording is high, a clean
    one's pauses far down)."""
    n = len(pcm) // FRAME
    if n < 2:
        return []
    frames = pcm[: n * FRAME].reshape(n, FRAME)
    db = 10 * np.log10(np.einsum("ij,ij->i", frames, frames) / FRAME + 1e-12)  # no copy of an hour-long run
    p5, p90 = np.percentile(db, [5, 90])
    quiet = np.r_[False, db <= max(p5 + 6, p90 - 30), False]
    edges = np.flatnonzero(np.diff(quiet.astype(np.int8)))
    step = FRAME / RATE
    return [(off + a * step, off + b * step) for a, b in zip(edges[::2], edges[1::2], strict=True)
            if (b - a) * step >= PAUSE_S]


def cut_run(pcm: np.ndarray, off: float, start: float, end: float, row_s: tuple[float, float],
            rng: random.Random) -> list[tuple[float, float]]:
    """A run's rows (start, end) between start and end: each ends at the quietest point of the widest pause that
    leaves it row_s long (a SHORT_SHARE of them SHORT_S to row_s[0] where such a pause is in reach), preferring cuts
    that strand no tail shorter than a row."""
    stretches = [(b - a, quietest(pcm, off, a, b)) for a, b in pauses(pcm, off) if start < a and b < end]

    def widest(s: float, lo: float, hi: float) -> float | None:
        best, best_score = None, -1.0
        for width, c in stretches:
            if c - s > hi:
                break
            if c - s < lo:
                continue
            score = width - (1.0 if 0 < end - c < row_s[0] else 0.0)
            if score > best_score:
                best, best_score = c, score
        return best

    rows, s = [], start
    while True:
        if end - s <= row_s[1]:
            if end - s >= row_s[0]:
                rows.append((s, end))
            return rows
        c = widest(s, SHORT_S, row_s[0]) if row_s[0] > SHORT_S and rng.random() < SHORT_SHARE else None
        if c is None:
            c = widest(s, *row_s)
        if c is None:  # no pause in reach: start again at the next one past it
            c = next((c for _, c in stretches if c - s > row_s[1]), None)
            if c is None:
                return rows
        else:
            rows.append((s, c))
        s = c


def caption_between(run: list[tuple[float, float, str]], a: float, b: float) -> str:
    """The run's words timed in [a - MARGIN_S, b + MARGIN_S], each at its place in its cue, as `asr.cer_within` reads
    them: lead, core and tail apart by tabs, the core those timed INNER_S or more inside the row."""
    inner = min(INNER_S, (b - a) / 4)
    parts: tuple[list[str], list[str], list[str]] = ([], [], [])
    for ca, cb, text in run:
        if cb < a - MARGIN_S or ca > b + MARGIN_S:
            continue
        cue = text.split()
        for k, w in enumerate(cue):
            t = ca + (cb - ca) * (k + 0.5) / len(cue)
            if a - MARGIN_S <= t <= b + MARGIN_S:
                parts[0 if t < a + inner else 2 if t > b - inner else 1].append(w)
    return "\t".join(" ".join(p) for p in parts)


def video_rows(source: str, shard: str, index: int, video: str, cues: list[tuple[float, float, str]], wav: bytes,
               row_s: tuple[float, float]) -> tuple[list[dict], str]:
    """A video's rows as `yodas.video_rows` gives them, and why it gives none. In a cutting process."""
    import soundfile as sf

    from training.core.audio.bandwidth import bandwidth_hz
    from training.core.audio.decode import encode_opus
    from training.tranche.asr import wav_16k

    if not cues:
        return [], "no caption words"
    if sum(not speech(t) for *_, t in cues) > MAX_TAG_SHARE * len(cues):
        return [], "music"
    runs = runs_of(cues)  # every run bounds its neighbours' rows, the short ones too
    usable = [k for k, r in enumerate(runs) if end_of(r) - r[0][0] >= SHORT_S]
    if not usable:
        return [], "no run long enough"
    rng = random.Random(video)  # the short cuts' draws, the same on a rerun
    chosen, total = {}, 0.0  # run index -> the run, cut to what is left of the cap
    for k in sorted(usable, key=lambda k: runs[k][0][0] - end_of(runs[k])):  # the longest first, until the cap
        if total >= CAP_S:
            break
        chosen[k] = capped(runs[k], CAP_S - total + row_s[1])
        total += end_of(chosen[k]) - chosen[k][0][0]
    rows, kept = [], 0.0
    with sf.SoundFile(io.BytesIO(wav)) as f:
        if f.samplerate != RATE:
            raise ValueError(f"{shard}/{video}: {f.samplerate} Hz, not {RATE}")
        length = f.frames / RATE
        for k in sorted(chosen):
            if kept >= CAP_S:
                break
            run = chosen[k]
            # Half the gap to each neighbour at most: rows of two runs never share audio.
            lo = (end_of(runs[k - 1]) + run[0][0]) / 2 if k else 0.0
            hi = (end_of(run) + runs[k + 1][0][0]) / 2 if k + 1 < len(runs) else length
            a0, b0 = max(lo, run[0][0] - EDGE_S), min(length, hi, end_of(run) + EDGE_S)
            if b0 - a0 < SHORT_S:  # captions past the end of the audio
                continue
            f.seek(int(a0 * RATE))
            pcm = f.read(int((b0 - a0) * RATE), dtype="float32", always_2d=True).mean(axis=1)
            start = quietest(pcm, a0, a0, min(run[0][0] + LEAD_S[1], b0))
            end = quietest(pcm, a0, max(end_of(run) - LEAD_S[1], start), b0)
            lengths = row_s if end - start >= row_s[0] else (SHORT_S, row_s[1])  # a short run: one row, whole
            for a, b in cut_run(pcm, a0, start, end, lengths, rng):
                if kept >= CAP_S:
                    break
                clip = pcm[int((a - a0) * RATE):int((b - a0) * RATE)]
                kept += len(clip) / RATE
                k = len(rows)
                rows.append({"id": f"{source}/{shard}/{video}/{k:03d}", "source": source,
                             "doc": f"{source}/{shard}/{video}", "seq": index * 10_000 + k, "speaker": None,
                             "start_s": round(a, 3), "end_s": round(b, 3), "caption": caption_between(run, a, b),
                             "duration_s": round(len(clip) / RATE, 3), "source_rate": RATE,
                             "audio": {"bytes": encode_opus(clip, RATE), "path": f"{source}_{shard}_{video}_{k:03d}.opus"},
                             "wav": wav_16k(clip, RATE), "bandwidth_hz": bandwidth_hz(clip, RATE), "spread_db": spread_db(clip)})
    return rows, "" if rows else "no row in its runs"


def shard_videos(source: str, archive: Path, row_s: tuple[float, float]) -> Iterator[tuple]:
    """The cutting jobs of a fetched shard (`fetch`, a plain tar): (video_job, its arguments) per video, in the
    archive's order; only the headers are read here."""
    shard = archive.name.removesuffix(".tar")
    captions = {v["audio_id"]: v["text"] for v in json.loads(archive.with_name(f"{shard}.json").read_bytes())}
    with tarfile.open(archive, "r:") as members:
        for index, member in enumerate(m for m in members if m.isfile()):
            video = Path(member.name).stem
            yield (video_job, source, shard, index, video, cues_of(captions.get(video) or {}),
                   str(archive), member.offset_data, member.size, row_s)


def video_job(source: str, shard: str, index: int, video: str, cues: list[tuple[float, float, str]], archive: str,
              offset: int, size: int, row_s: tuple[float, float]) -> tuple[list[dict], str]:
    """`video_rows` of the video at `offset` in the shard's tar, read here, in the cutting process."""
    with open(archive, "rb") as f:
        f.seek(offset)
        wav = f.read(size)
    return video_rows(source, shard, index, video, cues, wav, row_s)
