"""VietSpeech as a tranche source (`ingest segments vietspeech`): `NhutP/VietSpeech`'s 1.03M single sentences of
Vietnamese ([vi-corpora](../../docs/agent-memory/vi-corpora.md)), each a row of its own, heard by Qwen3-ASR.

A shard is one of its 27 parquets (`data/train-000NN-of-00027.parquet`, ~38k rows in row groups of 100, 4.8 GB): 16 kHz
mono WAV of 2-7.9 s (p50 3.7) and a lower-case transcription without punctuation, shuffled, with no video, speaker or
order (one name prefix holds unrelated lines), so each row is its own doc and is heard alone. A cutting job is a row
group, read by the cutting process from the fetched parquet; its audio is stored at the tranche's 24 kHz
(`yodas.RATE`), `source_rate` keeping its own 16 kHz. The transcription is the row's caption: the ASR's
transcript, punctuated, becomes its text where the two agree (`asr.cer`, CER <= `Source.max_cer`). Rows, parts and
gates are YODAS3's (yodas.py's `finish_tar`); 16 kHz audio is never a clean target, so its rows are Vietnamese input.
"""
from __future__ import annotations

import io
from collections.abc import Iterator
from pathlib import Path


def shard_jobs(source: str, parquet: Path, row_s: tuple[float, float]) -> Iterator[tuple]:
    """The cutting jobs of a fetched shard: (group_rows, its arguments) per row group, with the index of its first
    row in the shard; only the parquet's footer is read here."""
    import pyarrow.parquet as pq

    meta = pq.ParquetFile(parquet).metadata
    first = 0
    for group in range(meta.num_row_groups):
        yield group_rows, source, parquet.stem, str(parquet), group, first, row_s
        first += meta.row_group(group).num_rows


def group_rows(source: str, shard: str, parquet: str, group: int, first: int,
               row_s: tuple[float, float]) -> tuple[list[dict], str]:
    """A row group's rows as `yodas.video_rows` gives them (row k of the shard is `<source>/<shard>/<k>`, its own doc),
    and why it gives none. In a cutting process."""
    import pyarrow.parquet as pq
    import soundfile as sf
    import soxr

    from training.core.audio.bandwidth import bandwidth_hz
    from training.core.audio.decode import encode_opus
    from training.tranche.asr import wav_16k
    from training.tranche.yodas import RATE, SHORT_S, spread_db

    table = pq.ParquetFile(parquet).read_row_group(group)
    rows = []
    for k, (audio, text) in enumerate(zip(table.column("audio").to_pylist(), table.column("transcription").to_pylist(),
                                          strict=True), start=first):
        own, rate = sf.read(io.BytesIO(audio["bytes"]), dtype="float32", always_2d=True)
        own = own.mean(axis=1)
        duration = len(own) / rate
        if not text or not SHORT_S <= duration <= row_s[1]:  # none so far: 2-7.9 s in shard 0
            continue
        pcm = soxr.resample(own, rate, RATE).astype("float32", copy=False)
        rid = f"{source}/{shard}/{k:05d}"
        rows.append({"id": rid, "source": source, "doc": rid, "seq": k, "speaker": None, "start_s": 0.0,
                     "end_s": round(duration, 3), "caption": text, "duration_s": round(duration, 3), "source_rate": rate,
                     "audio": {"bytes": encode_opus(pcm, RATE), "path": f"{source}_{shard}_{k:05d}.opus"},
                     "wav": wav_16k(own, rate), "bandwidth_hz": bandwidth_hz(own, rate), "spread_db": spread_db(pcm)})
    return rows, "" if rows else "no row in range"
