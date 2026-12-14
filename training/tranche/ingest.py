#!/usr/bin/env python
"""Ingest: the tranche's real speech segments, one parquet per source shard, in the corpus's
own order ([real-vi-tranche](../../docs/agent-memory/real-vi-tranche.md#pipeline)), into the tranche
repos' layout (training/core/data/repo.py, which also holds the segments' schema).

  segments yodas     download each YODAS3 tar at its pinned commit, cut its rows from whole videos
  segments yodas_en  (training/tranche/yodas.py; yodas its Vietnamese, yodas_en its English), hear them on the
                     ASR server and write <root>/<source>/segments/<tar>.parquet and its asr_vi (asr_en); the
                     download is deleted
  segments yodas_more  the same of YODAS3 vi's tars again, outside the rows `yodas` cut from them
  segments yodas2    the same of each YODAS2 vi shard, cut at its audio's pauses (training/tranche/yodas2.py)
  segments vietspeech  the same of each VietSpeech parquet, a row per sentence (training/tranche/vietspeech.py)
  push <source>      upload <root>/<source>/segments, or with --part another stage's folder
                     (text_en, en_audio, asr_vi; text_vi, vi_audio, asr_en; cache: <root>/cache/<source>, to
                     CACHE_REPO), to the tranche repo (a rerun skips files already committed), only while it is gated

A rerun skips shards already written. In the ingest env, beside the ASR server; from the repo root
on the box:
  /workspace/envs/ingest/bin/python -m training.tranche.ingest segments yodas --shards 23:
  /workspace/envs/ingest/bin/python -m training.tranche.ingest segments yodas_en --shards 0:270
"""
from __future__ import annotations

import argparse
from pathlib import Path

from training.core.data.repo import ROOT, SOURCES, push
from training.tranche import yodas


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=ROOT)
    steps = parser.add_subparsers(dest="step", required=True)
    p = steps.add_parser("segments")
    p.add_argument("source", choices=["yodas", "yodas_more", "yodas_en", "yodas2", "vietspeech"])
    p.add_argument("--shards", type=lambda s: slice(*(int(n) if n else None for n in s.split(":"))),
                   default=slice(None), help="a slice of the source's tars, e.g. 0:23")
    p.add_argument("--workers", type=int, default=None,
                   help="the cutting processes, the CPU quota less 5 by default")
    p.add_argument("--push", action=argparse.BooleanOptionalAction, default=True,
                   help="push each tar's segments and asr part as it is written")
    p = steps.add_parser("push")
    p.add_argument("source", choices=sorted(SOURCES))
    p.add_argument("--part", choices=["segments", "text_en", "en_audio", "asr_vi", "text_vi", "vi_audio", "asr_en",
                                      "cache"], default="segments",
                   help="the folder to upload: the segments, their translations (translate.py), their "
                        "speech in the other language (voice.py), their ASR (ingest) or their "
                        "training cache (cache.py)")
    args = parser.parse_args()
    if args.step == "segments":
        yodas.segments(args)
    else:
        push(args.root, args.source, args.part)


if __name__ == "__main__":
    main()
