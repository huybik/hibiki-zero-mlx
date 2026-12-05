#!/usr/bin/env python
"""The 40k generation's new real sources cleaned before translation ([data-40k](../../docs/agent-memory/data-40k.md#cleanup),
docs/upstream_3b_plan/01_data_and_curation.md §4.2): each row's first reason to drop it, or none, so translation, voicing
and the cache build skip it ([real-vi-tranche](../../docs/agent-memory/real-vi-tranche.md#pipeline)). The reasons, in
this order:
  synthetic   its synth part's score under synth.SYNTH_BELOW: the row's own, or its video's probes' (synth.py)
  evaluation  its transcript overlaps an evaluation sentence (filters.overlaps, as the cache build checks)
  loop        its transcript repeats itself: zlib packs its spoken words over LOOP_RATIO
  duplicate   its transcript (filters.spoken, DUP_MIN words or more) was said in an earlier row, of a REFERENCE
              corpus, or of a CLEANED source before it (their order, each source's shards in order): re-uploads,
              channels' stock lines, sentences VietSpeech shares with the other corpora
  video cap   its video's hours past VIDEO_CAP_S (yodas and yodas_more together, which cut the same videos), of
              the rows kept above: blocks of BLOCK rows spread over the video, so its windows keep their context
Writes <root>/<source>/clean/<shard>.parquet (id, drop: the reason or null, in the segments' order) for every shard
of the CLEANED sources, and pushes them (--push). It reads the segments' text columns and the synth parts from the
Hub; run it once synth.py has scored every shard. On the Mac (nice: text only), from the repo root, with HF_TOKEN_AN:
  nice -n 19 python -m training.tranche.clean --root /Volumes/data/datasets/tranche-mac
"""
from __future__ import annotations

import argparse
import hashlib
import math
import re
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

CLEANED = {"vi": ("yodas", "yodas_more", "yodas2", "vietspeech"), "en": ("yodas_en",)}
# Earlier corpora whose transcripts count as said; their own rows are the curation's (curate.py's duplicate gate).
REFERENCE = {"vi": {"pho": "text", "vivoice": "text", "giga": "text"}, "en": {"en_speech": "text_en"}}
DUP_MIN = 8  # words (Vietnamese syllables): shorter lines ("cảm ơn các bạn") are everyday speech, not repeats
# Whisper's compression-ratio cut: past it 0.1% of yodas and yodas_more's rows, chants ("A Di Đà Phật" x10), "không
# phải" x8, choruses; 0.005% of yodas2's, none of VietSpeech's (samples, 2026-11-30)
LOOP_RATIO = 2.4
VIDEO_CAP_S = 7200.0  # a video's hours past 2 h: yodas_more took up to 10 h of a livestream
BLOCK = 8  # rows kept together past the cap: translate.py's window
CAPPED = ("yodas", "yodas_more")  # their rows of one video count together against VIDEO_CAP_S


def key(text: str, lang: str) -> int | None:
    """A transcript's duplicate key: a 64-bit hash of its spoken words, None under DUP_MIN of them."""
    from training.tranche.filters import spoken

    words = spoken(text, lang)
    if len(words) < DUP_MIN:
        return None
    return int.from_bytes(hashlib.blake2b(" ".join(words).encode(), digest_size=8).digest(), "little")


def loop_ratio(text: str, lang: str) -> float:
    """How well zlib packs a transcript's spoken words: a loop ("anh ơi anh ơi anh ơi ...") packs far past speech."""
    from training.tranche.filters import spoken

    raw = " ".join(spoken(text, lang)).encode()
    return len(raw) / len(zlib.compress(raw)) if raw else 0.0


def read_shard(source: str, part_files: dict[str, str], lang: str, text_col: str, grams, reference: bool) -> dict:
    """A shard's columns and per-row text measures (in a worker): ids, docs, durations, keys, and for a cleaned
    source its synth scores, evaluation overlaps and loop ratios."""
    import os

    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    from training.tranche.filters import overlaps

    fs = HfFileSystem(token=os.environ["HF_TOKEN_AN"])

    def read(path: str, columns: list[str]):
        with fs.open(path, "rb", cache_type="none") as fh:  # only these columns' chunks
            return pq.ParquetFile(fh).read(columns=columns)

    if reference:
        texts = read(part_files["segments"], [text_col]).column(text_col).to_pylist()
        return {"keys": [key(t, lang) if t else None for t in texts]}
    seg = read(part_files["segments"], ["id", "doc", "text", "duration_s"])
    synth = read(part_files["synth"], ["id", "synth_score"])
    ids, texts = seg.column("id").to_pylist(), seg.column("text").to_pylist()
    if synth.column("id").to_pylist() != ids:
        raise SystemExit(f"{part_files['synth']} does not hold its segments' rows in their order")
    return {"ids": ids, "docs": seg.column("doc").to_pylist(), "durations": seg.column("duration_s").to_pylist(),
            "synth": synth.column("synth_score").to_pylist(), "keys": [key(t, lang) for t in texts],
            "evaluation": [overlaps(t, grams, lang) for t in texts], "loops": [loop_ratio(t, lang) for t in texts]}


def dropped(root: Path, source: str, name: str) -> dict[str, str]:
    """A shard's rows (`name`: its file's) the cleaning drops, id -> reason: its clean part, here or on the Hub, for a
    CLEANED source; none for another, which was not cleaned."""
    if source not in {s for sources in CLEANED.values() for s in sources}:
        return {}
    import pyarrow.parquet as pq

    from training.tranche.repo import part_file

    t = pq.read_table(part_file(root, source, "clean", name), columns=["id", "drop"])
    return {i: d for i, d in zip(t.column("id").to_pylist(), t.column("drop").to_pylist(), strict=True) if d}


def capped(rows: list[tuple[int, float]], budget_s: float) -> set[int]:
    """Of a video's kept rows (index, seconds, in time order), those past `budget_s`: blocks of BLOCK rows are kept
    every `stride`, the smallest stride whose blocks fit."""
    total = sum(s for _, s in rows)
    if total <= budget_s:
        return set()
    if budget_s <= 0:
        return {i for i, _ in rows}
    stride = math.ceil(total / budget_s)
    return {i for k, (i, _) in enumerate(rows) if (k // BLOCK) % stride}


def run(args: argparse.Namespace) -> None:
    import os

    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi

    from training.tranche.filters import eval_grams
    from training.tranche.repo import REPO, SOURCES, log, push_files, retried
    from training.tranche.synth import SYNTH_BELOW

    files = HfApi(token=os.environ["HF_TOKEN_AN"]).list_repo_files(REPO, repo_type="dataset")
    base = f"datasets/{REPO}/"

    def shards(source: str, part: str) -> list[str]:
        names = [f for f in files if f.startswith(f"{source}/{part}/") and f.endswith(".parquet")]
        return sorted(names, key=lambda f: [int(n) for n in re.findall(r"\d+", Path(f).name)])

    written = []
    with ProcessPoolExecutor(args.workers) as pool:
        for lang in args.langs:
            grams = eval_grams(lang=lang)
            seen: set[int] = set()
            for source, col in REFERENCE[lang].items():
                part = "train" if source == "en_speech" else "segments"
                read = partial(read_shard, source, lang=lang, text_col=col, grams=None, reference=True)
                for got in pool.map(read, [{"segments": base + f} for f in shards(source, part)]):
                    seen.update(k for k in got["keys"] if k is not None)
                log(f"clean {lang}: {len(seen)} transcripts said once {source} is read")
            video_s: Counter = Counter()  # seconds kept so far of each video, over CAPPED
            for source in CLEANED[lang]:
                names = [Path(f).stem for f in shards(source, "segments")]
                missing = [n for n in names if f"{source}/synth/{n}.parquet" not in files]
                if missing:
                    raise SystemExit(f"{source}: {len(missing)} shards have no synth part yet, e.g. {missing[0]}")
                below = SYNTH_BELOW[SOURCES[source].lang]
                reasons: Counter = Counter()
                hours: Counter = Counter()
                jobs = [{"segments": f"{base}{source}/segments/{n}.parquet", "synth": f"{base}{source}/synth/{n}.parquet"}
                        for n in names]
                read = partial(read_shard, source, lang=lang, text_col="text", grams=grams, reference=False)
                for name, got in zip(names, pool.map(read, jobs), strict=True):
                    drop: list[str | None] = []
                    for score, evaluation, ratio, k in zip(got["synth"], got["evaluation"], got["loops"], got["keys"],
                                                           strict=True):
                        if score < below:
                            drop.append("synthetic")
                        elif evaluation:
                            drop.append("evaluation")
                        elif ratio > LOOP_RATIO:
                            drop.append("loop")
                        elif k is not None and k in seen:
                            drop.append("duplicate")
                        else:
                            drop.append(None)
                            if k is not None:
                                seen.add(k)
                    if source in CAPPED:
                        by_video: dict[str, list[tuple[int, float]]] = {}
                        for i, (doc, d, s) in enumerate(zip(got["docs"], drop, got["durations"], strict=True)):
                            if d is None:
                                by_video.setdefault(doc.rsplit("/", 1)[1], []).append((i, s))
                        for video, rows in by_video.items():
                            past = capped(rows, VIDEO_CAP_S - video_s[video])
                            for i in past:
                                drop[i] = "video cap"
                                seen.discard(got["keys"][i])  # its line was not said after all
                            video_s[video] += sum(s for i, s in rows if i not in past)
                    for d, s in zip(drop, got["durations"], strict=True):
                        reasons[d or "kept"] += 1
                        hours[d or "kept"] += s / 3600
                    dst = args.root / source / "clean" / f"{name}.parquet"
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    tmp = dst.with_name(dst.name + ".part")
                    pq.write_table(pa.table({"id": pa.array(got["ids"], pa.string()), "drop": pa.array(drop, pa.string())}),
                                   tmp, compression="zstd")
                    tmp.replace(dst)
                    written.append(f"{source}/clean/{name}.parquet")
                log(f"clean {source}: " + ", ".join(f"{r} {reasons[r]} rows {hours[r]:.0f} h" for r in sorted(reasons)))
    if args.push:
        for k in range(0, len(written), 2000):  # a commit of a few thousand small files
            retried(f"clean {k}", push_files, args.root, written[k:k + 2000], "clean: rows dropped before translation")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--langs", nargs="+", default=["vi", "en"])
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--push", action=argparse.BooleanOptionalAction, default=True)
    run(p.parse_args())


if __name__ == "__main__":
    main()
