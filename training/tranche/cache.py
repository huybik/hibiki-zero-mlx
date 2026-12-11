#!/usr/bin/env python
"""The tranche's training caches: each segments shard's rows as grounded-v2 cache rows
([tranche-cache](../../docs/agent-memory/tranche-cache.md)), built by the cache build every builder
shares (`training.cache.build`, [cache-build](../../docs/agent-memory/cache-build.md)).

  build <sources...>  every shard whose segments, text_en, en_audio and asr_vi (an English source's
                      segments, text_vi, vi_audio and asr_en) are on the Hub
                      becomes <root>/cache/<source>/shard_<shard stem>.pt:
                      the rows the filters below keep, the English text timed by wav2vec2-base-960h
                      CTC (the `timing` Viterbi) and both clips Mimi-encoded (FP16 on CUDA, float32 in MLX), each
                      sample with its `doc` and `seq` so the trainer joins a document's rows in
                      order. Pushes each source's folder every 30 min and at its end, in a thread
                      beside the build (`repo.Pushes`), deleting each shard here once it is in, and
                      logs `done:` once the last is in and each folder's manifest after it
                      (training/finetune/manifest.py); a rerun skips the shards written or pushed,
                      and first pushes any written but not yet pushed.
                      With --direction en-vi the languages trade places for two-way training (the
                      Vietnamese text timed by the Vietnamese aligner, the Vietnamese clip the target,
                      the English one the source, tokenized by the Vietnamese swap), into
                      <root>/cache/en-vi/<source>/ and the cache repo's en-vi/<source>/. An English
                      source (`repo.Source.lang`) is the same rows the other way round: its real
                      clip and transcript are the English side, its translation and TTS the
                      Vietnamese. Every row is built both ways (a row's pair times its source);
                      which direction trains on which rows is the trainer's row selection, by the
                      quality columns the parts carry (docs/upstream_3b_plan/01_data_and_curation.md).
  build giga --heldout  the shards held out for evaluation (`repo.Source.heldout`, which the build above skips)
                      into <root>/cache/<source>-heldout/ (en-vi/<source>-heldout/): the teacher-forced validation
                      cache. Only the rows data/eval/<source>-heldout/validation.jsonl lists (`training.finetune.
                      eval_sets`: no recording a reporting set holds, no text training said) and whose voiced
                      clip passed its check (no curation reads a validation cache, so the build drops `*_broken`).

A row of a Vietnamese source is dropped, with the first reason that applies (the shard's `rejected`), when
  - Qwen3-ASR heard its clip as another language than Vietnamese, or none;
  - its corpus transcript and that ASR differ by more than --max-cer (CER over `filters.spoken`; by default the
    source's own, `repo.Source.max_cer`);
  - the ASR hears more nghìn/triệu/tỷ than the transcript holds (GigaSpeech 2's transcripts drop them);
    (these three are `filters.vi_gate`, which voice.py applies before voicing at the source's threshold: from
    2026-11-07 such rows have a null en_audio, and one dropped at that threshold but kept by a looser --max-cer is
    "not voiced");
  - its transcript overlaps an evaluation sentence (`filters.overlaps`; needs data/eval);
  - then on the build's own gates: a clip decodes more than 0.02 s off its stored duration, the row
    exceeds --max-frames, or its text fails CTC alignment or token timing (each direction its own).
A row of an English source: when `filters.en_gate` drops it (heard as another language, or its CER against the
caption over the source's max_cer), when it was not voiced, when its transcript overlaps a FLEURS en sentence, then
on the build's own gates.
The TTS side's own checks (`en_broken`/`vi_broken`, Vietnamese letters in en_asr that text_en lacks) are the
curation's, not the build's: a row whose voiced clip is flagged still holds a real clip fit to be a repeat row's
target or its pair's timing, and the plan's proper-noun fallback keeps some flagged targets
(docs/upstream_3b_plan/01_data_and_curation.md, sections 1 and 5.1). The trainer then needs a curation that drops
them, as for the other targets' gates.

From the repo root, with HF_TOKEN_AN (pushes) in the environment; on the box (CUDA; Python 3.14t with Triton from
training/tranche/box/envs.sh, which the training .venv can stand in for):
  /workspace/envs/cache/bin/python -m training.tranche.cache build pho vivoice giga --direction both --drop-inputs
  /workspace/envs/cache/bin/python -m training.tranche.cache build giga --heldout --direction both
on the Mac (MLX; nice, since the user games on it), into a local root:
  nice -n 19 python -m training.tranche.cache build giga --device mlx --root /Volumes/data/datasets/tranche-mac --limit 2
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

from training.cache.build import MODELS, Builder, DualBuilder, default_workers, summary
from training.cache.rows import DEFAULT_DIRECTION, DIRECTIONS, Settings, Shard, mimi_hours, write
from training.finetune import manifest
from training.finetune.manifest import CacheFolder
from training.paths import DEFAULT_CONFIG_PATH, DEFAULT_MIMI_WEIGHT, DIRECTION_TOKENIZERS, REPO_ROOT, exclusive
from training.tranche.clean import dropped
from training.tranche.filters import GATES, eval_grams, overlaps
from training.tranche.repo import CACHE_REPO, REPO, ROOT, SOURCES, Pushes, an_token, log, part_file

SPLIT = "train"  # the delay draw's key
PUSH_S = 1800


def parts(source: str) -> tuple[str, str, str, str]:
    """A source's four parts: its segments, translation, TTS and ASR (text_en, en_audio, asr_vi for a Vietnamese
    source; text_vi, vi_audio, asr_en for an English one)."""
    real = SOURCES[source].lang
    other = "en" if real == "vi" else "vi"
    return "segments", f"text_{other}", f"{other}_audio", f"asr_{real}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = parser.add_subparsers(dest="step", required=True)
    p = steps.add_parser("build")
    p.add_argument("sources", nargs="+", choices=sorted(SOURCES))
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--limit", type=int, help="build only this many shards (a staged start)")
    p.add_argument("--heldout", action="store_true",
                   help="the shards held out for evaluation, into <source>-heldout: the validation cache")
    p.add_argument("--max-cer", type=float, help="default: each source's own (repo.Source.max_cer)")
    p.add_argument("--max-frames", type=int, default=280, help="The trainer's frame cap.")
    p.add_argument("--device", choices=list(MODELS), default="cuda")
    p.add_argument("--direction", choices=[*DIRECTIONS, "both"], default=DEFAULT_DIRECTION,
                   help="<source>-<target>: the language heard, then the one spoken and written; "
                        "'both' builds vi-en and en-vi in a single CUDA pass (decodes each clip once)")
    p.add_argument("--half-ctc", action="store_true", help="wav2vec2 in float16 (MLX only; CUDA's always runs in FP16)")
    p.add_argument("--prefetch", type=int, default=3, help="Number of shards to prefetch from the Hub ahead of reading")
    p.add_argument("--workers", type=int, help="decode and alignment processes (default: the device's)")
    p.add_argument("--drop-inputs", action="store_true",
                   help="delete each shard's parts from the HF cache once read (the box's own copies stay): "
                        "a build of every shard then holds a shard or two of inputs, not all of them")
    p.add_argument("--config-path", type=Path, default=DEFAULT_CONFIG_PATH)
    p.add_argument("--mimi-weight", type=Path, default=DEFAULT_MIMI_WEIGHT)
    p.add_argument("--tokenizer", type=Path, help="default: the direction's (paths.DIRECTION_TOKENIZERS)")
    args = parser.parse_args()
    if args.step == "build" and args.half_ctc and args.device != "mlx":
        parser.error("--half-ctc is for --device mlx only")
    return args


# --------------------------------------------------------------------------- shards


def gate(row: dict[str, Any], real: str, max_cer: float, grams) -> str | None:
    """The first filter that drops the row, before any audio is decoded. The real clip's side (`real`, its language)
    comes first: voice.py skips the rows it drops at the source's max_cer, leaving their TTS null. The TTS's own
    checks are left to the curation (the module's docstring)."""
    voiced = "en" if real == "vi" else "vi"
    if reason := GATES[real](row, max_cer):
        return reason
    if row[f"{voiced}_audio"] is None:
        return "not voiced"  # skipped by voice.py: the gate at the source's max_cer, no translation or nothing speakable; also past a looser --max-cer
    if overlaps(row["text"], grams[real], real):
        return "overlaps an evaluation sentence"
    return None


def eval_grams_of(sources: list[str]):
    """The evaluation sentences' runs a row's transcript must not hold, for each language the sources speak."""
    return {lang: eval_grams(lang=lang) for lang in {SOURCES[s].lang for s in sources}}


def fetch_shard_parts(root: Path, key: tuple[str, str]) -> dict[str, Path]:
    """Fetch a shard's four parquet parts in parallel (local box copies first, else Hub)."""
    source, name = key
    names = parts(source)
    with ThreadPoolExecutor(len(names)) as fetch:
        return dict(zip(names, fetch.map(lambda part: part_file(root, source, part, name), names), strict=True))


def linked(blob: Path, link: Path) -> bool:
    """Whether a link in the HF cache's snapshots of `link`'s repo still points to `blob`. Files of the same bytes
    share one blob: the parts of the tranche's empty shards (yodas 0077 and 0078, yodas_more 0077-0079, yodas2
    vi100-00000479) are alike, and dropping one shard's blob broke the next one's prefetched links (2026-12-08). A
    later download of those bytes fetches the blob again."""
    snapshots = next(p for p in link.parents if p.name == "snapshots")
    return any(p.is_symlink() and p.resolve() == blob for p in snapshots.rglob("*"))


def read_shard(
    root: Path,
    max_cer: float | None,
    grams,
    key: tuple[str, str],
    drop_inputs: bool = False,
    prefetched: dict[str, Path] | None = None,
    keep: set[str] | None = None,
) -> Shard:
    """The shard fetched, read and gated (in the build's read thread); filters on lightweight
    metadata columns before extracting audio bytes, avoiding Python dict/bytes allocation for
    rejected rows. With `keep` (a validation cache's rows), only those rows whose voiced clip passed its check."""
    import pyarrow.parquet as pq

    source, name = key
    src = SOURCES[source]
    max_cer = src.max_cer if max_cer is None else max_cer
    real, voiced = src.lang, "en" if src.lang == "vi" else "vi"
    _, text_part, tts_part, asr_part = parts(source)
    files = prefetched if prefetched is not None else fetch_shard_parts(root, key)

    # Read lightweight metadata columns first; check row-id alignment and run gates before
    # touching the heavy audio binary columns.
    seg_meta = pq.read_table(files["segments"], columns=["id", "doc", "seq", "text", "duration_s"]).to_pylist()
    txt_rows = pq.read_table(files[text_part], columns=["id", text_part]).to_pylist()
    asr_rows = pq.read_table(files[asr_part], columns=["id", asr_part, "language", "cer"]).to_pylist()
    broken = [f"{voiced}_broken"] if keep is not None else []  # the voicing's check, read for a validation cache
    tts_meta = pq.read_table(files[tts_part], columns=["id", f"{voiced}_duration_s", *broken]).to_pylist()
    tts_audio_col = pq.read_table(files[tts_part], columns=[tts_part]).column(tts_part)

    seg_ids = [r["id"] for r in seg_meta]
    for part_name, other in ((text_part, txt_rows), (asr_part, asr_rows), (tts_part, tts_meta)):
        if [r["id"] for r in other] != seg_ids:
            raise RuntimeError(f"{source}/{part_name}/{name} does not hold the segments' rows in their order")

    tts_valid = tts_audio_col.is_valid().to_pylist()
    kept_indices: list[int] = []
    kept_meta: list[dict[str, Any]] = []
    rejected: list[dict[str, str]] = []
    drop = dropped(root, source, name)  # the cleaning's: never translated nor voiced
    for index, (seg, txt, asr, ttsm, has_tts) in enumerate(
        zip(seg_meta, txt_rows, asr_rows, tts_meta, tts_valid, strict=True)
    ):
        if reason := drop.get(seg["id"]):
            rejected.append({"id": seg["id"], "reason": f"clean: {reason}"})
            continue
        if keep is not None and seg["id"] not in keep:
            rejected.append({"id": seg["id"], "reason": "not a validation row"})
            continue
        merged = {**seg, **txt, **asr, **ttsm, tts_part: True if has_tts else None}
        if reason := gate(merged, real, max_cer, grams):
            rejected.append({"id": seg["id"], "reason": reason})
            continue
        if keep is not None and merged[f"{voiced}_broken"]:
            rejected.append({"id": seg["id"], "reason": "broken TTS"})
            continue
        kept_indices.append(index)
        kept_meta.append(merged)

    if kept_indices:
        real_col = pq.read_table(files["segments"], columns=["audio"]).column("audio")
        real_bytes = real_col.take(kept_indices).combine_chunks().field("bytes").to_pylist()
        tts_bytes = tts_audio_col.take(kept_indices).combine_chunks().field("bytes").to_pylist()
    else:
        real_bytes, tts_bytes = [], []
    vi_bytes, en_bytes = (real_bytes, tts_bytes) if real == "vi" else (tts_bytes, real_bytes)

    if drop_inputs:
        for path in files.values():
            if not path.is_relative_to(root):  # the HF cache's: a snapshot link to its blob
                blob = path.resolve() if path.is_symlink() else None
                path.unlink()
                if blob is not None and not linked(blob, path):
                    blob.unlink(missing_ok=True)

    kept: list[tuple[int, dict[str, Any]]] = []
    for index, row, vi_b, en_b in zip(kept_indices, kept_meta, vi_bytes, en_bytes, strict=True):
        if real == "vi":
            text_vi = row["text"].lower() if row["text"].isupper() else row["text"]
            texts = {"text_en": row["text_en"], "text_vi": text_vi,
                     "vi_duration_s": row["duration_s"], "en_duration_s": row["en_duration_s"]}
        else:
            texts = {"text_en": row["text"], "text_vi": row["text_vi"],
                     "vi_duration_s": row["vi_duration_s"], "en_duration_s": row["duration_s"]}
        kept.append((index, {
            "id": row["id"], **texts, "vi_audio": vi_b, "en_audio": en_b,
            "fields": {"doc": row["doc"], "seq": int(row["seq"])},
        }))
    return Shard(key, f"{source}/segments/{name}", SPLIT, len(seg_meta), kept, rejected)


def cache_key(direction: str, source: str, heldout: bool = False) -> str:
    """A source's folder under <root>/cache and in the cache repo: its name (<source>-heldout for its held-out
    shards' validation cache), under en-vi/ for that direction."""
    folder = f"{source}-heldout" if heldout else source
    return folder if direction == DEFAULT_DIRECTION else f"{direction}/{folder}"


def validation_rows(source: str) -> set[str]:
    """The ids of the rows a source's held-out validation cache holds (`eval_sets`' <source>-heldout/validation)."""
    path = REPO_ROOT / "data" / "eval" / f"{source}-heldout" / "validation.jsonl"
    return {json.loads(line)["id"] for line in path.open(encoding="utf-8")}


def cache_dir(root: Path, key: str) -> Path:
    return root / "cache" / key


def shard_file(name: str) -> str:
    return f"shard_{name.removesuffix('.parquet')}.pt"


def todo_shards(args: argparse.Namespace) -> tuple[list[tuple[str, str]], list[str]]:
    """The shards with every input on the Hub and no cache here or there, but those held out for
    evaluation (`Source.heldout`; with --heldout, those only), and the cache folders holding shards an earlier run
    wrote but did not push."""
    from huggingface_hub import HfApi

    api, todo, unpushed = HfApi(), [], []
    files, cached = (api.list_repo_files(r, repo_type="dataset") for r in (REPO, CACHE_REPO))
    directions = DIRECTIONS if args.direction == "both" else (args.direction,)
    for source in args.sources:
        have_part = {part: {f.rsplit("/", 1)[1] for f in files if f.startswith(f"{source}/{part}/")}
                     for part in parts(source)}
        heldout = SOURCES[source].heldout
        taken = heldout if args.heldout else have_part["segments"] - heldout
        ready = set.intersection(*have_part.values()) & taken
        waiting = len(taken - ready)
        done_all: set[str] | None = None
        for d in directions:
            key = cache_key(d, source, args.heldout)
            pushed = {f.rsplit("/", 1)[1] for f in cached if f.startswith(f"{key}/")}
            local = {p.name for p in cache_dir(args.root, key).glob("shard_*.pt")}
            have = pushed | local
            done_all = have if done_all is None else (done_all & have)
            log(f"{source} ({d}): {len(have_part['segments'])} shards ({len(heldout)} held out), {len(pushed)} cached on the "
                f"Hub, {len(local - pushed)} only here, {waiting} waiting for an input")
            if local - pushed:
                unpushed.append(key)
        assert done_all is not None
        todo += [(source, n) for n in sorted(ready) if shard_file(n) not in done_all]
    return todo[: args.limit], unpushed


def build(args: argparse.Namespace) -> None:
    an_token()
    # Taken first: a second run must not push or load models onto a GPU the first one uses.
    args.root.mkdir(parents=True, exist_ok=True)
    with exclusive(args.root / ".cache.lock", f"another cache build uses {args.root}"):
        todo, unpushed = todo_shards(args)
        log(f"{len(todo)} shards to build: " + ", ".join(f"{s} {sum(t[0] == s for t in todo)}" for s in args.sources))
        pushes = Pushes(args.root, "cache", drop=True)  # the 40k run's caches would not fit the disk
        try:  # the lock is held until the last push ends, after a failure too
            for key in unpushed:
                pushes.push(key)
            if todo:
                built = build_shards_dual(args, todo, pushes) if args.direction == "both" else build_shards(args, todo, pushes)
            else:
                built = None
        finally:
            pushes.wait()
        # Each folder pushed to gets its manifest, from the rows kept as its shards were pushed (repo.Pushes),
        # so a run streams it (training/finetune/manifest.py).
        directions = DIRECTIONS if args.direction == "both" else (args.direction,)
        for key in sorted(set(unpushed) | {cache_key(d, source, args.heldout) for source, _ in todo for d in directions}):
            manifest.build(CacheFolder(CACHE_REPO, key), push=True, entries=cache_dir(args.root, key) / manifest.ENTRIES)
    if built:  # once every shard and manifest is on the Hub, as whatever waits on this line expects
        hours, wall = built
        log(f"done: {len(todo)} shards, {hours:.1f} h of Mimi audio in {wall / 3600:.2f} h "
            f"({hours * 3600 / max(wall, 1e-9):.0f}x RT)")
    elif not todo:  # a rerun that only pushed what an earlier run left
        log(f"done: nothing to build, {len(unpushed)} shards pushed")


def _make_prefetched_reader(
    root: Path, max_cer: float, grams: Any, todo: list[tuple[str, str]], drop_inputs: bool, prefetch: int,
    heldout: bool,
):
    """Prefetch up to `prefetch` shards' compressed parquets ahead of `read_shard`; with `heldout`, each source's
    shards keep only its validation rows."""
    from collections import deque

    pool = ThreadPoolExecutor(max(1, prefetch), thread_name_prefix="prefetch") if prefetch > 0 else None
    pending: dict[tuple[str, str], Future] = {}
    order = deque(todo)

    def fill() -> None:
        if pool is None:
            return
        while len(pending) < prefetch and order:
            nxt = order.popleft()
            pending[nxt] = pool.submit(fetch_shard_parts, root, nxt)

    fill()
    keep = {source: validation_rows(source) for source in {source for source, _ in todo}} if heldout else {}

    def read(key: tuple[str, str]) -> Shard:
        fut = pending.pop(key, None)
        fill()
        files = fut.result() if fut is not None else None
        return read_shard(root, max_cer, grams, key, drop_inputs, prefetched=files, keep=keep.get(key[0]))

    return read, pool


def build_shards(args: argparse.Namespace, todo: list[tuple[str, str]], pushes: Pushes) -> tuple[float, float]:
    """Builds `todo`, handing each source's folder to `pushes` as due; returns the hours of Mimi
    audio built and the build's wall time."""
    grams = eval_grams_of(args.sources)
    builder = Builder(
        args.device,
        Settings(args.max_frames, direction=args.direction),
        args.config_path,
        args.mimi_weight,
        args.tokenizer or DIRECTION_TOKENIZERS[args.direction],
        half_ctc=args.half_ctc,
    )
    gil = "on" if getattr(sys, "_is_gil_enabled", lambda: True)() else "off"
    log(f"models loaded; Python {sys.version.split()[0]}, the GIL {gil}")
    pushed = {s: time.monotonic() for s in args.sources}
    workers = args.workers or default_workers(args.device)
    read, prefetch_pool = _make_prefetched_reader(
        args.root, args.max_cer, grams, todo, args.drop_inputs, args.prefetch, args.heldout
    )
    try:
        with ThreadPoolExecutor(1) as writes:
            written: Future | None = None
            began, hours = time.monotonic(), 0.0
            for k, shard in enumerate(builder.run(todo, read, workers)):
                source, name = shard.key
                payload = builder.payload(shard, {"file": shard.file, "rows": shard.size},
                                          max_cer=SOURCES[source].max_cer if args.max_cer is None else args.max_cer)
                if written is not None:
                    written.result()
                key = cache_key(args.direction, source, args.heldout)
                written = writes.submit(write, payload, cache_dir(args.root, key) / shard_file(name))
                hours += mimi_hours(shard.samples)
                now = time.monotonic()
                log(f"{source}/{name}: {summary(shard, hours, now - began)} [{k + 1}/{len(todo)}]")
                last_of_source = k + 1 == len(todo) or todo[k + 1][0] != source
                if last_of_source or now - pushed[source] > PUSH_S:
                    written.result()
                    pushes.push(key)
                    pushed[source] = now
            if written is not None:
                written.result()
            return hours, time.monotonic() - began
    finally:
        if prefetch_pool is not None:
            prefetch_pool.shutdown(wait=False, cancel_futures=True)


def build_shards_dual(args: argparse.Namespace, todo: list[tuple[str, str]], pushes: Pushes) -> tuple[float, float]:
    """Single-pass dual-direction CUDA build (`vi-en` and `en-vi` simultaneously)."""
    if args.device != "cuda":
        raise ValueError("--direction both is supported on --device cuda only")
    grams = eval_grams_of(args.sources)
    builder = DualBuilder(
        Settings(args.max_frames, direction="vi-en"),
        Settings(args.max_frames, direction="en-vi"),
        args.config_path,
        args.mimi_weight,
        DIRECTION_TOKENIZERS["vi-en"],
        DIRECTION_TOKENIZERS["en-vi"],
    )
    gil = "on" if getattr(sys, "_is_gil_enabled", lambda: True)() else "off"
    log(f"dual models loaded (vi-en + en-vi); Python {sys.version.split()[0]}, the GIL {gil}")
    pushed = {s: time.monotonic() for s in args.sources}
    workers = args.workers or default_workers(args.device)
    read, prefetch_pool = _make_prefetched_reader(
        args.root, args.max_cer, grams, todo, args.drop_inputs, args.prefetch, args.heldout
    )
    try:
        with ThreadPoolExecutor(2) as writes:
            written: list[Future] = []
            began, hours = time.monotonic(), 0.0
            for k, (sh_ve, sh_ev) in enumerate(builder.run(todo, read, workers)):
                source, name = sh_ve.key
                for fut in written:
                    fut.result()
                written = []
                for d, sh in (("vi-en", sh_ve), ("en-vi", sh_ev)):
                    key = cache_key(d, source, args.heldout)
                    dst = cache_dir(args.root, key) / shard_file(name)
                    if not dst.exists():
                        pl = builder.payload(d, sh, {"file": sh.file, "rows": sh.size},
                                             max_cer=SOURCES[source].max_cer if args.max_cer is None else args.max_cer)
                        written.append(writes.submit(write, pl, dst))
                hours += mimi_hours(sh_ve.samples) + mimi_hours(sh_ev.samples)
                now = time.monotonic()
                log(f"{source}/{name} [vi-en]: {summary(sh_ve, hours, now - began)} [{k + 1}/{len(todo)}]")
                log(f"{source}/{name} [en-vi]: {summary(sh_ev, hours, now - began)} [{k + 1}/{len(todo)}]")
                last_of_source = k + 1 == len(todo) or todo[k + 1][0] != source
                if last_of_source or now - pushed[source] > PUSH_S:
                    for fut in written:
                        fut.result()
                    written = []
                    for d in DIRECTIONS:
                        pushes.push(cache_key(d, source, args.heldout))
                    pushed[source] = now
            for fut in written:
                fut.result()
            return hours, time.monotonic() - began
    finally:
        if prefetch_pool is not None:
            prefetch_pool.shutdown(wait=False, cancel_futures=True)


def main() -> None:
    args = parse_args()
    {"build": build}[args.step](args)


if __name__ == "__main__":
    main()
