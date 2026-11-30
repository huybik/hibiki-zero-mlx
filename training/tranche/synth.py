#!/usr/bin/env python
"""Synthetic voices in the tranche's real sources: a scored row's `synth_score` is `lab260/Spectra-AASIST3`'s
(Apache-2.0) bona fide logit on its first 4.04 s at 16 kHz after 0.97 pre-emphasis, higher = more human; a row is
synthetic under SYNTH_BELOW of its language, the score 1% of human clips fall under
([data-40k](../../docs/agent-memory/data-40k.md#synthetic-voices)).

Flags go by video (of 128 YODAS3 vi videos with 3+ sampled rows, 92% all flagged or none), so a doc's PROBES rows,
spread over it, are scored first, and all its rows only when they disagree; a single-row doc (vietspeech, vivoice)
is scored whole. Each segments shard on the Hub gives <root>/<source>/synth/<shard>.parquet: `id`, `synth_score`
(float32: the row's own score, else its doc's probes' mean, which is under SYNTH_BELOW exactly when they all are) and
`synth_own` (bool), in the segments' order, pushed with those written since at most every yodas.PUSH_EVERY_S. A rerun
skips shards written here or on the Hub.

The detector runs compiled (Inductor max-autotune, TF32): 400 windows/s on the 5090 against 120 eager, its scores
within 0.15 of eager fp32's (p99 0.09, no threshold flips on 1,024 clips); bf16 would flip some. Rows are decoded in
CPU processes (Opus, then soxr to 16 kHz) while the GPU scores. In the vieneu env, which has Triton, the GPU to itself:
  /workspace/envs/vieneu/bin/python -m training.tranche.synth yodas_more yodas yodas2 vietspeech vivoice yodas_en
"""
from __future__ import annotations

import argparse
import os
import queue
import sys
import time
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

MODEL, REVISION = "lab260/Spectra-AASIST3", "8708221812890374247ad5a8b88c38264fa52d41"
RATE, WINDOW = 16_000, 64_600  # the detector's 4.04 s window at 16 kHz
BATCH = 128  # one compiled shape: a short batch is padded
PROBES = {"vi": 5, "en": 3}  # a doc's rows scored first
# Under it a first window is synthetic (calibrated 2026-11-30 on the clips of data-40k#synthetic-voices, through the
# tranche's Opus). Vietnamese scores part in two: our VieNeu TTS p99 2.8, FLEURS vi p1 7.15, GigaSpeech 2 (human
# YouTube) p2 3.7; at 3.0, between them, 99.0% of the TTS is flagged, 0.4% of FLEURS, 1.6% of GigaSpeech 2 (4.1% at
# FLEURS's 1%). English has no such gap (VieNeu p50 -1.1): FLEURS and Common Voice's 1%, flagging 99.0% of VieNeu,
# 60% of VoxCPM2.
SYNTH_BELOW = {"vi": 3.0, "en": -0.53}
CHUNK = 64  # rows a decoding job
AHEAD = 3  # shards being scored at once, and as many read ahead
READERS = 2  # threads downloading and reading shards: a YODAS3 en shard takes ~5 s, its probes ~4 s of the GPU


def window(audio: bytes) -> np.ndarray:
    """A row's Opus -> its first WINDOW samples at 16 kHz (a short clip tiled, as the detector's own code does)."""
    import soxr

    from training.audio.decode import decode

    pcm, rate = decode(audio)
    x = soxr.resample(pcm, rate, RATE).astype(np.float32, copy=False)
    return np.tile(x, WINDOW // max(len(x), 1) + 1)[:WINDOW] if len(x) < WINDOW else x[:WINDOW]


def windows(audios: list[bytes]) -> np.ndarray:
    """A decoding job's rows' windows. In a decoding process."""
    return np.stack([window(a) for a in audios])


class Detector:
    """Spectra-AASIST3 compiled for BATCH windows at a time."""

    def __init__(self) -> None:
        import torch
        from huggingface_hub import hf_hub_download

        sys.path.insert(0, os.path.dirname(hf_hub_download(MODEL, "model.py", revision=REVISION)))
        from model import SpectraAASIST3  # its own code: transformers' auto classes do not know it

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        self.torch = torch
        self.model = torch.compile(SpectraAASIST3.from_pretrained(MODEL, revision=REVISION).cuda().eval(),
                                   mode="max-autotune-no-cudagraphs")

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Windows (n <= BATCH, WINDOW) -> their scores."""
        torch, n = self.torch, len(x)
        x = np.concatenate([x, np.zeros((BATCH - n, WINDOW), np.float32)]) if n < BATCH else x
        with torch.inference_mode():
            v = torch.from_numpy(x).cuda(non_blocking=True)
            v = torch.cat([v[:, :1], v[:, 1:] - 0.97 * v[:, :-1]], dim=1)  # pre-emphasis, as its card says
            return self.model(v)[:n, 1].float().cpu().numpy()


class Shard:
    """One shard's rows and their scores as they come."""

    def __init__(self, source: str, name: str, path: Path, lang: str) -> None:
        import pyarrow.parquet as pq

        t = pq.read_table(path, columns=["id", "doc", "audio"])
        path.unlink()
        self.source, self.name, self.below = source, name, SYNTH_BELOW[lang]
        self.ids = t.column("id").to_pylist()
        self.audio = t.column("audio")  # as Arrow: only the scored rows' bytes become Python objects
        self.docs: dict[str, list[int]] = {}
        for i, doc in enumerate(t.column("doc").to_pylist()):
            self.docs.setdefault(doc, []).append(i)
        self.probes = {doc: [rows[round(j * (len(rows) - 1) / max(k - 1, 1))] for j in range(k)]
                       for doc, rows in self.docs.items() if (k := min(PROBES[lang], len(rows)))}
        self.scores = np.full(len(self.ids), np.nan, np.float32)
        self.left, self.mixed, self.probed, self.began = 0, 0, False, time.monotonic()

    def rest(self) -> list[int]:
        """Once the probes are scored: the other rows of the docs whose probes disagree."""
        out = []
        for doc, probes in self.probes.items():
            flagged = sum(self.scores[i] < self.below for i in probes)
            if 0 < flagged < len(probes) and len(self.docs[doc]) > len(probes):
                self.mixed += 1
                out += [i for i in self.docs[doc] if np.isnan(self.scores[i])]
        self.probed = True
        return out

    def table(self):
        import pyarrow as pa

        own = ~np.isnan(self.scores)
        score = self.scores.copy()
        for doc, probes in self.probes.items():
            mean = float(np.mean(self.scores[probes]))
            for i in self.docs[doc]:
                if not own[i]:
                    score[i] = mean
        return pa.table({"id": pa.array(self.ids, pa.string()), "synth_score": pa.array(score, pa.float32()),
                         "synth_own": pa.array(own, pa.bool_())})


def run(args: argparse.Namespace) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi

    from training.tranche.repo import REPO, SOURCES, an_token, log, push_files, retried
    from training.tranche.yodas import PUSH_EVERY_S, download

    hub = set(HfApi(token=an_token()).list_repo_files(REPO, repo_type="dataset"))
    todo = []
    for source in args.sources:
        names = sorted(Path(f).stem for f in hub if f.startswith(f"{source}/segments/") and f.endswith(".parquet"))
        done = [n for n in names if f"{source}/synth/{n}.parquet" in hub or (args.root / source / "synth" / f"{n}.parquet").exists()]
        todo += [(source, n) for n in names if n not in done]
        log(f"synth {source}: {len(names) - len(done)} of {len(names)} shards to score")
    if args.limit:
        todo = todo[:args.limit]
    if args.push and (unpushed := [f"{s}/synth/{p.name}" for s in args.sources
                                   for p in sorted((args.root / s / "synth").glob("*.parquet"))
                                   if f"{s}/synth/{p.name}" not in hub]):
        retried(f"synth: {len(unpushed)} written before", push_files, args.root, unpushed, "synth: earlier shards")
    scratch = args.root / ".synth-download"
    url = lambda source, n: f"https://huggingface.co/datasets/{REPO}/resolve/main/{source}/segments/{n}.parquet"  # noqa: E731
    reader = ThreadPoolExecutor(READERS, thread_name_prefix="read")
    decoders = ProcessPoolExecutor(args.workers, mp_context=get_context("spawn"))
    pusher = ThreadPoolExecutor(1, thread_name_prefix="push")
    detector = Detector()
    ready: queue.Queue = queue.Queue()  # (shard, rows, their windows' future) as decoding jobs finish
    waiting: list[str] = []  # written, not yet in a commit
    pushes: list[Future] = []
    last_push = [time.monotonic()]

    def read(source: str, name: str) -> Shard:
        return Shard(source, name, download(url(source, name), scratch / source / f"{name}.parquet"),
                     SOURCES[source].lang)

    def decode(shard: Shard, rows: list[int]) -> None:
        shard.left += len(rows)
        for k in range(0, len(rows), CHUNK):
            chunk = rows[k:k + CHUNK]
            audio = shard.audio.take(pa.array(chunk)).combine_chunks().field("bytes").to_pylist()
            job = decoders.submit(windows, audio)
            job.add_done_callback(lambda f, s=shard, c=chunk: ready.put((s, c, f)))

    def push(now: bool) -> None:
        if args.push and waiting and (now or time.monotonic() - last_push[0] >= PUSH_EVERY_S):
            what = f"synth {waiting[0]}..{waiting[-1]}"
            pushes.append(pusher.submit(retried, what, push_files, args.root, list(waiting), what))
            waiting.clear()
            last_push[0] = time.monotonic()
        for done in [p for p in pushes if p.done()]:  # a push that failed its retries stops the run
            pushes.remove(done)
            done.result()

    def finish(shard: Shard) -> None:
        table = shard.table()
        dst = args.root / shard.source / "synth" / f"{shard.name}.parquet"
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".part")
        pq.write_table(table, tmp, compression="zstd")
        tmp.replace(dst)
        flagged = float((table.column("synth_score").to_numpy() < shard.below).mean())
        log(f"synth {shard.source} {shard.name}: {len(shard.ids)} rows, {int(table.column('synth_own').to_numpy().sum())} "
            f"scored, {len(shard.docs)} docs ({shard.mixed} mixed), {flagged:.1%} flagged, in "
            f"{time.monotonic() - shard.began:.0f} s")
        waiting.append(f"{shard.source}/synth/{shard.name}.parquet")
        push(now=False)

    def advance(shard: Shard) -> None:
        """A shard with no rows left to score: its probes' disagreeing docs' rows next, else written."""
        if not shard.probed and (rest := shard.rest()):
            decode(shard, rest)
            return
        active.remove(shard)
        shard.audio = None
        finish(shard)

    reads = [reader.submit(read, *t) for t in todo[:2 * AHEAD]]
    started = len(reads)
    active: set[Shard] = set()
    rows: list[tuple[Shard, int]] = []  # decoded, not yet scored, in order
    x = np.zeros((0, WINDOW), np.float32)
    t0, scored, last_log = time.monotonic(), 0, time.monotonic()
    try:
        while reads or active:
            while reads and len(active) < AHEAD and (reads[0].done() or not active):
                shard = reads.pop(0).result()
                active.add(shard)
                decode(shard, [i for p in shard.probes.values() for i in p])
                if not shard.left:  # a shard of no rows (YODAS3 vi 0077-0078 had no captions)
                    advance(shard)
                if started < len(todo):
                    reads.append(reader.submit(read, *todo[started]))
                    started += 1
            try:
                shard, chunk, job = ready.get(timeout=0.2)
                rows += [(shard, i) for i in chunk]
                x = np.concatenate([x, job.result()])
                if len(rows) < BATCH:
                    continue
            except queue.Empty:
                if not rows:
                    continue
            n = min(BATCH, len(rows))  # a full batch, or what there is when no more is coming yet
            got = detector(x[:n])
            touched = set()
            for (shard, i), score in zip(rows[:n], got, strict=True):
                shard.scores[i] = score
                shard.left -= 1
                touched.add(shard)
            rows, x, scored = rows[n:], x[n:], scored + n
            for shard in touched:
                if not shard.left:
                    advance(shard)
            if time.monotonic() - last_log >= 300:
                log(f"synth: {scored} windows, {scored / (time.monotonic() - t0):.0f}/s")
                last_log = time.monotonic()
        push(now=True)
        for done in pushes:
            done.result()
    finally:
        decoders.shutdown(wait=False, cancel_futures=True)
        reader.shutdown(wait=False, cancel_futures=True)
        pusher.shutdown(wait=False, cancel_futures=True)


def main() -> None:
    from training.paths import cpu_budget
    from training.tranche.repo import ROOT

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sources", nargs="+")
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--workers", type=int, default=max(1, int(cpu_budget()) - 2), help="decoding processes")
    p.add_argument("--limit", type=int, default=0, help="score only the first N shards to do (a check)")
    p.add_argument("--push", action=argparse.BooleanOptionalAction, default=True)
    run(p.parse_args())


if __name__ == "__main__":
    main()
