"""The tranche repos' layout every stage reads and pushes by ([real-vi-tranche](../../../docs/agent-memory/real-vi-tranche.md#pipeline)):
the repos, the sources at their pinned commits, the segments' schema, a shard's parts read from the box or the Hub,
the pushes, and the log line the stages print. PhoAudiobook (its 224 shards of original chunks), viVoice (354) and
GigaSpeech 2 (240 archives) are in the tranche repo whole, each row with its asr_vi; YODAS3's tars are cut by
`ingest segments yodas` (Vietnamese) and `ingest segments yodas_en` (English, whose rows carry asr_en instead).

Every source goes to the public repos of the anquachdev account (`REPO`, `CACHE_REPO`), gated by the
sources' terms: GigaSpeech 2's own terms of access, which let a researcher share it with those who first
agree to them; PhoAudiobook with its author's permission (the user, 2026-11-06). A stage writes a shard's
part to <root>/<source>/<part>/<shard>.parquet (segments, text_en, en_audio, asr_vi; for an English source text_vi,
vi_audio, asr_en; the caches
<root>/cache/<source>/shard_<shard>.pt) and `push` uploads the folder. The segments' rows, sorted by seq within
a shard (`SCHEMA`):
  id, source
  doc       the recording the row comes from, as far as the corpus tells; a doc never spans
            shards. PhoAudiobook: one reader's run of chunks in rising time (it names no book);
            GigaSpeech 2: the recording; viVoice: the row itself (its rows are shuffled);
            YODAS3 (both languages): the video.
  seq       the row's order within its shard, and so within its doc
  speaker   the corpus's reader or channel, which can be a platform rather than one voice;
            none for GigaSpeech 2 and YODAS3, whose recordings may hold several voices
  start_s, end_s  the times the corpus names the clip by, within the recording; the trimmed
            audio can be seconds shorter than end - start, so seams come from alignment
  text      the corpus transcript (YODAS3: Qwen3-ASR's), in the source's language; duration_s, source_rate and audio
            {bytes, path} of the clip
"""
from __future__ import annotations

import json
import os
import re
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa

ROOT = Path("/workspace/tranche/repo")
# The sources the cleaning (training/tranche/clean.py) drops rows of before translation, by their language.
CLEANED = {"vi": ("yodas", "yodas_more", "yodas2", "vietspeech"), "en": ("yodas_en",)}
# Public, gated by the sources' terms (GigaSpeech 2's in full); the anquachdev account's, so pushes take
# HF_TOKEN_AN. REPO holds every part but the caches (beside PhoMT's synthetic pairs in data/), as
# <source>/<part>/<shard>; CACHE_REPO the caches, as <source>/shard_<shard>.pt.
REPO = "anquachdev/en-vi-speech-20k"
CACHE_REPO = "anquachdev/mimi-en-vi-speech-20k"
# Above 0.15 the corpus transcript and the clip differ by phrases (PhoAudiobook's repeated clauses);
# from 0.10 to 0.15 mostly the ASR's misses on names and loanwords, numbers and percentages spelled
# otherwise, a word at a cut edge (tranche-cache#gates). A source's own `max_cer` may differ.
MAX_CER = 0.15


@dataclass(frozen=True)
class Source:
    repo: str
    revision: str
    pattern: str  # the source shards, a regex over the repo's file names
    # Shards (by their parquet name) held out of training as an evaluation set of the tranche's own
    # distribution (eval_sets' giga-heldout): voice.py and the cache build skip them.
    heldout: frozenset[str] = frozenset()
    lang: str = "vi"  # the language its real clips speak: the other one is translated and voiced
    # The most the ASR's transcript and the corpus's (or the caption's) may differ, CER over `filters.spoken`: the
    # real side's gate (`filters.GATES`) at ingest, voice and the cache build.
    max_cer: float = MAX_CER


SOURCES = {
    "pho": Source("thivux/phoaudiobook", "f19f241", r"data/train-\d+-of-\d+\.parquet"),
    "vivoice": Source("capleaf/viVoice", "693e988", r"data/train-\d+-of-\d+\.parquet"),
    # Archives 86 and 98, drawn by random.Random(0).sample(range(74, 100), 2) from the 26 archives
    # not yet voiced or cached when they were held out (2026-11-09; 185 waits on its translation).
    "giga": Source("speechcolab/gigaspeech2", "8dc0d0e", r"data/vi/train/\d+\.tar\.gz",
                   heldout=frozenset({"86.parquet", "98.parquet"})),
    # YODAS3 (`espnet/yodas3` renamed): ~550 videos a tar, none in YODAS2 (training/tranche/yodas.py). Its transcript
    # is Qwen3-ASR's, the caption YouTube's ASR: two systems agreeing, so 0.15-0.25, where the caption is mostly the
    # one wrong (tranche-yodas#gate), is kept from tar 0023 on (the plan's dual-ASR agreement, 2026-11-28).
    "yodas": Source("espnet/yodas3.1", "3247e8cabda1e8e9418a6d8fe582e8c1abe75861", r"data/vi/audio/\d+\.tar",
                    max_cer=0.25),
    # What `yodas` left of YODAS3 vi's 80 tars (yodas.TAKEN_FROM): caption runs past its cap (60 min a video, 20 in
    # the pilot's tars 0000-0022) and those it cut but dropped, to 10 h a video; ~2.8k h kept expected, about half of
    # it synthetic voices by the detectors (data-40k#synthetic-voices: longer videos are more often TTS).
    "yodas_more": Source("espnet/yodas3.1", "3247e8cabda1e8e9418a6d8fe582e8c1abe75861", r"data/vi/audio/\d+\.tar",
                         max_cer=0.25),
    # YODAS3's English (2,045 tars): real English speech, the source of en-vi rows (and, where clean, the target of
    # vi-en ones), cut and heard as the Vietnamese tars are.
    "yodas_en": Source("espnet/yodas3.1", "3247e8cabda1e8e9418a6d8fe582e8c1abe75861", r"data/en/audio/\d+\.tar",
                       lang="en"),
    # YODAS2's Vietnamese (1,437 shards of ~10 h of whole videos; vi000 uploaders' captions, then vi100 and vi101
    # YouTube's ASR, in `--shards` order: 0-464, 465-964, 965-1436), cut at the pauses of its audio (yodas2.py).
    "yodas2": Source("espnet/yodas2", "631fc446cb1a41ee93a1d390a167c6e08c2597a3", r"data/vi\d{3}/audio/\d+\.tar\.gz",
                     max_cer=0.25),
    # VietSpeech (MMLab-UIT, Apache-2.0, gated with auto-approval: accepted for anquachdev 2026-11-30): 27 parquets of
    # 16 kHz single sentences, each row its own doc, heard as YODAS's (vietspeech.py). Vietnamese input only.
    "vietspeech": Source("NhutP/VietSpeech", "0f18688afa9b64ea515d3fdaad850999b86a0f52",
                         r"data/train-\d+-of-\d+\.parquet", max_cer=0.25),
}
SCHEMA = pa.schema([
    ("id", pa.string()), ("source", pa.string()), ("doc", pa.string()), ("seq", pa.int64()),
    ("speaker", pa.string()), ("start_s", pa.float64()), ("end_s", pa.float64()),
    ("text", pa.string()), ("duration_s", pa.float64()), ("source_rate", pa.int32()),
    ("audio", pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
])


def log(msg: str) -> None:
    """The local date and time, then `msg`: the pushes', the cache build's and YODAS's ingest's log line."""
    print(time.strftime("%Y-%m-%d %H:%M:%S"), msg, flush=True)


def shard_files(name: str) -> list[str]:
    """The source's shards in numeric order, as `--shards` slices them."""
    from huggingface_hub import HfApi

    src = SOURCES[name]
    return sorted((f for f in HfApi().list_repo_files(src.repo, repo_type="dataset", revision=src.revision)
                   if re.fullmatch(src.pattern, f)), key=lambda f: [int(n) for n in re.findall(r"\d+", f)])


def validation_rows(source: str) -> set[str]:
    """The ids of the held-out rows a source's validation cache holds (`training.tranche.eval_sets`'
    data/eval/<source>-heldout/validation.jsonl): with --heldout, voice.py voices only these and the cache build
    keeps only these."""
    from training.core.paths import REPO_ROOT

    path = REPO_ROOT / "data" / "eval" / f"{source}-heldout" / "validation.jsonl"
    return {json.loads(line)["id"] for line in path.open(encoding="utf-8")}


def an_token() -> str:
    """The write token of the anquachdev account, which owns REPO and CACHE_REPO; the stages that
    push read it at their start, so a missing one stops them before any work."""
    return os.environ["HF_TOKEN_AN"]


def part_file(root: Path, source: str, part: str, name: str) -> Path:
    """A shard's part (segments, text_en, en_audio, asr_vi): the box's own copy under `root` where a
    stage wrote one (each writes whole, by a rename, and keeps it after pushing, but ingest its segments), else the Hub's (the
    HF cache keeps it). The box's downloads through Xet run ~5 MB/s (`HF_HUB_DISABLE_XET=1`: ~140 MB/s), and a second copy in
    the HF cache doubles a shard's disk."""
    local = root / source / part / name
    if local.exists():
        return local
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(REPO, f"{source}/{part}/{name}", repo_type="dataset"))


def dropped(root: Path, source: str, name: str) -> dict[str, str]:
    """A shard's rows (`name`: its file's) the cleaning drops, id -> reason: its clean part, here or on the Hub, for a
    CLEANED source; none for another, which was not cleaned."""
    if source not in {s for sources in CLEANED.values() for s in sources}:
        return {}
    import pyarrow.parquet as pq

    t = pq.read_table(part_file(root, source, "clean", name), columns=["id", "drop"])
    return {i: d for i, d in zip(t.column("id").to_pylist(), t.column("drop").to_pylist(), strict=True) if d}


def read_parts(source: str, name: str, files: dict[str, Path], columns: dict[str, list[str]]) -> list[dict[str, Any]]:
    """The shard's rows with these columns of each part's file (segments' among them), in the
    segments' order."""
    import pyarrow.parquet as pq

    def get(part: str) -> list[dict[str, Any]]:
        return pq.read_table(files[part], columns=columns[part]).to_pylist()

    rows = get("segments")
    for part in [p for p in columns if p != "segments"]:
        other = get(part)
        if [r["id"] for r in other] != [r["id"] for r in rows]:
            raise RuntimeError(f"{source}/{part}/{name} does not hold the segments' rows in their order")
        for row, extra in zip(rows, other, strict=True):
            row.update(extra)
    return rows


def push(root: Path, source: str, part: str) -> None:
    """Upload <root>/<source>/<part> (cache: <root>/cache/<source>, to CACHE_REPO) to its tranche repo, only
    while it is gated; a rerun skips files already committed."""
    from huggingface_hub import HfApi

    api = HfApi(token=an_token())
    repo, folder, pattern = ((CACHE_REPO, root / "cache", f"{source}/*.pt") if part == "cache"
                             else (REPO, root, f"{source}/{part}/*.parquet"))
    gated(api, repo)
    api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=folder, allow_patterns=[pattern],
                      commit_message=f"{source} {part}")


def gated(api, repo: str) -> None:
    """Stop unless the repo is gated. A commit never creates the repo, so a missing one fails
    instead of appearing ungated."""
    if not api.dataset_info(repo).gated:
        raise SystemExit(f"{repo} is not gated: its sources may go only to those who accept their terms")


def push_files(root: Path, paths: list[str], what: str) -> None:
    """Commit these files under `root` to REPO at the same paths, in one commit, only while it is
    gated: unlike `push`, which hashes its whole folder again on every call, only these are read."""
    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi(token=an_token())
    gated(api, REPO)
    api.create_commit(REPO, [CommitOperationAdd(p, root / p) for p in paths], commit_message=what,
                      repo_type="dataset")


def retried(what: str, fn, *args) -> None:
    """A push `fn(*args)`, tried again after a transient Hub error, for the stages that push as they go."""
    an_token()  # a missing token is not a Hub error: fail now, not after the retries
    for attempt in range(4):
        try:
            fn(*args)
            log(f"pushed {what}")
            return
        except Exception as exc:  # noqa: BLE001 - the Hub's 5xx and timeouts come as many types
            # Printed here too: a push in a thread (`Pushes`) may never have its error read when the
            # stage fails first.
            again = f"again in {60 * 2 ** attempt} s" if attempt < 3 else "giving up"
            log(f"push {what} failed ({type(exc).__name__}: {exc}); {again}")
            if attempt == 3:
                raise
            time.sleep(60 * 2 ** attempt)


def push_part(root: Path, source: str, part: str) -> None:
    """`push`, tried again after a transient Hub error."""
    retried(f"{source} {part}", push, root, source, part)


class Pushes:
    """A stage's pushes (`push_part` of each of its parts, in their order), in order in one thread
    beside its work: in the cache build's loop each held the GPU idle ~13 min at the box's ~5 MB/s
    to the Hub (2026-11-10). A push that failed its retries is raised by the next `push` or `check`,
    and by `wait`, which returns once the last push is in. With `drop`, the files each push takes (a
    part's parquets, a cache folder's shards) are deleted here once it is in: the 40k run's voicing and
    caches would not fit the box's disk, and `upload_folder` hashes every file left in the folder on
    each push."""

    def __init__(self, root: Path, *parts: str, drop: bool = False) -> None:
        self.root, self.parts, self.drop = root, parts, drop
        self._thread = ThreadPoolExecutor(1, thread_name_prefix=f"push-{'-'.join(parts)}")
        self._pending: list[Future] = []

    def push(self, source: str) -> None:
        self.check()
        self._pending.append(self._thread.submit(self._push, source))

    def _push(self, source: str) -> None:
        for part in self.parts:
            # Listed before the push, so each is in it; one written meanwhile waits for the next
            folder, files = ((self.root / "cache" / source, "*.pt") if part == "cache"
                             else (self.root / source / part, "*.parquet"))
            taken = sorted(folder.glob(files))
            if part == "cache":  # the folder's manifest is built from these once the shards are gone (cache.build)
                from training.core.data.manifest import ENTRIES, save_entry

                for path in taken:
                    if not (folder / ENTRIES / f"{path.stem}.parquet").exists():
                        save_entry(path)
            push_part(self.root, source, part)
            for path in taken if self.drop else []:
                path.unlink()

    def check(self) -> None:
        for future in [f for f in self._pending if f.done()]:
            self._pending.remove(future)
            future.result()

    def wait(self) -> None:
        self._thread.shutdown()
        for future in self._pending:
            future.result()
