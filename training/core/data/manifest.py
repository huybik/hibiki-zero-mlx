"""A grounded cache folder as a run reads it: the plan of its rows, one table for the whole folder
(`manifest.parquet`, beside its shards on the Hub), and each shard's codes, which `fetch.py` brings
as the plan reaches them. A run plans every row from the manifests alone, so it starts as soon as
they are on the box (~0.7% of a folder's bytes) and its codes stream in behind it.

A run names each cache as a Hub folder, `hf://datasets/<owner>/<repo>/<path>` (`CacheFolder`),
held on the box under `data/hub/<owner>/<repo>/<path>/`. The manifest holds a row per cache row,
shard by shard in name order: its id, doc and seq, lengths (frames, source, target, delay), whether
its English is OCR-damaged (`ocr_damaged`), and its text track's tokens (every entry not PAD,
its text EOS included, by frame from the row's start); and per shard its name, SHA-256, size,
direction, tokenizer and the ids its build rejected for the aligner's frame grids. A run checks
the manifest against the folder's shards on the Hub and refuses a stale one, so a shard added,
changed or deleted never goes unnoticed.

    python -m training.core.data.manifest build [--push] FOLDER...

builds a folder's manifest from its shards on the Hub, each downloaded once (a shard the folder's
manifest already holds at the same SHA-256 is not), into its folder under `data/hub/`; --push
commits it beside the shards (the anquachdev repositories with `HF_TOKEN_AN`). Run it once a
cache folder is complete, and again whenever its shards change. The tranche cache build needs no
such pass: it keeps each shard's manifest rows as it pushes the shard (`save_entry`) and builds
its folders' manifests from them at its end.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from training.core.data.timing import CAPACITY_REASONS
from training.core.hub import read_file, retried
from training.core.paths import CACHE_FORMAT, DEFAULT_DIRECTION, DEFAULT_TOKENIZER, REPO_ROOT, log

FRAME_RATE = 12.5
PHOMT_ID = re.compile(r"^(phomt_s\d+)r(\d+)$")  # consecutive rows of one source chunk: doc, seq
MANIFEST = "manifest.parquet"
ENTRIES = ".manifest"  # a cache folder's per-shard manifest rows, on the machine that built it (`save_entry`)
# 1: the first. A new version refuses every manifest of another, so each folder is built again.
MANIFEST_VERSION = 1
HUB_ROOT = REPO_ROOT / "data" / "hub"
BUILD_WORKERS = 8  # shards downloaded and read at once by `build`


@dataclass(frozen=True)
class Layout:
    """The cache's code layout, shared by every shard of a run."""

    dep_q: int  # target codebooks, rows 1..dep_q; the source follows
    card: int  # audio cardinality, also the source EOS
    pad_id: int  # text PAD

    @property
    def rows(self) -> int:
        return 1 + 2 * self.dep_q


# Libriheavy's text is its books' text, and some books were scanned badly: the reader says
# "yesterday" where the text reads "ye^erday" or "suppHed". That text is a wrong target for
# Vietnamese to English and was a wrong source for the Vietnamese translation, so `rows.load_rows`
# leaves such rows out of both directions (en-speech-corpus.md#quality-filters). Manifests record the
# rows it matches when they are built: changing it needs a new MANIFEST_VERSION.
OCR_MARK = re.compile(
    r"[\^{}|\\<>~•¬©®¥■«»]"  # a glyph no reader says: ye^erday, dumb¬ founded, {348} (a page number)
    r"|(?<!\d)(?<!\d )[£¢](?!\s?\d)"  # a currency sign without an amount: o£ hie (not 12£, £5)
    r"|â€|‚Ä|ŌĆ|├"  # UTF-8 text decoded in another encoding: Dante‚Äôs, IŌĆÖm
    r"|\b(?!Mc|Mac|De|Du|La|Le|Van|Von|Fitz)[A-Za-z]*[a-z][A-Z]"  # a capital inside a word: suppHed, caveNo
)


def ocr_damaged(sample: dict[str, Any]) -> bool:
    """Whether a cache row is a Libriheavy row whose English text carries an `OCR_MARK`. Other
    sources' English is typed (Common Voice, PhoMT) or machine-made (the tranche), and it writes
    names such as YouTube."""
    return str(sample["id"]).startswith("libriheavy/") and OCR_MARK.search(sample["text_en"]) is not None


@dataclass(frozen=True)
class CacheFolder:
    """A cache folder on the Hub: a dataset repository and a path in it."""

    repo: str  # <owner>/<name>
    path: str

    @classmethod
    def parse(cls, text: str) -> CacheFolder:
        match = re.fullmatch(r"hf://datasets/([^/]+/[^/]+)/(.+?)/?", str(text))
        if match is None:
            raise ValueError(f"{text}: a cache folder is hf://datasets/<owner>/<repo>/<path>")
        return cls(match.group(1), match.group(2))

    def __str__(self) -> str:
        return f"hf://datasets/{self.repo}/{self.path}"

    @property
    def local(self) -> Path:
        return HUB_ROOT / self.repo / self.path


@dataclass(frozen=True)
class ShardInfo:
    """A shard as its folder's manifest records it."""

    name: str  # shard_<stem>.pt
    sha256: str
    size: int  # the .pt's bytes
    rows: int
    frames: int  # its rows' frames, all together
    direction: str  # <source>-<target>
    tokenizer: str
    capacity: list[str]  # ids its build rejected for the aligner's frame grids (`CAPACITY_REASONS`)


@dataclass(frozen=True)
class Manifest:
    folder: CacheFolder
    revision: str  # the repository's commit its shards were listed at, which they are fetched at
    layout: Layout
    shards: list[ShardInfo]
    table: pa.Table  # a row per cache row, `shards` in order


def shard_table(payload: dict[str, Any], name: str) -> tuple[pa.Table, Layout, dict[str, Any]]:
    """A shard's manifest rows, its layout, and its `ShardInfo` fields but for its SHA-256 and
    size, from the shard's contents (`torch.load`)."""
    if payload.get("format") != CACHE_FORMAT:
        raise RuntimeError(f"Unsupported cache format in {name}")
    if float(payload["frame_rate"]) != FRAME_RATE:
        raise RuntimeError(f"{name} has frame rate {payload['frame_rate']}")
    config = payload["config"]
    layout = Layout(dep_q=int(config["dep_q"]), card=int(config["card"]), pad_id=int(config["existing_text_padding_id"]))
    if 2 * layout.dep_q != int(config["n_q"]):
        raise RuntimeError(f"{name} has unequal source and target codebooks")
    # A sample's vi_frames and en_frames are each language's clip; the direction says which is heard.
    direction = payload.get("direction", DEFAULT_DIRECTION)
    source, target = direction.split("-")
    columns: dict[str, list[Any]] = {key: [] for key in (
        "id", "doc", "seq", "frames", "source_frames", "target_frames", "delay_frames", "ocr")}
    token_frames, token_ids, counts = [], [], []
    for sample in payload["samples"]:
        codes = sample["codes"]
        if codes.dtype != torch.int32 or codes.ndim != 2 or codes.shape[0] != layout.rows:
            raise RuntimeError(f"{name} id={sample['id']} codes are {codes.dtype} {tuple(codes.shape)}")
        row_id = str(sample["id"])
        match = PHOMT_ID.match(row_id)
        doc, seq = ((str(sample["doc"]), int(sample["seq"])) if "doc" in sample
                    else (match.group(1), int(match.group(2))) if match else (None, 0))
        for key, value in (("id", row_id), ("doc", doc), ("seq", seq), ("frames", int(codes.shape[1])),
                           ("source_frames", int(sample[f"{source}_frames"])),
                           ("target_frames", int(sample[f"{target}_frames"])),
                           ("delay_frames", int(sample["target_delay_frames"])), ("ocr", ocr_damaged(sample))):
            columns[key].append(value)
        text = codes[0].numpy()
        where = np.nonzero((text != layout.pad_id) & (text >= 0))[0]
        token_frames.append(where.astype(np.int16))
        token_ids.append(text[where].astype(np.int32))
        counts.append(len(where))
    offsets = pa.array(np.concatenate([[0], np.cumsum(counts)]).astype(np.int32))

    def flat(parts: list[np.ndarray], dtype: type) -> np.ndarray:
        return np.concatenate(parts) if parts else np.empty(0, dtype)

    table = pa.table({
        "id": pa.array(columns["id"], pa.string()),
        "doc": pa.array(columns["doc"], pa.string()),
        "seq": pa.array(columns["seq"], pa.int32()),
        **{key: pa.array(columns[key], pa.int32())
           for key in ("frames", "source_frames", "target_frames", "delay_frames")},
        "ocr": pa.array(columns["ocr"], pa.bool_()),
        "token_frames": pa.ListArray.from_arrays(offsets, pa.array(flat(token_frames, np.int16))),
        "token_ids": pa.ListArray.from_arrays(offsets, pa.array(flat(token_ids, np.int32))),
    })
    info = {"name": name, "rows": table.num_rows, "frames": int(sum(columns["frames"])), "direction": direction,
            "tokenizer": payload.get("tokenizer", DEFAULT_TOKENIZER.name),
            "capacity": [str(item["id"]) for item in payload.get("rejected", [])
                         if any(reason in item["reason"] for reason in CAPACITY_REASONS)]}
    return table, layout, info


def load_payload(data: bytes) -> dict[str, Any]:
    return torch.load(io.BytesIO(data), map_location="cpu")


def entry(data: bytes, name: str) -> tuple[pa.Table, Layout, dict[str, Any]]:
    """A shard's manifest rows, layout and `ShardInfo` fields, from its bytes."""
    table, layout, info = shard_table(load_payload(data), name)
    return table, layout, info | {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}


def save_entry(path: Path) -> None:
    """Keep the manifest rows of the shard at `path` in its folder's ENTRIES, for `build` once the
    shard is gone from here (the tranche cache build deletes each it pushed)."""
    out = path.parent / ENTRIES / f"{path.stem}.parquet"
    table, layout, info = entry(path.read_bytes(), path.name)
    out.parent.mkdir(exist_ok=True)
    meta = {"version": MANIFEST_VERSION, "layout": asdict(layout), "shard": info}
    table = table.replace_schema_metadata({b"entry": json.dumps(meta).encode()})
    temporary = out.with_name(f".{out.name}.tmp")
    pq.write_table(table, temporary, compression="zstd")
    temporary.rename(out)


def saved_entry(entries: Path, name: str, sha256: str) -> tuple[pa.Table, Layout, dict[str, Any]] | None:
    """The shard's rows `save_entry` kept, if it kept them for this SHA-256 and MANIFEST_VERSION."""
    path = entries / f"{Path(name).stem}.parquet"
    if not path.is_file():
        return None
    table = pq.read_table(path)
    meta = json.loads(table.schema.metadata[b"entry"])
    if meta["shard"]["sha256"] != sha256 or meta.get("version") != MANIFEST_VERSION:
        return None
    return table.replace_schema_metadata(None), Layout(**meta["layout"]), meta["shard"]


@dataclass(frozen=True)
class Listing:
    """A folder on the Hub: the repository's commit it was listed at, its shards (name: SHA-256
    and size) and whether it holds a manifest."""

    revision: str
    shards: dict[str, tuple[str, int]]
    manifest: bool


def hub_revisions(repos: list[str]) -> dict[str, str]:
    """Each dataset repository's current commit: a run lists its folders at these, and a resume at
    the same, so a later push to a folder changes neither's plan. A repository that is not there
    (or not readable with this token) fails at once."""
    from huggingface_hub import HfApi
    from huggingface_hub.errors import RepositoryNotFoundError

    def commit(repo: str) -> str | None:
        try:
            return HfApi().repo_info(repo, repo_type="dataset").sha
        except RepositoryNotFoundError:
            return None

    revisions = {repo: retried(f"reading {repo}'s commit", lambda repo=repo: commit(repo)) for repo in dict.fromkeys(repos)}
    if missing := [repo for repo, revision in revisions.items() if revision is None]:
        raise RuntimeError(f"no dataset repository {', '.join(missing)} on the Hub (or not readable with this token)")
    return revisions


def hub_listing(folder: CacheFolder, revision: str) -> Listing:
    """The folder at the repository's commit `revision`. A folder, repository or commit that is not
    there fails at once: no retry mends it."""
    from huggingface_hub import HfApi
    from huggingface_hub.errors import (
        EntryNotFoundError,
        RepositoryNotFoundError,
        RevisionNotFoundError,
    )

    def listing() -> Listing | None:
        files, manifest = {}, False
        try:
            items = list(HfApi().list_repo_tree(folder.repo, path_in_repo=folder.path, revision=revision,
                                                repo_type="dataset"))
        except (EntryNotFoundError, RepositoryNotFoundError, RevisionNotFoundError):
            return None
        for item in items:
            name = item.path.rsplit("/", 1)[-1]
            manifest |= name == MANIFEST
            if re.fullmatch(r"shard_.+\.pt", name) and getattr(item, "lfs", None) is not None:
                files[name] = (item.lfs.sha256, int(item.size))
        return Listing(revision, dict(sorted(files.items())), manifest)

    found = retried(f"listing {folder}", listing)
    if found is None or not found.shards:
        raise RuntimeError(f"{folder} holds no shard_*.pt on the Hub at {revision[:8]} (or is not readable with this token)")
    return found


def fetch_manifest(folder: CacheFolder, listing: Listing) -> Path:
    """The Hub's manifest of the folder, downloaded to `folder.local`."""
    path = folder.local / MANIFEST
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{MANIFEST}.tmp")
    temporary.write_bytes(read_file(folder.repo, f"{folder.path}/{MANIFEST}", revision=listing.revision))
    temporary.rename(path)
    return path


def read_manifest(path: Path, folder: CacheFolder, revision: str) -> Manifest | None:
    """The manifest at `path`, or None if it is of another MANIFEST_VERSION (built again, it is not reused)."""
    meta = json.loads(pq.read_schema(path).metadata[b"manifest"])
    if meta["version"] != MANIFEST_VERSION:
        return None
    return Manifest(folder, revision, Layout(**meta["layout"]), [ShardInfo(**shard) for shard in meta["shards"]],
                    pq.read_table(path))


def stale(manifest: Manifest, shards: dict[str, tuple[str, int]]) -> bool:
    return {shard.name: (shard.sha256, shard.size) for shard in manifest.shards} != shards


def load(folder: CacheFolder, revision: str) -> Manifest:
    """The folder's manifest at the repository's commit `revision`, matching its shards there: the
    copy on the box, or the Hub's, downloaded once. A manifest that lists other shards (one added,
    changed or deleted) or is of another MANIFEST_VERSION raises."""
    listing = hub_listing(folder, revision)
    path = folder.local / MANIFEST
    if path.is_file():
        manifest = read_manifest(path, folder, listing.revision)
        if manifest is not None and not stale(manifest, listing.shards):
            return manifest
    rebuild = f"(python -m training.core.data.manifest build --push {folder})"
    if not listing.manifest:
        raise RuntimeError(f"{folder} has no manifest on the Hub: build it {rebuild}")
    manifest = read_manifest(fetch_manifest(folder, listing), folder, listing.revision)
    if manifest is None:
        raise RuntimeError(f"{folder}'s manifest is not version {MANIFEST_VERSION}: build it again {rebuild}")
    if stale(manifest, listing.shards):
        raise RuntimeError(f"{folder}'s manifest lists other shards than the Hub holds: build it again {rebuild}")
    return manifest


def load_all(folders: list[CacheFolder], revisions: dict[str, str]) -> dict[CacheFolder, Manifest]:
    """`load` of each folder at its repository's commit in `revisions`, listed and downloaded side by side."""
    with ThreadPoolExecutor(8) as pool:
        return dict(zip(folders, pool.map(lambda folder: load(folder, revisions[folder.repo]), folders), strict=True))


def build(folder: CacheFolder, push: bool, entries: Path | None = None) -> None:
    """Write the folder's manifest from its shards on the Hub into `folder.local`, and with `push`
    commit it there. A shard whose rows `entries` holds (`save_entry`) is not downloaded."""
    from huggingface_hub import HfApi

    listing = hub_listing(folder, hub_revisions([folder.repo])[folder.repo])
    revision, shards = listing.revision, listing.shards
    old: dict[str, tuple[pa.Table, dict[str, Any]]] = {}  # name: rows and info of the folder's current manifest
    path = folder.local / MANIFEST
    path.parent.mkdir(parents=True, exist_ok=True)
    current = read_manifest(path, folder, revision) if path.is_file() else None
    if current is None and listing.manifest:
        current = read_manifest(fetch_manifest(folder, listing), folder, revision)
    layout: Layout | None = None
    if current is not None:
        layout = current.layout
        starts = np.concatenate([[0], np.cumsum([shard.rows for shard in current.shards])])
        old = {shard.name: (current.table.slice(int(starts[i]), shard.rows), asdict(shard))
               for i, shard in enumerate(current.shards) if shards.get(shard.name) == (shard.sha256, shard.size)}
    todo = [name for name in shards if name not in old]
    log(f"{folder}: {len(shards)} shards, {len(old)} already in its manifest, {len(todo)} to read")
    done: dict[str, tuple[pa.Table, dict[str, Any]]] = {}
    lock = threading.Lock()

    def read(name: str) -> None:
        nonlocal layout
        sha256, size = shards[name]
        got = saved_entry(entries, name, sha256) if entries is not None else None
        if got is None:
            data = read_file(folder.repo, f"{folder.path}/{name}", revision=revision)
            if (digest := hashlib.sha256(data).hexdigest()) != sha256:
                raise RuntimeError(f"{folder}/{name}: SHA-256 {digest}, the Hub lists {sha256}")
            got = entry(data, name)
        table, shard_layout, info = got
        with lock:
            if layout is not None and shard_layout != layout:
                raise RuntimeError(f"{folder}/{name} has layout {shard_layout}, its folder {layout}")
            layout = shard_layout
            done[name] = table, info
            if len(done) % 50 == 0 or len(done) == len(todo):
                log(f"{folder}: read {len(done)} of {len(todo)} shards")

    with ThreadPoolExecutor(BUILD_WORKERS) as pool:
        list(pool.map(read, todo))
    parts = [(old | done)[name] for name in shards]
    table = pa.concat_tables([part for part, _ in parts]).combine_chunks()
    meta = {"version": MANIFEST_VERSION, "layout": asdict(layout), "shards": [info for _, info in parts]}
    table = table.replace_schema_metadata({b"manifest": json.dumps(meta).encode()})
    temporary = path.with_name(f".{MANIFEST}.tmp")
    pq.write_table(table, temporary, compression="zstd")
    temporary.rename(path)
    log(f"{folder}: wrote {path} ({table.num_rows:,} rows, {path.stat().st_size / 1e6:.1f} MB)")
    if push:
        owner = folder.repo.split("/")[0]
        token = os.environ["HF_TOKEN_AN"] if owner == "anquachdev" else None  # the tranche repositories' owner
        retried(f"pushing {folder}'s manifest", lambda: HfApi(token=token).upload_file(
            path_or_fileobj=str(path), path_in_repo=f"{folder.path}/{MANIFEST}", repo_id=folder.repo,
            repo_type="dataset", commit_message=f"{folder.path}: manifest of {len(shards)} shards"))
        log(f"{folder}: pushed its manifest")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    make = sub.add_parser("build")
    make.add_argument("--push", action="store_true")
    make.add_argument("folders", nargs="+", type=CacheFolder.parse)
    args = parser.parse_args()
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    for folder in args.folders:
        build(folder, args.push)


if __name__ == "__main__":
    main()
