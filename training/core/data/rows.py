"""The cache rows a run trains on (`load_rows`), planned from their folders' manifests
(`manifest.py`) and read from their shards' codes (`Codes`) once the plan reaches them (`fetch.py`).

A row's target never runs ahead of its source (`start_floor`): it starts at its cached delay, or
later where a target token would otherwise come before the source it translates has been heard.
The source's word times are the text track of the same row in the other direction's cache (its
pair), so a run reads both directions' caches. A row whose pair is missing (the other build
rejected it) is left out, unless it was rejected for fast speech: that row trains at its cached
delay. A row whose Vietnamese runs on past its last word (`Aligner.max_tail_s`) is left out too:

    EN   [I can't bear to go away from you]
    VI     [em không chịu nổi phải xa anh]        cached delay: ahead of the English
    VI              [em không chịu nổi phải xa anh] floored

So is a Libriheavy row whose English text a bad book scan garbled (`manifest.ocr_damaged`), and, with a
curation (`curate.py`'s table), every row it leaves out of the row's direction.

Repeat rows teach the direction toggle (`direction.py`): a cache row's real target clip is heard and
said back after the smallest lag `start_floor` allows, its own text aligned to it, under the row's
direction, so the toggle, not the language heard, decides whether the model translates or repeats:

    toggle en-vi   EN in   [I can't bear to go away]  ->  VI out  translation rows
    toggle en-vi   VI in   [em không chịu nổi]         ->  VI out  [em không chịu nổi]  repeat rows
"""
from __future__ import annotations

import zlib
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from training.core.data.fetch import Shard
from training.core.data.manifest import (
    FRAME_RATE,
    CacheFolder,
    Layout,
    Manifest,
    ShardInfo,
    hub_revisions,
    load_all,
)
from training.core.data.timing import ALIGNERS
from training.core.paths import swap_slots

# A target text token starts at least START_MARGIN frames after its share of the source has been
# heard (`start_floor`). The cached delay counts from the source clip's start: Vietnamese to
# English runs behind anyway (its English is longer and opens on the recording's silence), but
# English to Vietnamese put a Vietnamese word over 1 s ahead of its English in 20-30% of rows and
# began before the English speaker in 4-23% (sft-training.md#target-timing).
START_MARGIN = 4  # 0.32 s
LAST_TOKEN = 5  # the source's last token is heard 0.4 s after it starts; any other by the next one's start
# Repeat rows' source hours, as a share of the source hours of the trained rows of their direction
# (the plan's ~5%, docs/upstream_3b_plan/03_grpo_and_eval.md); fewer if the clips run out.
REPEAT_SHARE = 0.05


@dataclass(frozen=True, slots=True)
class Row:
    id: str
    shard: int  # the run's shard holding its codes (`Codes.shards`)
    offset: int  # its cached codes' first int32 in that shard's codes
    frames: int  # its cached codes' frames
    source_frames: int  # source length; the cached source EOS sits here
    target_frames: int  # target length including the delay; the cached text EOS sits here
    delay_frames: int
    start_frames: int  # where a plan starts the target after the source: the delay or `start_floor`
    doc: str | None  # rows of one doc join streams together, in seq order
    seq: int
    direction: str  # its shard's, <source>-<target>
    clip_from: int = -1  # a repeat row's clip start in its cached row (`repeat_rows`); -1 for any other

    @property
    def target_end(self) -> int:
        """The target's end after the source's start, as a plan places it unless it waits."""
        return self.start_frames + self.target_frames - self.delay_frames


class Codes:
    """Each row's int32 codes [33, T], read from its shard's codes (`fetch.write_codes`) as a
    stream is assembled, once the plan has fetched them: a cache row as cached, a repeat row built
    from its cached row's target clip (`repeat_rows`). A read opens the file, so codes the fetcher
    deletes leave the disk at once."""

    def __init__(self, shards: list[Shard], layout: Layout):
        self.shards = shards
        self.layout = layout

    def __call__(self, row: Row) -> np.ndarray:
        layout = self.layout
        cached = np.fromfile(self.shards[row.shard].codes, dtype=np.int32, count=layout.rows * row.frames,
                             offset=4 * row.offset).reshape(layout.rows, row.frames)
        if row.clip_from < 0:
            return cached
        q, span, lag, start = layout.dep_q, row.source_frames, row.delay_frames, row.clip_from
        clip = cached[1 : 1 + q, start : start + span]
        repeat = np.full((layout.rows, lag + span + 1), -1, dtype=np.int32)
        repeat[0, : lag + span] = layout.pad_id
        repeat[0, lag : lag + span + 1] = cached[0, start : start + span + 1]  # the text and its EOS
        repeat[1 : 1 + q, lag : lag + span] = clip
        repeat[1 + q :, :span] = clip
        repeat[1 + q :, span] = layout.card  # the source EOS
        return repeat


@dataclass(frozen=True)
class Tokens:
    """A shard's text tokens: each row's token frames from its target clip's start (the delay
    removed, the text EOS left out), in row order, `frames[offsets[r] : offsets[r + 1]]`, and each
    row's target clip in frames (`spans`, where its text EOS sits)."""

    frames: np.ndarray  # int16
    offsets: np.ndarray  # int64, one more than the rows
    spans: np.ndarray  # int64

    def rows(self, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The token frames of `rows`, back to back, and each row's count."""
        counts = self.offsets[rows + 1] - self.offsets[rows]
        firsts = np.repeat(self.offsets[rows] - (np.cumsum(counts) - counts), counts)
        return self.frames[firsts + np.arange(int(counts.sum()))], counts


def start_floor(source: np.ndarray, source_counts: np.ndarray, target: np.ndarray,
                target_counts: np.ndarray) -> np.ndarray:
    """Each row's smallest delay at which no target token starts before its share of the source
    has been heard: target token i of N waits START_MARGIN past source token ceil((i + 1) M / N) of
    M, as a proportional aligner reads a translation in order, a source token heard by the next
    one's start (the last LAST_TOKEN after its own). Token frames count from each clip's start,
    each side's rows back to back (`Tokens.rows`); a row with no token on either side gets 0."""
    floor = np.zeros(len(target_counts), dtype=np.int64)
    rows = np.repeat(np.arange(len(target_counts)), target_counts)
    n, m = target_counts[rows], source_counts[rows]
    i = np.arange(len(target)) - np.repeat(np.cumsum(target_counts) - target_counts, target_counts)
    first = np.repeat(np.cumsum(source_counts) - source_counts, target_counts)
    keep = m > 0
    rows, n, m, i, first = rows[keep], n[keep], m[keep], i[keep], first[keep]
    after = ((i + 1) * m + n - 1) // n  # the source token after the one target token i needs: 1..m
    source = source.astype(np.int64)
    heard = np.where(after < m, source[first + np.minimum(after, m - 1)], source[first + m - 1] + LAST_TOKEN)
    np.maximum.at(floor, rows, heard + START_MARGIN - target[keep])
    return floor


def tails(frames: np.ndarray, counts: np.ndarray, spans: np.ndarray) -> np.ndarray:
    """Each row's frames from its last text token to its clip's end (the whole clip without one);
    rows back to back, as `Tokens.rows` gives them."""
    if not len(frames):
        return spans.copy()
    last = np.maximum(np.cumsum(counts) - 1, 0)
    return np.where(counts > 0, spans - frames[last].astype(np.int64), spans)


@dataclass
class _Pack:
    """A shard as `load_rows` reads it from its folder's manifest."""

    folder: CacheFolder
    revision: str
    info: ShardInfo
    ids: pa.Array
    docs: pa.Array | None  # its rows' docs and seqs, for a trained shard
    seqs: np.ndarray | None
    index: np.ndarray  # int64 [rows, 5]: codes offset, frames, source frames, target frames, delay frames
    tokens: Tokens
    readable: np.ndarray  # rows whose text reads the same on the run's tokenizer
    ocr: np.ndarray  # rows whose English is OCR-damaged (`manifest.ocr_damaged`)

    @property
    def direction(self) -> str:
        return self.info.direction

    def shard(self, layout: Layout) -> Shard:
        info = self.info
        return Shard(self.folder.repo, self.folder.path, self.revision, info.name, info.sha256, info.size, info.rows,
                     4 * layout.rows * info.frames)


def _packs(manifest: Manifest, layout: Layout, tokenizer: Path, checked: bool, trained: bool,
           swapped: dict[str, np.ndarray]) -> list[_Pack]:
    """The folder's shards as packs: `checked` ones with their rows' text checked against the run's
    tokenizer (trained and repeat rows), `trained` ones with their docs."""
    table = manifest.table
    frames, sources, targets, delays = (table[name].to_numpy().astype(np.int64)
                                        for name in ("frames", "source_frames", "target_frames", "delay_frames"))
    ocr = table["ocr"].to_numpy()
    ids = table["id"].combine_chunks()
    docs = table["doc"].combine_chunks() if trained else None
    seqs = table["seq"].to_numpy() if trained else None
    entries = table["token_frames"].combine_chunks()
    entry_frames = entries.values.to_numpy().astype(np.int64)
    entry_ids = table["token_ids"].combine_chunks().values.to_numpy()
    entry_starts = entries.offsets.to_numpy().astype(np.int64)
    packs = []
    first = 0
    for info in manifest.shards:
        last = first + info.rows
        rows = slice(first, last)
        count = info.rows
        offsets = layout.rows * (np.cumsum(frames[rows]) - frames[rows])
        index = np.stack([offsets, frames[rows], sources[rows], targets[rows], delays[rows]], axis=1)
        # Each row's text entries (frame from the row's start, token), the text EOS included.
        lo, hi = int(entry_starts[first]), int(entry_starts[last])
        counts = np.diff(entry_starts[first : last + 1])
        row = np.repeat(np.arange(count), counts)
        frame = entry_frames[lo:hi] - delays[rows][row]
        spans = targets[rows] - delays[rows]
        token = (frame >= 0) & (frame < spans[row])
        token_counts = np.bincount(row[token], minlength=count)
        tokens = Tokens(frame[token].astype(np.int16), np.concatenate([[0], np.cumsum(token_counts)]), spans)
        readable = np.ones(count, dtype=bool)
        on = info.tokenizer
        if checked and on != Path(tokenizer).name:
            if on not in swapped:
                try:
                    swapped[on] = np.array(swap_slots(tokenizer, on))
                except RuntimeError as exc:
                    raise RuntimeError(f"{manifest.folder}/{info.name}: {exc}") from None
            unread = np.isin(entry_ids[lo:hi], swapped[on], kind="table")
            readable = np.bincount(row[unread], minlength=count) == 0
        packs.append(_Pack(manifest.folder, manifest.revision, info, ids.slice(first, count),
                           None if docs is None else docs.slice(first, count),
                           None if seqs is None else seqs[rows], index, tokens, readable, ocr[rows]))
        first = last
    return packs


def _bool(array: pa.Array) -> np.ndarray:
    return array.to_numpy(zero_copy_only=False).astype(bool)


def repeat_rows(shards: list[_Pack], trained: list[Row], layout: Layout, max_frames: int,
                left_out: dict[str, pa.Array], shard_number) -> list[Row]:
    """Repeat rows from `shards`, caches whose targets are real speech (the clean recording: a
    noisy cache's augmentation is on its source): each row's target clip, its text and text EOS, as
    both the source and the target, the target `start_floor` frames later (no token before the next
    one is heard), under the shard's direction (built from the cached row as `Codes` reads it). A
    row qualifies as the trained rows do (its text on the run's tokenizer, not OCR-damaged, kept in
    its direction by the curation, no long tail past its last word, fitting `max_frames`); a clip in
    two shards counts once. Each direction takes REPEAT_SHARE of its trained rows' source hours, the
    qualifying rows in a fixed order (their ids' CRC-32), so every run and resume picks the same.
    `shard_number` gives a pack's run shard."""
    source_frames: dict[str, int] = defaultdict(int)
    for row in trained:
        source_frames[row.direction] += row.source_frames
    out = []
    for direction in sorted({shard.direction for shard in shards}):
        packs = [shard for shard in shards if shard.direction == direction]
        # The curation's left-out rows, looked up once for the direction (a lookup hashes its whole value set).
        curated = (_bool(pc.is_in(pa.concat_arrays([shard.ids for shard in packs]), value_set=left_out[direction]))
                   if left_out else np.zeros(sum(len(shard.ids) for shard in packs), dtype=bool))
        starts = np.cumsum([0] + [len(shard.ids) for shard in packs])
        ids, places, lags = [], [], []
        for number, shard in enumerate(packs):
            counts = np.diff(shard.tokens.offsets)
            spans = shard.tokens.spans
            tokens, _ = shard.tokens.rows(np.arange(len(counts)))
            lag = start_floor(tokens, counts, tokens, counts)
            keep = shard.readable & ~shard.ocr & (counts > 0) & (lag + spans + 1 <= max_frames)
            keep &= ~curated[starts[number] : starts[number + 1]]
            limit = ALIGNERS[direction.split("-")[1]].max_tail_s
            if limit is not None:
                keep &= tails(shard.tokens.frames, counts, spans) <= round(limit * FRAME_RATE)
            rows = np.nonzero(keep)[0]
            ids.append(shard.ids.take(pa.array(rows)))
            places.append((number << 32) | rows)
            lags.append(lag[rows])
        ids, places, lags = pa.concat_arrays(ids), np.concatenate(places), np.concatenate(lags)
        first = pc.index_in(ids, value_set=ids).to_numpy(zero_copy_only=False) == np.arange(len(ids))
        ids, places, lags = ids.filter(pa.array(first)), places[first], lags[first]
        order = np.argsort(np.array([zlib.crc32(row_id.encode()) for row_id in ids.to_pylist()], dtype=np.int64),
                           kind="stable")
        pack_of, row_of = places[order] >> 32, places[order] & 0xFFFFFFFF
        spans = np.array([packs[number].tokens.spans[row] for number, row in zip(pack_of.tolist(), row_of.tolist())],
                         dtype=np.int64)
        budget = REPEAT_SHARE * source_frames.get(direction, 0)
        take = (np.cumsum(spans) - spans) < budget
        names = ids.to_pylist()
        for position in np.nonzero(take)[0].tolist():
            shard, row = packs[int(pack_of[position])], int(row_of[position])
            offset, frames, _, _, delay = shard.index[row].tolist()
            span, lag = int(spans[position]), int(lags[order[position]])
            out.append(Row(id=f"{names[order[position]]}/repeat", shard=shard_number(shard), offset=offset, frames=frames,
                           source_frames=span, target_frames=lag + span, delay_frames=lag, start_frames=lag,
                           doc=None, seq=0, direction=direction, clip_from=delay))
        taken = int(spans[take].sum())
        hours = 3600 * FRAME_RATE
        print(f"[streams] {int(take.sum())} {direction} repeat rows, "
              f"{taken / hours:.0f} h: {taken / max(1, source_frames.get(direction, 0)):.1%} of its trained rows' "
              f"{source_frames.get(direction, 0) / hours:.0f} source hours, from {len(ids)} qualifying clips of "
              f"{int(spans.sum()) / hours:.0f} h", flush=True)
    return out


def curated_out(curation: Path) -> dict[str, pa.Array]:
    """By direction, the ids a curation (`curate.py`'s table) leaves out: those with a gate in its
    `vi_en` or `en_vi` column."""
    import pyarrow.parquet as pq

    table = pq.read_table(curation, columns=["id", "vi_en", "en_vi"])
    return {direction: table["id"].filter(pc.is_valid(table[direction.replace("-", "_")])).combine_chunks()
            for direction in ("vi-en", "en-vi")}


def load_rows(cache_dirs: list[CacheFolder], max_frames: int, tokenizer: Path,
              pair_dirs: list[CacheFolder] | tuple[CacheFolder, ...] = (),
              curation: Path | None = None,
              repeat_dirs: list[CacheFolder] | tuple[CacheFolder, ...] = (),
              revisions: dict[str, str] | None = None) -> tuple[list[Row], Layout, list[Shard]]:
    """Every row of the grounded cache folders `cache_dirs` that fits `max_frames` once its target
    starts where `start_floor` puts it, whose text reads the same on `tokenizer`, the run's, and
    whose pair is found; with the run's shards, which its rows' codes are read from (`Codes`).

    A row's pair is the row of the same id in the other direction's cache, among the folders of
    `cache_dirs` and `pair_dirs` (read only for their manifests' text): the pair's text track times
    this row's source, for `start_floor`. A row is left out when its pair is missing (the other
    direction's build rejected it, as an alignment failure, so its speech does not match its text)
    or is not of the same clip (its target is not this row's source's length within a frame; a
    shard all of whose pairs are other clips raises), except that a row the other build rejected
    for its aligner's frame grids (`CAPACITY_REASONS`: fast or dense speech, a sound row) trains at
    its cached delay; and when its Vietnamese, its own or its pair's, runs on past its last text token longer than
    the aligner allows (`Aligner.max_tail_s`: TTS that babbled past its text); and when it is a
    Libriheavy row whose English is OCR-damaged (`manifest.ocr_damaged`); and when `curation`
    leaves it out of its direction (`curated_out`). A shard none of whose rows has a pair raises:
    its other direction was not given.

    `repeat_dirs` are caches whose targets are real speech (`repeat_rows`): their rows' clips add
    repeat rows to the trained rows' directions, REPEAT_SHARE of each direction's source hours.

    Everything here reads the folders' manifests (`manifest.load`), which every folder's shards on
    the Hub are checked against, at each repository's commit in `revisions` (its current one
    without); no codes. A shard tokenized on another tokenizer loads only if the
    run's is a swap of it (`swap_slots`), and then without the rows whose text uses a slot the swap
    gave a new piece: machine English holds a few (two-way.md). Any other mismatch raises."""
    trained_folders = list(dict.fromkeys(cache_dirs))
    repeated = set(repeat_dirs)
    # Repeat folders sorted, so the argument order never decides which copy of a row counts.
    others = [folder for folder in dict.fromkeys(list(pair_dirs) + sorted(repeat_dirs, key=str))
              if folder not in trained_folders]
    if revisions is None:
        revisions = hub_revisions([folder.repo for folder in trained_folders + others])
    manifests = load_all(trained_folders + others, revisions)
    layouts = {manifest.layout for manifest in manifests.values()}
    if len(layouts) != 1:
        raise RuntimeError(f"cache folders of different layouts: {layouts}")
    layout = layouts.pop()
    swapped: dict[str, np.ndarray] = {}  # by a shard's tokenizer: the slots the run's reassigned
    packs: list[_Pack] = []
    for folder in trained_folders + others:
        packs += _packs(manifests.pop(folder), layout, tokenizer, folder in trained_folders or folder in repeated,
                        folder in trained_folders, swapped)
    trained = sum(pack.folder in trained_folders for pack in packs)  # the first packs
    untimed: dict[str, list[str]] = defaultdict(list)  # by direction: the ids its build could not time
    for pack in packs:
        untimed[pack.direction] += pack.info.capacity
    left_out = curated_out(curation) if curation is not None else {}
    shards: list[Shard] = []
    numbers: dict[tuple[CacheFolder, str], int] = {}

    def shard_number(pack: _Pack) -> int:
        key = (pack.folder, pack.info.name)
        if key not in numbers:
            numbers[key] = len(shards)
            shards.append(pack.shard(layout))
        return numbers[key]

    # By direction, where each trained row's pair is: pack << 32 | row of its first occurrence among
    # the other direction's packs (a clean cache and its noisy copy hold the same rows and text);
    # -1 none, -3 none as the other build could not time the row, -2 (below) a pair of another clip.
    by_direction: dict[str, list[int]] = defaultdict(list)
    for number, pack in enumerate(packs):
        by_direction[pack.direction].append(number)
    where_of: dict[int, np.ndarray] = {}
    curated_of: dict[int, np.ndarray] = {}
    for direction, numbers_here in by_direction.items():
        mine = [number for number in numbers_here if number < trained]
        if not mine:
            continue
        source, target = direction.split("-")
        other = by_direction.get(f"{target}-{source}", [])
        ids = pa.concat_arrays([packs[number].ids for number in mine])
        if other:
            other_ids = pa.concat_arrays([packs[number].ids for number in other])
            other_places = np.concatenate([(number << 32) | np.arange(len(packs[number].ids), dtype=np.int64)
                                           for number in other])
            found = pc.fill_null(pc.index_in(ids, value_set=other_ids), -1).to_numpy().astype(np.int64)
            where = np.where(found >= 0, other_places[np.maximum(found, 0)], -1)
        else:
            where = np.full(len(ids), -1, dtype=np.int64)
        fast = _bool(pc.is_in(ids, value_set=pa.array(untimed.get(f"{target}-{source}", []), pa.string())))
        where[(where < 0) & fast] = -3
        curated = (_bool(pc.is_in(ids, value_set=left_out[direction])) if left_out
                   else np.zeros(len(ids), dtype=bool))
        starts = np.cumsum([0] + [len(packs[number].ids) for number in mine])
        for position, number in enumerate(mine):
            where_of[number] = where[starts[position] : starts[position + 1]]
            curated_of[number] = curated[starts[position] : starts[position + 1]]

    rows: list[Row] = []
    dropped: dict[str, int] = defaultdict(int)
    later: list[np.ndarray] = []  # frames past the cached delay, of each row the floor moved
    unfloored = 0  # rows kept at their cached delay: the other direction could not time them
    for number_here, shard in enumerate(packs[:trained]):
        count = len(shard.index)
        source, target = shard.direction.split("-")
        where = where_of[number_here].copy()
        found_any = bool((where >= 0).any())
        floor = np.zeros(count, dtype=np.int64)
        source_tail = np.zeros(count, dtype=np.int64)
        paired = np.nonzero(where >= 0)[0]
        for number in np.unique(where[paired] >> 32).tolist():
            rows_here = paired[(where[paired] >> 32) == number]
            pair = packs[number].tokens
            pair_rows = where[rows_here] & 0xFFFFFFFF
            # The pair's target clip is this row's source: the same clip but for the delay's
            # rounding, or the id names another recording and its times are not this source's.
            other = np.abs(shard.index[rows_here, 2] - pair.spans[pair_rows]) > 1
            where[rows_here[other]] = -2
            rows_here, pair_rows = rows_here[~other], pair_rows[~other]
            heard, heard_counts = pair.rows(pair_rows)
            spoken, spoken_counts = shard.tokens.rows(rows_here)
            floor[rows_here] = start_floor(heard, heard_counts, spoken, spoken_counts)
            source_tail[rows_here] = tails(heard, heard_counts, pair.spans[pair_rows])
        if count and (where < 0).all():
            raise RuntimeError(
                f"{shard.folder}/{shard.info.name}: none of its {count} rows is in a {target}-{source} cache, which "
                f"times its source: pass that direction's cache with --cache-dir, or with --pair-cache-dir to read "
                f"only its text"
                if not found_any else
                f"{shard.folder}/{shard.info.name}: every row's {target}-{source} pair found first is another clip "
                f"(its target not this row's source's length): a wrong cache among the other direction's"
            )
        # A row the other direction's aligner could not fit in its frame grids (fast or dense
        # speech) is sound: it trains at its cached delay, its source untimed.
        keep = shard.readable.copy()
        dropped["reassigned"] += int((~keep).sum())
        dropped["ocr"] += int((keep & shard.ocr).sum())
        keep &= ~shard.ocr
        curated = curated_of[number_here]
        dropped["curation"] += int((keep & curated).sum())
        keep &= ~curated
        dropped["unpaired"] += int((keep & (where == -1)).sum())
        dropped["other clip"] += int((keep & (where == -2)).sum())
        keep &= (where >= 0) | (where == -3)
        target_tail = tails(shard.tokens.frames, np.diff(shard.tokens.offsets), shard.tokens.spans)
        for language, tail in ((target, target_tail), (source, source_tail)):
            limit = ALIGNERS[language].max_tail_s
            if limit is not None:
                over = keep & (tail > round(limit * FRAME_RATE))
                dropped["tail"] += int(over.sum())
                keep &= ~over
        delay = shard.index[:, 4]
        start = np.maximum(delay, floor)
        # The stream's frames this row needs alone: its source and EOS, its target and text EOS.
        needs = np.maximum(shard.index[:, 2], start + shard.tokens.spans) + 1
        over = keep & (needs > max_frames)
        dropped["long"] += int(over.sum())
        keep &= ~over
        later.append((start - delay)[keep & (start > delay)])
        unfloored += int((keep & (where == -3)).sum())
        if not keep.any():
            continue
        number = shard_number(shard)
        kept = np.nonzero(keep)[0]
        ids = shard.ids.take(pa.array(kept)).to_pylist()
        docs = shard.docs.take(pa.array(kept)).to_pylist()
        for position, row in enumerate(kept.tolist()):
            offset, frames, source_frames, target_frames, delay_frames = shard.index[row].tolist()
            rows.append(Row(id=ids[position], shard=number, offset=offset, frames=frames, source_frames=source_frames,
                            target_frames=target_frames, delay_frames=delay_frames, start_frames=int(start[row]),
                            doc=docs[position], seq=int(shard.seqs[row]), direction=shard.direction))
    if not rows:
        raise RuntimeError(f"No usable cache rows in {', '.join(map(str, cache_dirs))}")
    if repeated:
        rows += repeat_rows([shard for shard in packs if shard.folder in repeated], rows, layout, max_frames,
                            left_out, shard_number)
    moved = np.concatenate(later)
    print(
        f"[streams] kept {len(rows)} rows; left out {dropped['reassigned']} whose text uses a slot "
        f"{Path(tokenizer).name} reassigned, {dropped['unpaired']} the other direction's cache lacks, "
        f"{dropped['other clip']} whose pair there is another clip, "
        f"{dropped['tail']} whose Vietnamese runs on past its last word, "
        f"{dropped['ocr']} whose English is OCR-damaged, {dropped['curation']} the curation leaves out, "
        f"{dropped['long']} over {max_frames} "
        f"frames; {len(moved)} start after their cached delay"
        + (f", by {np.median(moved) / FRAME_RATE:.2f} s median" if len(moved) else "")
        + f"; {unfloored} at it, whose pair the other direction's aligner could not time (fast speech)",
        flush=True,
    )
    return rows, layout, shards
