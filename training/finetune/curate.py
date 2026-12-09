"""The curation: the rows of the current training data that each direction leaves out, by the gates
of the 40k data-quality plan on their text, lengths and audio measures
([curation](../../docs/agent-memory/curation.md)).

    python -m training.finetune.curate read [--dir data/curation]
    python -m training.finetune.curate patch-broken [--dir data/curation]
    python -m training.finetune.curate gate [--dir data/curation] [--measures <dir>]

`read` takes every row's text, clip lengths, broken-TTS flag and ASR CER from the Hub
(`HF_TOKEN_AN` in the environment), no audio: the `en_speech` rows of the EN-VI dataset at
`EN_VI_REVISION`, and the tranche's PhoAudiobook, viVoice and GigaSpeech 2 rows (their segments,
en_audio and asr_vi parts), into `<dir>/rows.parquet` (~40 min on the Mac). `patch-broken` fills
`broken` onto an existing `rows.parquet` without re-reading the rest (~30 s). `gate` turns that
into `<dir>/curation.parquet`, a row per id: its corpus, speaker, clip lengths, ASR CER, and per
direction (`vi_en`, `en_vi`) the first gate that leaves it out, null where none does; it prints the
hours each gate takes. A run leaves those rows out with `--curation` (`rows.load_rows`).

The gates, each on the rows the gates before it kept:

    no clip         a tranche row whose English was never voiced: in no cache
    broken          a tranche row whose English TTS failed the ASR check (`en_broken`): in no cache
    ocr             a Libriheavy row whose English carries OCR damage (`manifest.OCR_MARK`): dropped
                    by the loader already, excluded here before overlap/duplicate/speaker
    markup          a Libriheavy row with [193] page numbers or OCR `*` glitches (both ways), or
                    `_italic_` marks (`vi-en` only, where literal `_` sits in target `text_en`;
                    kept in `en-vi` where the reader speaks the word and `text_vi` has none)
    transcript      a GigaSpeech 2 row whose transcript the ASR contradicts (CER over 0.10)
    overlap         a Libriheavy row sharing a 6-word run with an earlier kept row of its recording
    two speakers    a viVoice or GigaSpeech 2 recording whose halves sound like two people
    voice           a TTS clip that sounds no more like its speaker than a stranger does
    in en-vi only, where the Vietnamese clip is the target:
    noisy target    GigaSpeech 2 (YouTube and podcasts as recorded)
    narrow band     PhoAudiobook (16 kHz: nothing above ~7.7 kHz of Mimi's 12)
    then per direction, on the target clip:
    long            the target clip runs over MAX_TARGET_SECONDS (19.5 s), squeezing delay room
                    under 2.82 s at `max_frames=280` (22.32 s)
    target band     a real-recording target under MIN_TARGET_BW_HZ (10.5 kHz); never applied to
                    48 kHz TTS outputs whose natural spectral roll-off near 10 kHz otherwise
                    purges cleaner, higher-HNR deep/male voices
    target clarity  the target clip's HNR under MIN_TARGET_HNR_DB, or under a second of speech
    duplicate       a transcript its speaker (GigaSpeech 2: any recording) already said in an
                    earlier row every gate above kept: a repeat or re-upload; one sentence read
                    by many Common Voice speakers stays
    speaker         a reader's or channel's rows past its first 15 h

The audio gates read the measures of the audio pass (`curate_audio.py`, `gate --measures`), which
skips rows already dropped in BOTH directions by `PRE_AUDIO_GATES`.
"""
from __future__ import annotations

import argparse
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from huggingface_hub import HfApi

from training.finetune.manifest import OCR_MARK
from training.hub import read_columns
from training.paths import EN_VI_REPO, EN_VI_REVISION, REPO_ROOT
from training.tranche import repo

DIR = REPO_ROOT / "data" / "curation"
TRANCHE = ("pho", "vivoice", "giga")
# Page numbers (`[188]`) and OCR asterisk glitches (`pro* lessorship`, `ver}*`) are junk both ways;
# Project Gutenberg `_italic_` marks are spoken aloud and cleanly translated into `text_vi`, so
# they leave `vi-en` only (where literal `_` sits in target `text_en`).
MARKUP_BOTH = re.compile(r"\[\d+\]|\*")
MARKUP_ITALICS = re.compile(r"(?<!\w)_\w")
MAX_GIGA_CER = 0.10  # 0.10-0.15 held a wrong number in 5 of 20 sampled rows (tranche-cache.md#gates)
# Directional target length cap on existing already-cached rows: leaves >= 2.82 s of delay room
# under `max_frames=280` (22.32 s). (New ingest uses a 16 s source cap so 1.25x longer VieNeu
# targets stay below this ceiling.)
MAX_TARGET_SECONDS = 19.5
OVERLAP_WORDS = 6
SPEAKER_HOURS = 15.0
NOT_TARGETS = {"giga": "noisy target", "pho": "narrow band"}
# Corpora (an id's first part) whose recordings may hold a second speaker: YouTube's and podcasts'.
# Audiobooks and Common Voice have one reader a recording.
HALVES = {"vivoice", "giga"}
# Halves of one viVoice clip scored 0.49 at the 1st percentile; halves of two channels' clips 0.36,
# 0.42 and 0.50 at the 90th, 95th and 99th: under 0.40 the halves sound like two people.
MIN_HALVES_SIM = 0.40
# A recording against another row's clone (a stranger) scored 0.17 and 0.35 at the 95th and 99th
# percentiles (Common Voice and VieNeu), against its own clone 0.24 at the 1st (VoxCPM2's 0.56):
# under 0.25 the clone sounds no more like its speaker than a stranger does.
MIN_SPEAKER_SIM = 0.25
# Full band for real recordings: Mimi codes up to 12 kHz (applied to `real_target` only, not 48 kHz
# TTS outputs whose natural spectral roll-off near 10 kHz drops cleaner, higher-HNR deep voices).
MIN_TARGET_BW_HZ = 10_500
# Libriheavy's recordings, clean read speech, scored 2.1 dB at the 5th percentile; Common Voice's
# 8% under 2.0 (the models' own speech scores 4-7).
MIN_TARGET_HNR_DB = 2.0
# Shared text gates that drop a row in both directions before audio measurement.
TEXT_GATES = ["no clip", "broken", "ocr", "markup", "transcript", "overlap"]
# Gates that need no audio measures (including directional ones: long, italics markup, NOT_TARGETS).
# `curate_audio.py` skips any row dropped by a PRE_AUDIO_GATES reason in BOTH vi_en and en_vi.
PRE_AUDIO_GATES = frozenset([*TEXT_GATES, *NOT_TARGETS.values(), "long"])
GATES = [
    *TEXT_GATES,
    *NOT_TARGETS.values(),
    "long",
    "two speakers",
    "voice",
    "target band",
    "target clarity",
    "duplicate",
    "speaker",
]
READERS = 16
SCHEMA = pa.schema([("id", pa.string()), ("corpus", pa.string()), ("speaker", pa.string()), ("text", pa.string()),
                    ("en_s", pa.float64()), ("vi_s", pa.float64()), ("cer", pa.float64()), ("broken", pa.bool_())])


def hub_files(repo_id: str, revision: str | None = None) -> list[str]:
    return HfApi(token=repo.an_token()).list_repo_files(repo_id, repo_type="dataset", revision=revision)


def read(repo_id: str, path: str, columns: list[str], revision: str | None = None) -> pa.Table:
    return read_columns(repo_id, path, columns, revision, token=repo.an_token())


def en_speech_shards() -> list[str]:
    """The EN-VI dataset's training shards at EN_VI_REVISION: Common Voice's and Libriheavy's."""
    return sorted(f for f in hub_files(EN_VI_REPO, EN_VI_REVISION)
                  if re.fullmatch(r"data/train/(cv27|libriheavy)-[^/]+\.parquet", f))


def en_speech(pool: ThreadPoolExecutor) -> pa.Table:
    files = en_speech_shards()
    columns = ["id", "speaker", "text_en", "en_duration_s", "vi_duration_s"]
    table = pa.concat_tables(pool.map(lambda f: read(EN_VI_REPO, f, columns, EN_VI_REVISION), files))
    print(f"en_speech: {len(files)} shards, {table.num_rows:,} rows", flush=True)
    return pa.table({
        "id": table["id"],
        "corpus": pc.list_element(pc.split_pattern(table["id"], "/"), 0),
        "speaker": table["speaker"],
        "text": table["text_en"],
        "en_s": table["en_duration_s"],
        "vi_s": table["vi_duration_s"],
        "cer": pa.nulls(table.num_rows, pa.float64()),
        "broken": pa.repeat(False, table.num_rows),
    }).cast(SCHEMA)


PARTS = {
    "segments": ["id", "speaker", "text", "duration_s"],
    "en_audio": ["id", "en_duration_s", "en_broken"],
    "asr_vi": ["id", "cer"],
}


def tranche_shard(source: str, name: str) -> pa.Table:
    tables = {part: read(repo.REPO, f"{source}/{part}/{name}", columns) for part, columns in PARTS.items()}
    for part, table in tables.items():
        if not table["id"].equals(tables["segments"]["id"]):
            raise RuntimeError(f"{source}/{part}/{name} does not hold the segments' rows in their order")
    segments = tables["segments"]
    return pa.table({
        "id": segments["id"],
        "corpus": pa.repeat(source, segments.num_rows),
        "speaker": segments["speaker"],
        "text": segments["text"],
        "en_s": tables["en_audio"]["en_duration_s"],
        "vi_s": segments["duration_s"],
        "cer": tables["asr_vi"]["cer"],
        "broken": pc.fill_null(tables["en_audio"]["en_broken"], False),
    }).cast(SCHEMA)


def tranche_shards(source: str, files: list[str]) -> list[str]:
    """A tranche source's shards (of the repo's `files`) that have all three parts, as a shard is
    cached only then, less the held-out ones."""
    names = [{Path(f).name for f in files if f.startswith(f"{source}/{part}/")} for part in PARTS]
    return sorted(set.intersection(*names) - repo.SOURCES[source].heldout)


def tranche(pool: ThreadPoolExecutor) -> pa.Table:
    files = hub_files(repo.REPO)
    tables = []
    for source in TRANCHE:
        shards = tranche_shards(source, files)
        found = pa.concat_tables(pool.map(lambda name: tranche_shard(source, name), shards))
        print(f"{source}: {len(shards)} shards, {found.num_rows:,} rows", flush=True)
        tables.append(found)
    return pa.concat_tables(tables)


def patch_broken(directory: Path) -> None:
    """Fetch only `id` and `en_broken` for the tranche shards and attach/update `broken` on
    `<directory>/rows.parquet` (~30 s, avoids a 40-min full `read`)."""
    rows_path = directory / "rows.parquet"
    table = pq.read_table(rows_path)
    files = hub_files(repo.REPO)
    jobs = [(source, name) for source in TRANCHE for name in tranche_shards(source, files)]
    with ThreadPoolExecutor(READERS) as pool:
        parts = list(pool.map(lambda item: read(repo.REPO, f"{item[0]}/en_audio/{item[1]}", ["id", "en_broken"]), jobs))
    broken_tbl = pa.concat_tables(parts)
    at = pc.index_in(table["id"], broken_tbl["id"])
    col = pc.fill_null(broken_tbl["en_broken"].take(at), False).cast(pa.bool_())
    if "broken" in table.column_names:
        table = table.drop_columns(["broken"])
    table = table.append_column("broken", col).cast(SCHEMA)
    tmp = rows_path.with_suffix(".tmp")
    pq.write_table(table, tmp, compression="zstd")
    tmp.rename(rows_path)
    print(f"patched broken on {rows_path}: {int(pc.sum(col).as_py()):,} broken rows of {table.num_rows:,}", flush=True)


def shared_runs(text: str, seen: set[str]) -> bool:
    """Whether `text` shares an OVERLAP_WORDS-word run with `seen`, which takes its runs if not: a
    row left out passes on none, so a chain A-B-C keeps C when B overlapped A."""
    words = re.findall(r"[a-z']+", text.lower())
    runs = {" ".join(words[i : i + OVERLAP_WORDS]) for i in range(len(words) - OVERLAP_WORDS + 1)}
    if runs.isdisjoint(seen):
        seen |= runs
        return False
    return True


def audio_measures(directory: Path, ids: pa.Array) -> dict[str, np.ndarray]:
    """The audio pass's measures (`curate_audio.py`, `<directory>/<corpus>/<shard>.parquet`) of the
    rows `ids`, NaN where not measured, and `measured`, the rows the pass holds."""
    files = sorted(directory.glob("*/*.parquet"))
    if not files:
        nan = np.full(len(ids), np.nan)
        return {"measured": np.zeros(len(ids), dtype=bool), **dict.fromkeys(
            ["real_bw_hz", "tts_bw_hz", "speaker_sim", "real_hnr_db", "tts_hnr_db", "halves_sim"], nan)}
    measures = pa.concat_tables([pq.read_table(f) for f in files])
    at = pc.index_in(ids, measures["id"])
    out = {name: measures[name].cast(pa.float64()).take(at).to_numpy(zero_copy_only=False)
           for name in measures.column_names[1:]}
    return {"measured": pc.is_valid(at).to_numpy(zero_copy_only=False), **out}


def curate(table: pa.Table, measures: Path | None) -> tuple[pa.Table, np.ndarray, np.ndarray, np.ndarray]:
    """The table in id order, each of its rows' first gate in `GATES` (1-based; 0 kept) for vi-en
    and for en-vi, and whether the audio pass measured the row. A row the pass has not measured
    meets no audio gate."""
    table = table.sort_by("id")  # every "earlier row" below is in id order
    ids = table["id"].to_numpy(zero_copy_only=False)
    corpus = table["corpus"].to_numpy(zero_copy_only=False)
    text = table["text"].to_pylist()
    speaker = table["speaker"].to_pylist()
    en_s = table["en_s"].to_numpy(zero_copy_only=False)
    vi_s = table["vi_s"].to_numpy(zero_copy_only=False)
    cer = table["cer"].fill_null(0.0).to_numpy(zero_copy_only=False)
    broken = (table["broken"].fill_null(False).to_numpy(zero_copy_only=False)
              if "broken" in table.column_names else np.zeros(len(ids), dtype=bool))
    real_s = np.where(np.isin(corpus, TRANCHE), vi_s, en_s)  # the recording's clip, for a speaker's hours
    gate = np.zeros(len(ids), dtype=np.int8)

    def drop(name: str, rows: np.ndarray, target: np.ndarray = gate) -> None:
        target[rows & (target == 0)] = GATES.index(name) + 1

    libri = corpus == "libriheavy"
    drop("no clip", np.isnan(en_s) | np.isnan(vi_s))
    drop("broken", broken)
    drop("ocr", libri & np.array([OCR_MARK.search(t) is not None for t in text]))
    drop("markup", libri & np.array([MARKUP_BOTH.search(t) is not None for t in text]))
    # float32: 0.1 is stored as 0.10000000149 (filters.vi_gate rounds alike)
    drop("transcript", (corpus == "giga") & (np.round(cer, 6) > MAX_GIGA_CER))
    # Rows over MAX_TARGET_SECONDS on BOTH clips leave both directions: drop before overlap so they
    # never block a shorter overlapping Libriheavy row.
    drop("long", (en_s > MAX_TARGET_SECONDS) & (vi_s > MAX_TARGET_SECONDS))

    # Overlap on Libriheavy runs after ocr/markup/both-long so dropped rows don't block clean ones.
    overlap = np.zeros(len(ids), dtype=bool)
    last, seen = None, set()
    for row in np.nonzero(libri & (gate == 0))[0]:  # in id order a recording's rows are adjacent
        recording = ids[row].rsplit("_", 1)[0]
        if recording != last:
            last, seen = recording, set()
        overlap[row] = shared_runs(text[row], seen)
    drop("overlap", overlap)

    italics = libri & np.array([MARKUP_ITALICS.search(t) is not None for t in text])

    # Letters of any script: Arrow's \w is ASCII's, which read "mẹ ơi" and "mè ơi" as one "m i".
    normal = pc.utf8_trim_whitespace(pc.replace_substring_regex(pc.replace_substring_regex(
        pc.utf8_lower(table["text"]), r"[^\p{L}\p{M}\p{N}\s]", ""), r"\s+", " ")).to_pylist()

    nan = np.full(len(ids), np.nan)
    audio = audio_measures(measures, table["id"]) if measures is not None else {
        "measured": np.zeros(len(ids), dtype=bool), **dict.fromkeys(
            ["real_bw_hz", "tts_bw_hz", "speaker_sim", "real_hnr_db", "tts_hnr_db", "halves_sim"], nan)}

    directions = []
    for direction in ("vi-en", "en-vi"):
        kept = gate.copy()
        if direction == "vi-en":
            drop("markup", italics, kept)
        else:
            for source, name in NOT_TARGETS.items():
                drop(name, corpus == source, kept)
        # Directional target length cap: leaves >= 2.82 s of delay room under 280 frames (22.32 s).
        target_s = en_s if direction == "vi-en" else vi_s
        drop("long", target_s > MAX_TARGET_SECONDS, kept)

        with np.errstate(invalid="ignore"):  # NaN (not measured, or under a second) meets no gate
            drop("two speakers", np.isin(corpus, list(HALVES)) & (audio["halves_sim"] < MIN_HALVES_SIM), kept)
            drop("voice", audio["speaker_sim"] < MIN_SPEAKER_SIM, kept)
            # The target: the English recording or VoxCPM2 English into English, the Vietnamese
            # recording or VieNeu Vietnamese into Vietnamese. Bandwidth applies to real recordings
            # only: 48 kHz TTS naturally rolls off near 10 kHz, biasing against deep/male voices.
            real_target = np.isin(corpus, TRANCHE) == (direction == "en-vi")
            drop("target band", real_target & (audio["real_bw_hz"] < MIN_TARGET_BW_HZ), kept)
            # A measured target under a second of speech (NaN) is no clearer: a click over silence.
            hnr = np.where(real_target, audio["real_hnr_db"], audio["tts_hnr_db"])
            drop("target clarity", audio["measured"] & ~(hnr >= MIN_TARGET_HNR_DB), kept)

        # The first copy every gate above keeps stays, so a repeat stands in for a copy they left out.
        first: set[tuple[str | None, str]] = set()
        duplicate = np.zeros(len(ids), dtype=bool)
        for row in np.nonzero(kept == 0)[0]:
            key = (speaker[row], normal[row])
            duplicate[row] = key in first
            first.add(key)
        drop("duplicate", duplicate, kept)
        hours: dict[str, float] = defaultdict(float)
        capped = np.zeros(len(ids), dtype=bool)
        for row in np.nonzero(kept == 0)[0]:
            if speaker[row] is None:
                continue
            hours[speaker[row]] += real_s[row] / 3600
            capped[row] = hours[speaker[row]] > SPEAKER_HOURS
        drop("speaker", capped, kept)
        directions.append(kept)
    return table, *directions, audio["measured"]


def report(table: pa.Table, vi_en: np.ndarray, en_vi: np.ndarray, measured: np.ndarray) -> None:
    """Hours of each corpus's recordings each way: taken by each gate, kept, and of those kept
    the ones the audio pass has not measured."""
    corpus = table["corpus"].to_numpy(zero_copy_only=False)
    real_s = np.where(np.isin(corpus, TRANCHE), table["vi_s"].to_numpy(zero_copy_only=False),
                      table["en_s"].to_numpy(zero_copy_only=False)) / 3600
    names = sorted(set(corpus))
    for direction, gate in (("vi-en", vi_en), ("en-vi", en_vi)):
        print(f"\n{direction}: hours of each corpus's recordings")
        print(f"{'':<16}" + "".join(f"{name:>11}" for name in [*names, "total"]))
        lines = [("all", np.ones(len(gate), dtype=bool)),
                 *((name, gate == i + 1) for i, name in enumerate(GATES)),
                 ("kept", gate == 0), ("kept, unmeasured", (gate == 0) & ~measured)]
        for label, rows in lines:
            cells = [real_s[rows & (corpus == name)].sum() for name in names] + [real_s[rows].sum()]
            print(f"{label:<16}" + "".join(f"{cell:>11,.0f}" for cell in cells))


def reasons(gate: np.ndarray) -> pa.DictionaryArray:
    """Gate codes (`curate`'s) as gate names, null where kept."""
    return pa.DictionaryArray.from_arrays(pa.array(gate - 1, pa.int8(), mask=gate == 0), pa.array(GATES))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["read", "patch-broken", "gate"])
    parser.add_argument("--dir", type=Path, default=DIR)
    parser.add_argument("--measures", type=Path, help="gate: the audio pass's measures (curate_audio.py --root)")
    args = parser.parse_args()
    args.dir.mkdir(parents=True, exist_ok=True)
    if args.stage == "read":
        with ThreadPoolExecutor(READERS) as pool:
            table = pa.concat_tables([en_speech(pool), tranche(pool)])
        pq.write_table(table, args.dir / "rows.parquet", compression="zstd")
        print(f"wrote {table.num_rows:,} rows to {args.dir / 'rows.parquet'}")
        return
    if args.stage == "patch-broken":
        patch_broken(args.dir)
        return
    table, vi_en, en_vi, measured = curate(pq.read_table(args.dir / "rows.parquet"), args.measures)
    out = table.drop_columns(["text"]).append_column("vi_en", reasons(vi_en)).append_column("en_vi", reasons(en_vi))
    pq.write_table(out, args.dir / "curation.parquet", compression="zstd")
    print(f"wrote {out.num_rows:,} rows to {args.dir / 'curation.parquet'}")
    report(table, vi_en, en_vi, measured)


if __name__ == "__main__":
    main()
