"""The curation: the rows of the current training data that each direction leaves out, by the gates
of the 40k data-quality plan on their text, lengths and audio measures
([curation](../../docs/agent-memory/curation.md)).

    python -m training.finetune.curate read [--dir data/curation]
    python -m training.finetune.curate read-40k [--dir data/curation]
    python -m training.finetune.curate patch-broken [--dir data/curation]
    python -m training.finetune.curate gate [--dir data/curation] [--measures <dir>]

`read` takes every row's text, clip lengths, broken-TTS flag and ASR CER from the Hub
(`HF_TOKEN_AN` in the environment), no audio: the `en_speech` rows of the EN-VI dataset at
`EN_VI_REVISION`, and the tranche's PhoAudiobook, viVoice and GigaSpeech 2 rows (their segments,
en_audio and asr_vi parts), into `<dir>/rows.parquet` (~40 min on the Mac). `read-40k` takes the
same of the 40k run's sources (`SOURCES_40K`), their voiced rows only (the rows their caches can
hold), with the cleaning's drop and, for English TTS, its line and ASR, into `<dir>/rows-40k.parquet`.
`patch-broken` fills `broken` onto an existing `rows.parquet` without re-reading the rest (~30 s).
`gate` turns both into `<dir>/curation-40k.parquet`, a row per id: its corpus, speaker, clip
lengths, ASR CER, TTS flag, and per direction (`vi_en`, `en_vi`) the first gate that leaves it out,
null where none does; it prints the hours and rows each gate takes. A run leaves those rows out with
`--curation` (`rows.load_rows`).

The first data's gates, each on the rows the gates before it kept:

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

The 40k caches' gates (`curate_40k`, the plan's Tier 1 on what their caches keep for it), each on the
rows the gates before it kept:

    clean               a row the cleaning dropped (`<source>/clean/`), both ways: the pilot's yodas
                        tars 0000-0022 were voiced and cached before it, the others' never voiced
    in the direction whose target is the TTS (vi-en of a Vietnamese source, en-vi of yodas_en):
    broken              its TTS failed the ASR check (`en_broken`, `vi_broken`), but for the
                        proper-noun fallback: an English clip at normal pace (`voice.PACE`) whose
                        CER is at most FALLBACK_CER on the strings the check's WER compares
    Vietnamese letters  vi-en: its `en_asr` writes Vietnamese letters its `text_en` lacks
"""
from __future__ import annotations

import argparse
import re
import unicodedata
from collections import defaultdict
from collections.abc import Iterable, Iterator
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
from training.tranche.filters import VI_LETTERS
from training.tranche.voice import english_compared, english_normalizer, normal_pace

DIR = REPO_ROOT / "data" / "curation"
TRANCHE = ("pho", "vivoice", "giga")
# The 40k run's sources (data-40k.md): their caches hold every voiced row both ways, the TTS's flagged ones too.
SOURCES_40K = ("yodas", "yodas_more", "yodas2", "vietspeech", "yodas_en")
# Corpora whose recordings speak Vietnamese: their English is the TTS's, vi-en's target.
VIETNAMESE = (*TRANCHE, *(source for source in SOURCES_40K if repo.SOURCES[source].lang == "vi"))
# The proper-noun fallback: a broken English clip at normal pace whose CER is at most this reads its line, the ASR
# spelling its names otherwise ("Linh Lan" heard "Ling Lang"); from 0.10 about half are real defects (curation.md).
FALLBACK_CER = 0.10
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
# Text gates, applied before audio measurement (each corpus meets those that concern it).
TEXT_GATES = ["no clip", "clean", "broken", "Vietnamese letters", "ocr", "markup", "transcript", "overlap"]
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
# A curation's columns but the gates (`gate`).
COLUMNS = [name for name in SCHEMA.names if name != "text"]
# The 40k rows: the curation's columns, the cleaning's drop and, for English TTS, its line and what its ASR heard.
ROWS_40K = pa.schema([*(SCHEMA.field(name) for name in COLUMNS), ("drop", pa.string()), ("text_en", pa.string()),
                      ("en_asr", pa.string())])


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


def tranche_shards(source: str, files: list[str], parts: Iterable[str]) -> list[str]:
    """A tranche source's shards (of the repo's `files`) that have all of `parts`, as a shard is
    cached only then, less the held-out ones."""
    names = [{Path(f).name for f in files if f.startswith(f"{source}/{part}/")} for part in parts]
    return sorted(set.intersection(*names) - repo.SOURCES[source].heldout)


def tranche(pool: ThreadPoolExecutor) -> pa.Table:
    files = hub_files(repo.REPO)
    tables = []
    for source in TRANCHE:
        shards = tranche_shards(source, files, PARTS)
        found = pa.concat_tables(pool.map(lambda name: tranche_shard(source, name), shards))
        print(f"{source}: {len(shards)} shards, {found.num_rows:,} rows", flush=True)
        tables.append(found)
    return pa.concat_tables(tables)


def parts_40k(source: str) -> dict[str, list[str]]:
    """The parts of a 40k source's shard `read-40k` takes, with their columns: the real clip's length and its
    transcript's CER, the cleaning's drop, the TTS clip's length and flag, and for English TTS its line and what its
    ASR heard."""
    real = repo.SOURCES[source].lang
    tts = "vi" if real == "en" else "en"
    parts = {"segments": ["id", "speaker", "duration_s"], f"asr_{real}": ["id", "cer"], "clean": ["id", "drop"],
             f"{tts}_audio": ["id", f"{tts}_duration_s", f"{tts}_broken"]}
    if tts == "en":
        parts["en_audio"].append("en_asr")
        parts["text_en"] = ["id", "text_en"]
    return parts


def shard_40k(source: str, name: str, parts: dict[str, list[str]]) -> pa.Table:
    """A 40k source's shard: its voiced rows (the TTS's flag set), the only ones its caches can hold."""
    segments = read(repo.REPO, f"{source}/segments/{name}", parts["segments"])
    if not segments.num_rows:  # a tar without captions (yodas 0077): its TTS part's columns are typed null
        return ROWS_40K.empty_table()
    tables = {"segments": segments, **{part: read(repo.REPO, f"{source}/{part}/{name}", columns)
                                       for part, columns in parts.items() if part != "segments"}}
    for part, table in tables.items():
        if not table["id"].equals(segments["id"]):
            raise RuntimeError(f"{source}/{part}/{name} does not hold the segments' rows in their order")
    real = repo.SOURCES[source].lang
    tts = "vi" if real == "en" else "en"
    audio, rows = tables[f"{tts}_audio"], segments.num_rows
    clips = {real: segments["duration_s"], tts: audio[f"{tts}_duration_s"]}
    table = pa.table({
        "id": segments["id"],
        "corpus": pa.repeat(source, rows),
        "speaker": segments["speaker"],
        "en_s": clips["en"],
        "vi_s": clips["vi"],
        "cer": tables[f"asr_{real}"]["cer"],
        "broken": audio[f"{tts}_broken"],
        "drop": tables["clean"]["drop"],
        "text_en": tables["text_en"]["text_en"] if tts == "en" else pa.nulls(rows, pa.string()),
        "en_asr": audio["en_asr"] if tts == "en" else pa.nulls(rows, pa.string()),
    }).cast(ROWS_40K)
    return table.filter(pc.is_valid(table["broken"]))


def rows_40k(pool: ThreadPoolExecutor) -> pa.Table:
    files = hub_files(repo.REPO)
    tables = []
    for source in SOURCES_40K:
        parts = parts_40k(source)
        shards = tranche_shards(source, files, parts)
        found = pa.concat_tables(pool.map(lambda name: shard_40k(source, name, parts), shards))
        print(f"{source}: {len(shards)} shards, {found.num_rows:,} voiced rows", flush=True)
        tables.append(found)
    return pa.concat_tables(tables)


def patch_broken(directory: Path) -> None:
    """Fetch only `id` and `en_broken` for the tranche shards and attach/update `broken` on
    `<directory>/rows.parquet` (~30 s, avoids a 40-min full `read`)."""
    rows_path = directory / "rows.parquet"
    table = pq.read_table(rows_path)
    files = hub_files(repo.REPO)
    jobs = [(source, name) for source in TRANCHE for name in tranche_shards(source, files, PARTS)]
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


def leave_out(gates: np.ndarray, name: str, rows: np.ndarray) -> None:
    """Gives the gate `name` to `rows` that `gates` (codes of GATES, 1-based; 0 kept) still keeps."""
    gates[rows & (gates == 0)] = GATES.index(name) + 1


def recording_s(table: pa.Table) -> np.ndarray:
    """Each row's recording's seconds: its Vietnamese clip in a Vietnamese corpus, else its English one."""
    return np.where(np.isin(table["corpus"].to_numpy(zero_copy_only=False), VIETNAMESE),
                    table["vi_s"].to_numpy(zero_copy_only=False), table["en_s"].to_numpy(zero_copy_only=False))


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
    real_s = recording_s(table)  # for a speaker's hours
    gate = np.zeros(len(ids), dtype=np.int8)

    def drop(name: str, rows: np.ndarray, target: np.ndarray = gate) -> None:
        leave_out(target, name, rows)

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


def english_cer(norm, line: str, asr: str) -> float:
    """An English line's CER against its ASR, on the strings the check's WER compares (`voice.english_compared`)."""
    import jiwer

    ref, hyp = english_compared(norm, line, asr)
    if not ref.strip():
        return 0.0  # nothing to say: the check's WER is 0 too
    return jiwer.cer(ref, hyp) if hyp.strip() else 1.0


def vietnamese_letters(en_asr: str, text_en: str) -> bool:
    """Whether the English ASR wrote Vietnamese letters the English line lacks: a clause the TTS spoke in Vietnamese,
    or a Vietnamese name the ASR spelled otherwise (tranche-cache.md#gates)."""
    have = set(unicodedata.normalize("NFC", text_en).lower())
    return any(c in VI_LETTERS and c not in have for c in unicodedata.normalize("NFC", en_asr).lower())


def curate_40k(table: pa.Table) -> tuple[pa.Table, np.ndarray, np.ndarray]:
    """The 40k rows (`read-40k`'s) in id order and each one's first gate in GATES (1-based; 0 kept) for vi-en and for
    en-vi (the module's docstring): their caches keep every voiced row both ways, so the TTS's own flags leave the
    direction whose target it is here, each row's real clip staying a repeat row's target and its pair's timing."""
    table = table.sort_by("id")
    vietnamese = np.isin(table["corpus"].to_numpy(zero_copy_only=False), VIETNAMESE)  # English TTS: vi-en's target
    broken = table["broken"].to_numpy(zero_copy_only=False)
    clean = pc.is_valid(table["drop"]).to_numpy(zero_copy_only=False)
    vi_en, en_vi = np.zeros(table.num_rows, dtype=np.int8), np.zeros(table.num_rows, dtype=np.int8)
    leave_out(vi_en, "clean", clean)
    leave_out(en_vi, "clean", clean)

    def texts(rows: np.ndarray) -> Iterator[tuple[int, str, str, float]]:
        """Each of `rows` with its English line, its ASR and its English clip's seconds."""
        at = pa.array(rows)
        return zip(rows.tolist(), table["text_en"].take(at).to_pylist(), table["en_asr"].take(at).to_pylist(),
                   table["en_s"].take(at).to_pylist())

    norm = english_normalizer()
    fallback = np.zeros(table.num_rows, dtype=bool)
    for row, line, asr, seconds in texts(np.nonzero(vietnamese & broken & (vi_en == 0))[0]):
        fallback[row] = normal_pace(seconds, line) and english_cer(norm, line, asr) <= FALLBACK_CER
    leave_out(vi_en, "broken", vietnamese & broken & ~fallback)
    leave_out(en_vi, "broken", ~vietnamese & broken)
    letters = np.zeros(table.num_rows, dtype=bool)
    for row, line, asr, _ in texts(np.nonzero(vietnamese & (vi_en == 0))[0]):
        letters[row] = vietnamese_letters(asr, line)
    leave_out(vi_en, "Vietnamese letters", letters)
    return table, vi_en, en_vi


def report(table: pa.Table, vi_en: np.ndarray, en_vi: np.ndarray, measured: np.ndarray) -> None:
    """Hours and rows of each corpus's recordings each way: taken by each gate, kept, and of those
    kept the ones the audio pass has not measured."""
    corpus = table["corpus"].to_numpy(zero_copy_only=False)
    names = sorted(set(corpus))
    for direction, gate in (("vi-en", vi_en), ("en-vi", en_vi)):
        lines = [("all", np.ones(len(gate), dtype=bool)),
                 *((name, gate == i + 1) for i, name in enumerate(GATES)),
                 ("kept", gate == 0), ("kept, unmeasured", (gate == 0) & ~measured)]
        for unit, weight in (("hours", recording_s(table) / 3600), ("rows", np.ones(len(gate)))):
            print(f"\n{direction}: {unit} of each corpus's recordings")
            print(f"{'':<20}" + "".join(f"{name:>11}" for name in [*names, "total"]))
            for label, rows in lines:
                cells = [weight[rows & (corpus == name)].sum() for name in names] + [weight[rows].sum()]
                print(f"{label:<20}" + "".join(f"{cell:>11,.0f}" for cell in cells))


def reasons(gate: np.ndarray) -> pa.DictionaryArray:
    """Gate codes (`curate`'s) as gate names, null where kept."""
    return pa.DictionaryArray.from_arrays(pa.array(gate - 1, pa.int8(), mask=gate == 0), pa.array(GATES))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["read", "read-40k", "patch-broken", "gate"])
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
    if args.stage == "read-40k":
        with ThreadPoolExecutor(READERS) as pool:
            table = rows_40k(pool)
        pq.write_table(table, args.dir / "rows-40k.parquet", compression="zstd")
        print(f"wrote {table.num_rows:,} rows to {args.dir / 'rows-40k.parquet'}")
        return
    if args.stage == "patch-broken":
        patch_broken(args.dir)
        return
    first, first_vi_en, first_en_vi, measured = curate(pq.read_table(args.dir / "rows.parquet"), args.measures)
    new, new_vi_en, new_en_vi = curate_40k(pq.read_table(args.dir / "rows-40k.parquet"))
    vi_en, en_vi = np.concatenate([first_vi_en, new_vi_en]), np.concatenate([first_en_vi, new_en_vi])
    out = pa.concat_tables([first.select(COLUMNS), new.select(COLUMNS)])
    if pc.count_distinct(out["id"]).as_py() != out.num_rows:
        raise RuntimeError("an id is in more than one row: its gates would be ambiguous")
    out = out.append_column("vi_en", reasons(vi_en)).append_column("en_vi", reasons(en_vi))
    pq.write_table(out, args.dir / "curation-40k.parquet", compression="zstd")
    print(f"wrote {out.num_rows:,} rows to {args.dir / 'curation-40k.parquet'}")
    report(out, vi_en, en_vi, np.concatenate([measured, np.zeros(new.num_rows, dtype=bool)]))


if __name__ == "__main__":
    main()
