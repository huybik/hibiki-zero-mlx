#!/usr/bin/env python
"""Build the evaluation sets as `eval.py` pair files.

Writes, under --out-dir (default data/eval):

  fleurs-vi/{dev,test}.jsonl       FLEURS vi_vn read speech (16 kHz) with the English FLoRes text
                                   of the same sentence id; dev selects checkpoints, test reports.
  fleurs-en/{dev,test}.jsonl       the other way, for English to Vietnamese: FLEURS en_us speech
                                   with the Vietnamese text of the same sentence id.
  multimed-vi/{select,final}.jsonl MultiMed-ST Vietnamese `corrected.test` (8 kHz conversational
                                   medical speech, human-corrected English), split in two seeded
                                   halves: select gates checkpoints, final reports.
  en-vi-val/{cv27,libriheavy}.jsonl  seeded samples of the EN-VI dataset's validation split (Common
                                   Voice dev and Libriheavy dev, Vietnamese TTS in the English
                                   speaker's voice): the training data's own domain, held out.
  en-vi-val-en/{cv27,libriheavy}.jsonl  the same rows heard in English (the real recordings, decoded
                                   as the cache builder decodes them), for English to Vietnamese.
  en-vi-val-noisy/{cv27,libriheavy}.jsonl  the same rows with every clip under `augment`'s
                                   simulated recording conditions (24 kHz WAV, resampled as eval.py
                                   resamples the clean clips), against which the clean set shows
                                   what the channel alone costs.
  en-vi-val-en-noisy/{cv27,libriheavy}.jsonl  en-vi-val-en's English clips under the same
                                   conditions, for English to Vietnamese.
  giga-heldout/test.jsonl          a seeded sample of the real-Vietnamese tranche's own rows
                                   from the GigaSpeech 2 archives held out of training
                                   (`repo.SOURCES["giga"].heldout`): real speech, the corpus
                                   transcript, the tranche's machine English (text_en). Built
                                   from the gated tranche repo, so it needs an HF_TOKEN granted
                                   access, and its audio never goes to a public repo (GigaSpeech
                                   2's terms).
  giga-heldout/short.jsonl         the short turns an app hears: clips of 1-5 s from the same
                                   archives' recordings test.jsonl does not hold, read against the
                                   training text of every source (the 40k ones too), also without
                                   a text a training row says word for word (its machine English
                                   trained). Built after test.jsonl, kept off public repos alike.
  giga-heldout/validation.jsonl    not an eval.py pair file: the rows of the teacher-forced
                                   validation cache (`training.cache.tranche build giga --heldout`),
                                   every row of the held-out archives the Vietnamese-side gate keeps,
                                   by short.jsonl's overlap rules (no run of any source's training text, no
                                   text a training row says), from the recordings neither test.jsonl
                                   nor short.jsonl holds; `id` is the segments row's, no audio.
                                   Built after both, kept off public repos alike.
  yodas-en/short.jsonl             short English turns, the other way: whole caption runs of 1-5 s
                                   from a YODAS3 tar the ingest never took, heard by Qwen3-ASR in
                                   MLX, their Vietnamese a reference no training row was made with
                                   (Claude, through the Mac's local API). On the Mac.

Each row holds `id`, `vi_audio` (the clip's path; `en_audio` in the sets heard in English, which
`eval.py` translates the other way), `text_vi`, `text_en` and `duration_s`. These sets
are for evaluation only and never enter training. Needs huggingface_hub, pyarrow, sphn, soxr and
torch (giga-heldout also PyAV and num2words, en-vi-val-en PyAV); runs on the Mac or the pod.

Run from the repo root; a rerun rebuilds the sets it names. The noisy sets are built from the
clean ones, and the first downloads the noise bank (1.3 GB) into --bank-dir:
  python -m training.tranche.eval_sets  # fleurs-vi, multimed-vi, en-vi-val
  python -m training.tranche.eval_sets --sets en-vi-val-noisy
  python -m training.tranche.eval_sets --sets en-vi-val-en en-vi-val-en-noisy  # English to Vietnamese
  python -m training.tranche.eval_sets --sets giga-heldout  # gated: an HF_TOKEN granted access
  python -m training.tranche.eval_sets --sets giga-heldout-short yodas-en-short  # on the Mac, the short turns
  python -m training.tranche.eval_sets --sets giga-heldout-validation  # gated, after giga-heldout and its short
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import io
import json
import math
import random
import re
import tarfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import sphn
import torch
from huggingface_hub import hf_hub_download

from training.core.audio import augment
from training.core.paths import EN_VI_REPO, EN_VI_REVISION, repo_display_path, resolve_repo_path

FLEURS_REPO = "google/fleurs"
FLEURS_REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
FLEURS_RATE = 16_000
FLEURS_LOCALES = {"vi": "vi_vn", "en": "en_us"}
MULTIMED_REPO = "leduckhai/MultiMed-ST"
MULTIMED_REVISION = "d8c3b300b0f2e2ec8fa2113df3bdbc25f5e64668"
MULTIMED_FILE = "vietnamese/corrected.test-00000-of-00001.parquet"
MULTIMED_SEED = 0
EN_VI_SOURCES = {
    "cv27": ["cv27-00000"],
    "libriheavy": ["libriheavy-dev-00000", "libriheavy-dev-00001"],
}
EN_VI_ROWS = 180  # per source
EN_VI_SEED = 0
OPUS_RATE = 48_000
NOISY_SEED = 0
GIGA_HELDOUT_REVISION = "5111b38c705e7c0d630ff3c6f5bfaf4e5f51b0d1"  # repo.REPO, 2026-11-08
GIGA_HELDOUT_ROWS = 1_000
GIGA_HELDOUT_SEED = 0
# The short sets: turns as an app hears them, a few a recording.
SHORT_S = (1.0, 5.0)
SHORT_ROWS = 400
SHORT_PER_RECORDING = 2
SHORT_MIN_WORDS = 3  # a backchannel ("yeah, okay") tests no translation, and its chrF is noise
SHORT_SEED = 0
GIGA_SHORT_REVISION = "7e3e499c51e76cfe06d64f766234fdfc4805370b"  # repo.REPO, 2026-12-08: every 40k source's text
# YODAS3's English tars the short turns come from, in order: the ingest took 0000-0334.
YODAS_EN_SHORT = ("espnet/yodas3.1", "0f84863482334602de47c4bfe2ff8f0b1dd25a46",
                  ("data/en/audio/1000.tar", "data/en/audio/1001.tar"))
# A turn: words starting no more than this apart, the words before and after it starting more than this from its own
# (`yodas.runs_of`; the ingest's 2 s, `yodas.RUN_GAP_S`, gave 65 turns in the 1000 tar's first 79 videos).
TURN_GAP_S = 1.0
ASR_MLX = "mlx-community/Qwen3-ASR-1.7B-8bit"  # the ingest's Qwen3-ASR-1.7B, in MLX
TRANSLATOR = "claude-opus-5-5"
LOCAL_API = "http://127.0.0.1:8787"  # the Mac's Claude API (~/.local/share/claude-local-api)
TRANSLATE_BATCH = 50


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out-dir", type=Path, default=Path("data/eval"))
    parser.add_argument(
        "--sets",
        nargs="+",
        choices=(
            "fleurs", "fleurs-en", "multimed", "en-vi-val", "en-vi-val-en", "en-vi-val-noisy",
            "en-vi-val-en-noisy", "giga-heldout", "giga-heldout-short", "giga-heldout-validation", "yodas-en-short",
        ),
        default=["fleurs", "multimed", "en-vi-val"],
    )
    parser.add_argument(
        "--bank-dir",
        type=Path,
        default=Path("data/rirs_noises"),
        help="Where `augment` keeps OpenSLR 28 (downloaded on first use); for the noisy sets.",
    )
    return parser.parse_args()


def download(repo: str, revision: str, filename: str) -> Path:
    return Path(hf_hub_download(repo, filename, repo_type="dataset", revision=revision))


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)
    print(f"{repo_display_path(path)}: {len(rows)} rows", flush=True)


def fleurs_tsv(path: Path) -> list[dict[str, str]]:
    """FLEURS rows: sentence id, wav name, raw text, normalized text, characters, samples, gender."""
    columns = ("sentence_id", "file_name", "raw", "normalized", "chars", "samples", "gender")
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t", quoting=csv.QUOTE_NONE)
        return [dict(zip(columns, line, strict=True)) for line in reader]


def build_fleurs(out_dir: Path, heard: str) -> None:
    """fleurs-<heard>: the dev and test speech of one language, each clip with the other
    language's text of its sentence."""
    other = "en" if heard == "vi" else "vi"
    locale, other_locale, name = FLEURS_LOCALES[heard], FLEURS_LOCALES[other], f"fleurs-{heard}"
    reference: dict[str, str] = {}
    for split in ("train", "dev", "test"):
        for row in fleurs_tsv(download(FLEURS_REPO, FLEURS_REVISION, f"data/{other_locale}/{split}.tsv")):
            if reference.setdefault(row["sentence_id"], row["raw"]) != row["raw"]:
                raise RuntimeError(f"FLEURS {other_locale} sentence {row['sentence_id']} has two texts")
    for split in ("dev", "test"):
        audio_dir = out_dir / name / "audio" / split
        audio_dir.mkdir(parents=True, exist_ok=True)
        archive = download(FLEURS_REPO, FLEURS_REVISION, f"data/{locale}/audio/{split}.tar.gz")
        with tarfile.open(archive) as tar:
            for member in tar:
                if member.isfile() and member.name.endswith(".wav"):
                    target = audio_dir / Path(member.name).name
                    source = tar.extractfile(member)
                    if source is None:
                        raise RuntimeError(f"Cannot read {member.name} in {archive}")
                    target.write_bytes(source.read())
        rows, missing = [], 0
        for row in fleurs_tsv(download(FLEURS_REPO, FLEURS_REVISION, f"data/{locale}/{split}.tsv")):
            if row["sentence_id"] not in reference:
                missing += 1
                continue
            wav = audio_dir / row["file_name"]
            if not wav.is_file():
                raise RuntimeError(f"FLEURS {locale} {split} lacks the audio {row['file_name']}")
            rows.append(
                {
                    "id": f"{name}/{split}/{Path(row['file_name']).stem}",
                    f"{heard}_audio": repo_display_path(wav),
                    f"text_{heard}": row["raw"],
                    f"text_{other}": reference[row["sentence_id"]],
                    "duration_s": int(row["samples"]) / FLEURS_RATE,
                    "sentence_id": row["sentence_id"],
                }
            )
        if missing:
            print(f"{name}/{split}: {missing} rows have no {other_locale} sentence, skipped")
        write_rows(out_dir / name / f"{split}.jsonl", rows)


def build_multimed(out_dir: Path) -> None:
    table = pq.read_table(
        download(MULTIMED_REPO, MULTIMED_REVISION, MULTIMED_FILE),
        columns=["audio", "duration", "text", "English"],
    )
    audio_dir = out_dir / "multimed-vi" / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, row in enumerate(table.to_pylist()):
        if not row["English"].strip() or not row["text"].strip():
            raise RuntimeError(f"MultiMed-ST row {index} has an empty transcript or translation")
        audio = audio_dir / f"{index:05d}.ogg"
        audio.write_bytes(row["audio"]["bytes"])
        rows.append(
            {
                "id": f"multimed-vi/{index:05d}",
                "vi_audio": repo_display_path(audio),
                "text_vi": row["text"],
                "text_en": row["English"],
                "duration_s": row["duration"],
                "source_segment": row["audio"]["path"],
            }
        )
    order = list(range(len(rows)))
    random.Random(MULTIMED_SEED).shuffle(order)
    half = len(order) // 2
    for name, indexes in (("select", order[:half]), ("final", order[half:])):
        write_rows(out_dir / "multimed-vi" / f"{name}.jsonl", [rows[i] for i in sorted(indexes)])


def opus_pre_skip(data: bytes, name: str) -> int:
    """The samples a decoder drops from the start of an Ogg Opus stream (RFC 7845 section 5.1).
    The stream must be mono and without output gain, which sphn would not apply."""
    head = data.find(b"OpusHead")
    if head < 0:
        raise RuntimeError(f"{name}: not an Ogg Opus stream")
    channels = data[head + 9]
    gain = int.from_bytes(data[head + 16 : head + 18], "little", signed=True)
    if channels != 1 or gain:
        raise RuntimeError(f"{name}: Opus stream has {channels} channels and output gain {gain}")
    return int.from_bytes(data[head + 10 : head + 12], "little")


def decode_opus(data: bytes, duration_s: float, name: str) -> Any:
    """Decode a 48 kHz Ogg Opus clip to its stored duration. sphn returns every packet's samples:
    the encoder's pre-skip, which this drops, and the last packet's padding, which the cut at the
    stored duration drops. The granule positions cannot serve instead: the TTS encoder counts the
    pre-skip twice, so they run 312 samples past the audio. sphn decodes with libopus and PyAV, the
    cache builder's decoder, with FFmpeg's own: they agree on the Common Voice clips but not on
    the Libriheavy ones, so this is not the training decode (`training.core.audio.decode` is)."""
    pre_skip = opus_pre_skip(data, name)
    wav, rate = sphn.read_opus_bytes(data)
    if rate != OPUS_RATE:
        raise RuntimeError(f"{name}: Opus decoded at {rate} Hz")
    wav = wav[:, pre_skip:]
    samples = round(duration_s * OPUS_RATE)
    # As the cache builder's duration gate: a truncated clip decodes without error, only shorter.
    # A whole one holds its stored samples and less than one 20 ms packet of padding.
    if not 0 <= wav.shape[-1] - samples < 0.02 * OPUS_RATE:
        decoded = wav.shape[-1] / OPUS_RATE
        raise RuntimeError(f"{name}: decoded {decoded:.3f} s, stored {duration_s:.3f} s")
    return wav[:, :samples]


def build_en_vi_val(out_dir: Path, heard: str) -> None:
    """The seeded validation rows with the clip of one language: en-vi-val holds the Vietnamese
    TTS, en-vi-val-en the same rows' English recordings."""
    name = "en-vi-val" if heard == "vi" else f"en-vi-val-{heard}"
    for source, shards in EN_VI_SOURCES.items():
        tables = [
            pq.read_table(
                download(EN_VI_REPO, EN_VI_REVISION, f"data/validation/{shard}.parquet"),
                columns=["id", "speaker", "text_vi", "text_en", f"{heard}_audio", f"{heard}_duration_s"],
            )
            for shard in shards
        ]
        locations = [
            (shard, index) for shard, table in zip(shards, tables) for index in range(len(table))
        ]
        random.Random(EN_VI_SEED).shuffle(locations)
        audio_dir = out_dir / name / "audio" / source
        audio_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        for shard, index in sorted(locations[:EN_VI_ROWS]):
            row = tables[shards.index(shard)].slice(index, 1).to_pylist()[0]
            wav = audio_dir / f"{row['id'].replace('/', '_')}.wav"
            data, duration = row[f"{heard}_audio"]["bytes"], row[f"{heard}_duration_s"]
            if heard == "vi":
                sphn.write_wav(wav, decode_opus(data, duration, row["id"]), OPUS_RATE)
            else:  # Common Voice's MP3 and Libriheavy's Opus, as the cache builder decodes them
                from training.core.audio.decode import decode

                audio, rate = decode(data)
                if abs(len(audio) / rate - duration) > 0.02:
                    raise RuntimeError(f"{row['id']}: decoded {len(audio) / rate:.3f} s, stored {duration:.3f} s")
                sphn.write_wav(wav, audio, rate)
            rows.append(
                {
                    "id": f"{name}/{row['id']}",
                    f"{heard}_audio": repo_display_path(wav),
                    "text_vi": row["text_vi"],
                    "text_en": row["text_en"],
                    "duration_s": round(duration, 2),
                    "speaker": row["speaker"],
                    "source_row": f"data/validation/{shard}.parquet#r{index}",
                }
            )
        write_rows(out_dir / name / f"{source}.jsonl", rows)


def build_en_vi_val_noisy(out_dir: Path, bank: augment.Bank, heard: str) -> None:
    """A built clean en-vi-val set (en-vi-val heard in Vietnamese, en-vi-val-en in English) with
    every clip under `augment`'s conditions, drawn from the clean row's id."""
    clean_name = "en-vi-val" if heard == "vi" else f"en-vi-val-{heard}"
    name = f"{clean_name}-noisy"
    column = f"{heard}_audio"
    for source in EN_VI_SOURCES:
        audio_dir = out_dir / name / "audio" / source
        audio_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        clean = (out_dir / clean_name / f"{source}.jsonl").read_text().splitlines()
        for row in map(json.loads, clean):
            # Resampled as eval.py resamples the clean clip (eval_rows.audio_read), so the
            # two sets differ by the conditions alone.
            wav, rate = sphn.read(resolve_repo_path(Path(row[column])))
            clip = torch.from_numpy(sphn.resample(wav, rate, augment.SAMPLE_RATE)[0])
            conditions = bank.draw(f"{NOISY_SEED}:{row['id']}")
            noisy = bank.apply(clip, conditions)
            path = audio_dir / Path(row[column]).name
            sphn.write_wav(path, noisy.numpy()[None], augment.SAMPLE_RATE)
            row_name = row["id"].removeprefix(f"{clean_name}/")
            rows.append(
                row
                | {"id": f"{name}/{row_name}", column: repo_display_path(path)}
                | {"conditions": dataclasses.asdict(conditions)}
            )
        write_rows(out_dir / name / f"{source}.jsonl", rows)


def words(text: str) -> str:
    """A transcript's words, lower case and without punctuation: two segments that say the same match."""
    return " ".join(re.findall(r"\w+", text.lower()))


def giga_heldout_rows(revision: str) -> tuple[dict[str, tuple[Path, list[dict]]], list[tuple[str, int, str]],
                                              set[tuple[str, ...]], set[str]]:
    """The held-out GigaSpeech 2 archives at `revision`: each one's segments file and rows; the rows the training's
    Vietnamese-side gate keeps (`filters.vi_gate`), as (archive, index, text); those texts' runs (the cache build's
    overlap rule, `filters.runs`) that any training doc's transcripts hold, joined in order as the trainer joins a doc's
    rows into a stream; and those texts a training row says word for word (`words`), which a sentence too short for a
    run escapes."""
    from itertools import groupby

    from training.core.data import repo
    from training.core.data.filters import grams_of, matches, training_texts, vi_gate
    from training.core.data.repo import read_parts

    columns = {
        "segments": ["id", "doc", "text", "duration_s"],
        "text_en": ["id", "text_en"],
        "asr_vi": ["id", "asr_vi", "language", "cer"],
    }
    shards, kept = {}, []
    for name in sorted(repo.SOURCES["giga"].heldout):
        files = {part: download(repo.REPO, revision, f"giga/{part}/{name}") for part in columns}
        rows = read_parts("giga", name, files, columns)
        if any(row["text_en"] is None for row in rows):
            raise RuntimeError(f"giga/text_en/{name} has rows without a translation")
        shards[name] = (files["segments"], rows)
        kept += [(name, i, row["text"]) for i, row in enumerate(rows) if vi_gate(row) is None]
    # GigaSpeech 2's recordings repeat stories, forecasts and outros across archives, and the same
    # Vietnamese got the same machine English, so holding out archives does not hold out the text.
    grams = grams_of(text for _, _, text in kept)
    texts = {words(text) for _, _, text in kept}
    seen: set[tuple[str, ...]] = set()
    said: set[str] = set()
    for _, rows in training_texts(revision):
        said |= {said_text for _, _, text in rows if (said_text := words(text)) in texts}
        for _, doc in groupby(rows, key=lambda row: row[1]):
            seen |= matches(" ".join(text for _, _, text in doc), grams)
    return shards, kept, seen, said


def write_giga(out_dir: Path, name: str, shards: dict[str, tuple[Path, list[dict]]],
               picked: list[tuple[str, int]]) -> None:
    """The `picked` (archive, index) rows of `shards` as giga-heldout/`name`.jsonl, each one segment as a cache row is,
    decoded as the cache build decodes it; ids `giga-heldout/<row>` in test.jsonl, `giga-heldout/<name>/<row>` else."""
    from training.core.audio.decode import decode

    audio_dir = out_dir / "giga-heldout" / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    prefix = "giga-heldout/" if name == "test" else f"giga-heldout/{name}/"
    out = []
    for archive, (segments, rows) in shards.items():
        indexes = [i for shard, i in picked if shard == archive]
        clips = pq.read_table(segments, columns=["audio"]).take(indexes).column("audio").to_pylist()
        for index, clip in zip(indexes, clips, strict=True):
            row = rows[index]
            pcm, rate = decode(clip["bytes"])
            wav = audio_dir / f"{row['id'].replace('/', '_')}.wav"
            sphn.write_wav(wav, pcm[None], rate)
            out.append(
                {
                    "id": prefix + row["id"].removeprefix("giga/"),
                    "vi_audio": repo_display_path(wav),
                    "text_vi": row["text"],
                    "text_en": row["text_en"],
                    "duration_s": row["duration_s"],
                    "doc": row["doc"],
                    "source_row": f"giga/segments/{archive}#r{index}",
                }
            )
    write_rows(out_dir / "giga-heldout" / f"{name}.jsonl", out)


def build_giga_heldout(out_dir: Path) -> None:
    """Rows of the held-out GigaSpeech 2 archives that the training's Vietnamese-side gate keeps and that share no run
    with any training doc's transcripts (`giga_heldout_rows`), read at GIGA_HELDOUT_REVISION."""
    from training.core.data.filters import runs, spoken

    shards, kept, seen, _ = giga_heldout_rows(GIGA_HELDOUT_REVISION)
    candidates = [(name, i) for name, i, text in kept if not runs(spoken(text)) & seen]
    print(f"giga-heldout: {len(candidates)} of {len(kept)} gated rows share no run with training")
    random.Random(GIGA_HELDOUT_SEED).shuffle(candidates)
    write_giga(out_dir, "test", shards, sorted(candidates[:GIGA_HELDOUT_ROWS]))


def build_giga_short(out_dir: Path) -> None:
    """giga-heldout/short: SHORT_ROWS clips of SHORT_S and SHORT_MIN_WORDS, at most SHORT_PER_RECORDING a
    recording, in a SHORT_SEED order, from the held-out archives' recordings test.jsonl does not hold, by test's rules
    read at GIGA_SHORT_REVISION (every source's training text, the 40k ones too), and without a text a training row
    says word for word, whose machine English the training then holds."""
    from training.core.data.filters import runs, spoken

    test = out_dir / "giga-heldout" / "test.jsonl"
    if not test.is_file():
        raise RuntimeError(f"{test} is missing: the short set leaves out its recordings, so build giga-heldout first")
    tested = {json.loads(line)["doc"] for line in test.open(encoding="utf-8")}
    shards, kept, seen, said = giga_heldout_rows(GIGA_SHORT_REVISION)
    row = lambda item: shards[item[0]][1][item[1]]  # noqa: E731
    candidates = [(name, i) for name, i, text in kept
                  if SHORT_S[0] <= row((name, i))["duration_s"] <= SHORT_S[1] and row((name, i))["doc"] not in tested
                  and len(text.split()) >= SHORT_MIN_WORDS and not runs(spoken(text)) & seen and words(text) not in said]
    random.Random(SHORT_SEED).shuffle(candidates)
    taken: Counter = Counter()
    picked = []
    for item in candidates:
        if taken[row(item)["doc"]] < SHORT_PER_RECORDING:
            taken[row(item)["doc"]] += 1
            picked.append(item)
            if len(picked) == SHORT_ROWS:
                break
    print(f"giga-heldout/short: {len(picked)} of {len(candidates)} rows of {SHORT_S[0]:.0f}-{SHORT_S[1]:.0f} s, "
          f"{len({row(item)['doc'] for item in picked})} recordings; {len(said)} gated texts a training row says")
    write_giga(out_dir, "short", shards, sorted(picked))


def build_giga_validation(out_dir: Path) -> None:
    """giga-heldout/validation: the held-out archives' rows that the Vietnamese-side gate keeps, by the short set's
    rules (read at GIGA_SHORT_REVISION: no run of any source's training text, no text a training row says word for
    word), from the recordings neither test.jsonl nor short.jsonl holds, so the validation cache built from them
    shares no recording with a set that reports. Each row is a segments row's id, its doc and duration."""
    from training.core.data.filters import runs, spoken

    sets = [out_dir / "giga-heldout" / f"{name}.jsonl" for name in ("test", "short")]
    if missing := [path for path in sets if not path.is_file()]:
        raise RuntimeError(f"{missing[0]} is missing: the validation rows leave out its recordings, so build it first")
    reported = {json.loads(line)["doc"] for path in sets for line in path.open(encoding="utf-8")}
    shards, kept, seen, said = giga_heldout_rows(GIGA_SHORT_REVISION)
    rows = [shards[name][1][i] for name, i, text in kept
            if shards[name][1][i]["doc"] not in reported and not runs(spoken(text)) & seen and words(text) not in said]
    print(f"giga-heldout/validation: {len(rows)} of {len(kept)} gated rows, {len({row['doc'] for row in rows})} "
          f"recordings, {sum(row['duration_s'] for row in rows) / 3600:.1f} h; {len(reported)} recordings report")
    write_rows(out_dir / "giga-heldout" / "validation.jsonl",
               [{"id": row["id"], "doc": row["doc"], "duration_s": row["duration_s"]} for row in rows])


def short_turns(meta: dict, webm: bytes) -> list[dict[str, Any]]:
    """A YODAS3 video's whole caption runs of SHORT_S and SHORT_MIN_WORDS (a turn: TURN_GAP_S), each cut as the
    ingest cuts a run (`yodas.cut_run`), at most SHORT_PER_RECORDING, tried in an order drawn from the video's id."""
    import av

    from training.tranche import yodas

    words_, tags, tag_share = yodas.caption(meta)
    if not words_ or tag_share > yodas.MAX_TAG_SHARE:
        return []
    runs = yodas.runs_of(words_, tags, TURN_GAP_S)
    order = [k for k, run in enumerate(runs)
             if len(run) >= SHORT_MIN_WORDS and run[-1][0] - run[0][0] + yodas.TAIL_S[0] <= SHORT_S[1]]
    rng = random.Random(meta["id"])
    rng.shuffle(order)
    turns = []
    with av.open(io.BytesIO(webm)) as container:
        stream = container.streams.audio[0]
        stream.codec_context.thread_count = 1
        for k in order:
            run = runs[k]
            lo = runs[k - 1][-1][0] + yodas.WORD_S if k else 0.0
            hi = runs[k + 1][0][0] if k + 1 < len(runs) else math.inf
            pcm, off = yodas.decode(container, stream, max(lo, run[0][0] - yodas.LEAD_S[0]),
                                    min(hi, run[-1][0] + yodas.TAIL_S[1]))
            hi = min(hi, off + len(pcm) / yodas.RATE)
            cut = yodas.cut_run(pcm, off, run, lo, hi, SHORT_S, rng)
            if len(cut) != 1 or cut[0][2] != " ".join(word for _, word in run):
                continue
            a, b, caption = cut[0]
            clip = pcm[int((a - off) * yodas.RATE):int((b - off) * yodas.RATE)]
            if SHORT_S[0] <= len(clip) / yodas.RATE <= SHORT_S[1]:
                turns.append({"doc": meta["id"], "start_s": round(a, 3), "end_s": round(b, 3), "caption": caption,
                              "clip": clip})
                if len(turns) == SHORT_PER_RECORDING:
                    break
    return turns


def translate_claude(texts: list[str]) -> list[str]:
    """`texts` in Vietnamese by TRANSLATOR, through the Mac's local Claude API, TRANSLATE_BATCH a call, the calls at
    once."""
    from anthropic import Anthropic

    client = Anthropic(base_url=LOCAL_API, max_retries=4, timeout=1800,
                       api_key=(Path.home() / ".local/share/claude-local-api/token").read_text().strip())

    def batch(part: list[str]) -> list[str]:
        prompt = ("Translate each English utterance below into natural spoken Vietnamese, as an interpreter would say "
                  "it aloud: the meaning, not word for word; names as said. Reply with only a JSON array of the "
                  f"{len(part)} translations, in order.\n\n" + json.dumps(part, ensure_ascii=False))
        reply = client.messages.create(model=TRANSLATOR, max_tokens=16_000,
                                       messages=[{"role": "user", "content": prompt}])
        text = next(block.text for block in reply.content if block.type == "text")
        out = json.loads(text[text.index("["):text.rindex("]") + 1])
        if len(out) != len(part) or not all(isinstance(line, str) and line.strip() for line in out):
            raise RuntimeError(f"{TRANSLATOR} gave {len(out)} translations for {len(part)} texts")
        return [line.strip() for line in out]

    parts = [texts[i:i + TRANSLATE_BATCH] for i in range(0, len(texts), TRANSLATE_BATCH)]
    with ThreadPoolExecutor(len(parts) or 1) as pool:
        return [line for part in pool.map(batch, parts) for line in part]


def build_yodas_en_short(out_dir: Path) -> None:
    """yodas-en/short: English turns (`short_turns`) from YODAS_EN_SHORT's tars, streamed in their order until
    SHORT_ROWS are heard: Qwen3-ASR (ASR_MLX) hears each in English within yodas_en's max_cer of its caption, its
    transcript is text_en, and one sharing a run with FLEURS en is left out; text_vi is `translate_claude`'s."""
    import numpy as np
    import soxr
    from huggingface_hub import HfFileSystem
    from mlx_audio.stt import load

    from training.tranche import asr, yodas
    from training.core.data import repo
    from training.core.data.filters import eval_grams, overlaps

    model = load(ASR_MLX)
    grams = eval_grams(out_dir, "en")
    max_cer = repo.SOURCES["yodas_en"].max_cer
    source, revision, paths = YODAS_EN_SHORT
    heard: list[dict[str, Any]] = []
    tried = videos = 0

    def hear(turns: list[dict[str, Any]]) -> None:
        clips = [soxr.resample(turn["clip"], yodas.RATE, asr.RATE).astype(np.float32) for turn in turns]
        for turn, result in zip(turns, model.generate(clips), strict=True):
            language = result.language[0] if isinstance(result.language, list) else result.language
            text = result.text.strip()
            if (language == "English" and text and asr.cer(turn["caption"], text, "en") <= max_cer
                    and not overlaps(text, grams, "en")):
                heard.append(turn | {"text_en": text})

    pending: list[dict[str, Any]] = []
    for path in paths:
        if len(heard) >= SHORT_ROWS:
            break
        with HfFileSystem().open(f"datasets/{source}@{revision}/{path}", "rb", block_size=2**24) as stream, \
                tarfile.open(fileobj=stream, mode="r|") as tar:
            meta = None
            for member in tar:
                data = tar.extractfile(member).read()
                if member.name.endswith(".json"):
                    meta = json.loads(data)
                    continue
                if meta is None or Path(member.name).stem != meta["id"]:
                    raise ValueError(f"{path}: {member.name} has no metadata before it")
                pending += [turn | {"tar": path} for turn in short_turns(meta, data)]
                meta, videos = None, videos + 1
                if len(pending) >= 64:
                    tried += len(pending)
                    hear(pending)
                    pending = []
                    print(f"yodas-en/short: {videos} videos, {len(heard)} of {tried} turns heard", flush=True)
                if len(heard) >= SHORT_ROWS:
                    break
    if pending and len(heard) < SHORT_ROWS:
        tried += len(pending)
        hear(pending)
    if len(heard) < SHORT_ROWS:
        raise RuntimeError(f"{', '.join(paths)} gave {len(heard)} short turns, under {SHORT_ROWS}")
    rows = heard[:SHORT_ROWS]
    references = translate_claude([row["text_en"] for row in rows])
    audio_dir = out_dir / "yodas-en" / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for row, text_vi in zip(rows, references, strict=True):
        name = f"{row['doc']}_{row['start_s']:.2f}"
        wav = audio_dir / f"{name}.wav"
        sphn.write_wav(wav, row["clip"][None], yodas.RATE)
        out.append({"id": f"yodas-en/short/{name}", "en_audio": repo_display_path(wav), "text_en": row["text_en"],
                    "text_vi": text_vi, "duration_s": round(len(row["clip"]) / yodas.RATE, 3), "doc": row["doc"],
                    "caption": row["caption"],
                    "source_row": f"{source}@{revision[:8]}:{row['tar']}#{row['doc']}@{row['start_s']}-{row['end_s']}"})
    print(f"yodas-en/short: {len(out)} rows from {len({row['doc'] for row in out})} of {videos} videos "
          f"({tried} turns tried)")
    write_rows(out_dir / "yodas-en" / "short.jsonl", out)


def main() -> None:
    args = parse_args()
    out_dir = resolve_repo_path(args.out_dir)
    if "fleurs" in args.sets:
        build_fleurs(out_dir, "vi")
    if "fleurs-en" in args.sets:
        build_fleurs(out_dir, "en")
    if "multimed" in args.sets:
        build_multimed(out_dir)
    if "en-vi-val" in args.sets:
        build_en_vi_val(out_dir, "vi")
    if "en-vi-val-en" in args.sets:
        build_en_vi_val(out_dir, "en")
    noisy = [
        heard for heard, name in (("vi", "en-vi-val-noisy"), ("en", "en-vi-val-en-noisy")) if name in args.sets
    ]
    if noisy:
        bank = augment.Bank(augment.fetch_bank(resolve_repo_path(args.bank_dir)), "cpu")
        for heard in noisy:
            build_en_vi_val_noisy(out_dir, bank, heard)
    if "giga-heldout" in args.sets:
        build_giga_heldout(out_dir)
    if "giga-heldout-short" in args.sets:
        build_giga_short(out_dir)
    if "giga-heldout-validation" in args.sets:
        build_giga_validation(out_dir)
    if "yodas-en-short" in args.sets:
        build_yodas_en_short(out_dir)


if __name__ == "__main__":
    main()
