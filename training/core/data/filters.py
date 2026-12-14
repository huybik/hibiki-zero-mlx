"""Row filters of the tranche and the text measures behind them
([real-vi-tranche](../../../docs/agent-memory/real-vi-tranche.md#filters)): the cache build drops rows on
them, voice.py skips the rows `vi_gate` drops, YODAS's ingest gates its heard rows by `vi_gate`,
eval_sets builds giga-heldout by the same rules, and translate.py rejects replies `broken` flags.

- `spoken`: a transcript as compared, lower-case words with numbers written out (asr.cer's), in Vietnamese or English;
- the evaluation overlap: a row sharing a run of OVERLAP_N syllables (or a whole shorter sentence) with
  a FLEURS vi or MultiMed-ST vi evaluation sentence, or for an English source OVERLAP_N words with a FLEURS en
  one (data/eval/, built by training.tranche.eval_sets; `eval_grams`, `overlaps`);
- `vi_gate`: the Vietnamese side's gate on a row's asr_vi (its language, its CER against the transcript), and
  `en_gate` the English side's on an English source's asr_en (`GATES`, by the source's language);
- `NON_LATIN`, `VI_LETTERS`: letters of another script than Vietnamese's, and Vietnamese's own beyond ASCII.
- the voicing check's English measures (`english_normalizer`, `english_compared`, `normal_pace` at PACE) and
  the synthetic-voice threshold (`SYNTH_BELOW`), which the curation applies too.
"""
from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from training.core.data.repo import MAX_CER, REPO, SOURCES
from training.core.paths import REPO_ROOT

# The evaluation sets a source's transcripts must not overlap, by its language, and their text field.
EVAL_SETS = {"vi": ("fleurs-vi/dev", "fleurs-vi/test", "multimed-vi/select", "multimed-vi/final"),
             "en": ("fleurs-en/dev", "fleurs-en/test")}
# Syllables. Over the first tranche, no row shares a 13-syllable run with an evaluation sentence;
# runs of 10 or fewer match only stock broadcast phrases ("cảm ơn quý vị và các bạn đã quan tâm", 80 rows).
OVERLAP_N = 13
# An evaluation sentence of MIN_SENTENCE..OVERLAP_N - 1 syllables is matched whole; shorter ones
# ("được", "alo", "vùng nông thôn") would match everyday speech, not leaked content.
MIN_SENTENCE = 9
# Spellings the corpora mix for the same number word, folded to num2words' choice.
NUMBER_VARIANTS = {"ngàn": "nghìn", "linh": "lẻ", "nhăm": "lăm"}
# A longer run of digits is an id or an ASR loop, read digit by digit: num2words overflows on one of
# hundreds of digits (a YODAS row's transcript, 2026-11-25).
MAX_DIGITS = 15
# A letter outside the Latin blocks Vietnamese uses (Basic to Extended-B, Extended Additional).
NON_LATIN = re.compile(r"[^\W\d_\x00-ɏḀ-ỿ]")
# Vietnamese's lower-case letters beyond ASCII: in a TTS clip's English ASR, a clause spoken in Vietnamese
# (the curation's to drop); in a translation, Vietnamese left in (translate.VIETNAMESE_LETTER).
VI_LETTERS = "àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ"
WHISPER_NORMALIZER = ("openai/whisper-large-v3", "06f233f")  # its English normalizer only
# Seconds of audio per character of the line: the bake-off's median English, within the Mac's Vietnamese medians on
# en_speech (0.060-0.068, 2026-11-28); a try off it by 2x either way is broken.
PACE = 0.0636
# A synth part's score (training/tranche/synth.py) under it: a first window is synthetic (calibrated 2026-11-30 on
# the clips of data-40k#synthetic-voices, through the tranche's Opus). Vietnamese scores part in two: our VieNeu TTS
# p99 2.8, FLEURS vi p1 7.15, GigaSpeech 2 (human YouTube) p2 3.7; at 3.0, between them, 99.0% of the TTS is
# flagged, 0.4% of FLEURS, 1.6% of GigaSpeech 2 (4.1% at FLEURS's 1%). English has no such gap (VieNeu p50 -1.1):
# FLEURS and Common Voice's 1%, flagging 99.0% of VieNeu, 60% of VoxCPM2.
SYNTH_BELOW = {"vi": 3.0, "en": -0.53}


def spoken(text: str, lang: str = "vi") -> list[str]:
    """Lower-case NFC words (Vietnamese syllables) without punctuation, numbers written out as words of `lang`:
    PhoAudiobook and GigaSpeech 2 spell numbers, while Qwen3-ASR and FLEURS write digits (on
    PhoAudiobook, digit rows were 48% of those over 0.1 CER before this); YouTube's English captions
    mix both."""
    from num2words import num2words

    def say(digits: str) -> str:
        if len(digits) > MAX_DIGITS:
            return " ".join(num2words(int(d), lang=lang) for d in digits)
        return num2words(int(digits), lang=lang)

    text = unicodedata.normalize("NFC", text).lower()
    text = re.sub(r"(?<=\d)[.,](?=\d{3}\b)", "", text)  # 1.500.000, 1,500,000: thousands separators
    text = re.sub(r"\d+", lambda m: f" {say(m.group())} ", text)
    words = re.sub(r"[^\w\s]", " ", text).split()
    return [NUMBER_VARIANTS.get(w, w) for w in words] if lang == "vi" else words


Grams = dict[int, set[tuple[str, ...]]]  # evaluation runs by length


def runs(words: list[str]) -> set[tuple[str, ...]]:
    """A sentence's runs as the overlap check matches them: every OVERLAP_N-syllable run, or the
    whole sentence of MIN_SENTENCE..OVERLAP_N - 1 syllables; none for a shorter one."""
    if len(words) < MIN_SENTENCE:
        return set()
    n = min(len(words), OVERLAP_N)
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def grams_of(texts: Iterable[str], lang: str = "vi") -> Grams:
    """The runs of these sentences, by length."""
    grams: Grams = {}
    for text in texts:
        if found := runs(spoken(text, lang)):
            grams.setdefault(len(next(iter(found))), set()).update(found)
    return grams


def eval_grams(eval_dir: Path = REPO_ROOT / "data/eval", lang: str = "vi") -> Grams:
    """The runs of the evaluation sentences in `lang`."""
    import json

    return grams_of((json.loads(line)[f"text_{lang}"] for name in EVAL_SETS[lang]
                     for line in open(eval_dir / f"{name}.jsonl")), lang)


def overlaps(text: str, grams: Grams, lang: str = "vi") -> bool:
    """Whether the transcript holds one of the runs."""
    w = spoken(text, lang)
    return any(tuple(w[i:i + n]) in found for n, found in grams.items() for i in range(len(w) - n + 1))


def matches(text: str, grams: Grams) -> set[tuple[str, ...]]:
    """The runs the transcript holds."""
    w = spoken(text)
    return {run for n, found in grams.items() for i in range(len(w) - n + 1) if (run := tuple(w[i:i + n])) in found}


def training_texts(revision: str) -> Iterator[tuple[str, list[tuple[str, str, str]]]]:
    """(source, its (id, doc, text) rows in their order) for each segments shard of REPO at
    `revision` but the held-out ones (`Source.heldout`), sixteen shards read at a time; only those
    columns' chunks are read, not the audio (`hub.read_columns`). A doc's rows are consecutive (ingest)."""
    from huggingface_hub import HfApi

    from training.core.hub import read_columns

    def read(path: str) -> list[tuple[str, str, str]]:
        t = read_columns(REPO, path, ["id", "doc", "text"], revision)
        return list(zip(*t.to_pydict().values()))

    files = HfApi().list_repo_files(REPO, repo_type="dataset", revision=revision)
    with ThreadPoolExecutor(16) as pool:
        for source, src in SOURCES.items():
            shards = [p for p in sorted(files) if re.fullmatch(rf"{source}/segments/[^/]+\.parquet", p)
                      and p.rsplit("/", 1)[1] not in src.heldout]
            for i in range(0, len(shards), 16):
                for rows in pool.map(read, shards[i:i + 16]):
                    yield source, rows


# GigaSpeech 2's transcripts drop these from numbers ("hơn một chuyến" where the speaker says "hơn
# một nghìn chuyến"), a wrong fact the CER barely sees (tranche-cache#gates).
MAGNITUDES = ("nghìn", "triệu", "tỷ")


def magnitudes(text: str) -> list[int]:
    words = spoken(text)
    return [words.count(m) for m in MAGNITUDES]


LANGUAGES = {"vi": "Vietnamese", "en": "English"}  # a source's language as Qwen3-ASR names it


def vi_gate(row: dict, max_cer: float = MAX_CER) -> str | None:
    """The first Vietnamese-side filter that drops a row (its `text` and its asr_vi part's columns):
    the cache build drops such rows, so voice.py does not voice them."""
    if row["language"] != LANGUAGES["vi"]:
        return f"language {row['language'] or 'none'}"
    if round(row["cer"], 6) > max_cer:  # float32: 0.1 is stored as 0.10000000149
        return f"CER {round(row['cer'], 6)} over {max_cer}"
    # Word by word: a swapped magnitude (the ASR's tỷ for the transcript's triệu) is a wrong fact.
    if any(heard > written for heard, written in zip(magnitudes(row["asr_vi"]), magnitudes(row["text"]))):
        return "the ASR hears a nghìn/triệu/tỷ the transcript lacks"
    return None


def en_gate(row: dict, max_cer: float = MAX_CER) -> str | None:
    """The first English-side filter that drops a row of an English source (its `text`, the caption, and its asr_en
    part's columns): heard as another language, or its transcript and the caption far apart."""
    if row["language"] != LANGUAGES["en"]:
        return f"language {row['language'] or 'none'}"
    if round(row["cer"], 6) > max_cer:
        return f"CER {round(row['cer'], 6)} over {max_cer}"
    return None


GATES = {"vi": vi_gate, "en": en_gate}  # a source's real side's gate, by the language its clips speak


def broken(en: str, vi: str) -> bool:
    """Whether a translation holds letters of a script its English lacks: Muse, Gemini and, now and
    then, Sonnet write some mid-word (`kính畏`, `thế là спас`, `征 dụng`), and the TTS would speak them.
    Where the English has them too (`京都`), they stay."""
    return bool(NON_LATIN.search(vi)) and not NON_LATIN.search(en)


def english_normalizer() -> Callable[[str], str]:
    """Whisper large-v3's English normalizer (WHISPER_NORMALIZER), under which the check compares an English line with
    its ASR."""
    from huggingface_hub import snapshot_download
    from transformers import WhisperTokenizer

    repo, revision = WHISPER_NORMALIZER
    path = snapshot_download(repo, revision=revision, allow_patterns=["*.json", "*.txt"])
    return WhisperTokenizer.from_pretrained(path).normalize


def english_compared(norm: Callable[[str], str], line: str, asr: str) -> tuple[str, str]:
    """An English line and its ASR as the check compares them (`norm`: `english_normalizer`'s), the line unbracketed
    first: the normalizer deletes text in brackets, which scored correct readings of a parenthetical broken."""
    return norm(re.sub(r"[()\[\]{}<>]", " ", line)), norm(asr)


def normal_pace(duration_s: float, line: str) -> bool:
    """Whether a try's seconds per character of its line are within 2x of PACE either way."""
    return 0.5 * PACE <= duration_s / max(len(line), 1) <= 2 * PACE
