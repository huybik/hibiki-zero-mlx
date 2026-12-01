#!/usr/bin/env python
"""Tranche text translation on the box in vLLM, in this process, on the GPU
([tranche-translate](../../docs/agent-memory/tranche-translate.md)).

Runs `Qwen3.8-27B` (`nvidia/Qwen3.8-27B-NVFP4-QAD` on <64 GiB Blackwell GPUs, `Qwen/Qwen3.8-27B`
quantized to FP8 on >=64 GiB GPUs) for both `--direction vi-en` (`text_en`) and `--direction en-vi`
(`text_vi`).

Reads each segments shard's `id`, `doc` and `text` from local disk or the tranche repo on the Hub
(no audio), packs consecutive same-doc rows into numbered windows (default `--window 8`, terse
prompt, `window_context_rows=0`, and `--pack-independent` for `vivoice` and `vietspeech`), merges packed windows and
remaining singletons into one longest-first `TokensPrompt` batch so the GPU never drains twice, and
falls back any rejected window to single-row translation with up to `CONTEXT_ROWS` earlier doc rows
as context; `ingest push` uploads it.

All-caps transcripts (GigaSpeech 2) are lowercased on input so the model does not reply in capitals.
The first try is greedy; a reply cut at `max_tokens`, left in the source language, holding letters
of another script or brackets, or far too long is tried again sampled, up to `TRIES` times, the
later half without context rows, banning token ids that wrote another script (or echoed Vietnamese
in `vi-en`). A row failing every try keeps its translation null, and a rerun tries only null rows.
From the repo root, in `/workspace/envs/mt` (`box/envs.sh mt`):

  python -m training.tranche.translate yodas --shards 23:
  python -m training.tranche.translate yodas_en --direction en-vi --shards 0:1
"""
from __future__ import annotations

import argparse
import math
import os
import re
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from training.paths import exclusive
from training.tranche.clean import dropped
from training.tranche.filters import NON_LATIN, VI_LETTERS, broken
from training.tranche.repo import REPO, ROOT, SOURCES

# Single model for both VI->EN and EN->VI (qwen-bakeoff + q38-5090opt 2026-11-28):
# Dense 27B hybrid (48 GDN linear-attn + 16 full-attn layers, 17.21 GiB in native Blackwell NVFP4
# W4A4 + FP8 W8A8): top BLEU both ways, 99.0-100% numbered-window adherence, and TTS digit-to-word
# expansion on EN->VI (17/20 vs 0/20 on Index-Translate).
MODEL = ("Qwen/Qwen3.8-27B", "37561816e66b5b9153b1b64c10968c18c1e6f4a0")
MODEL_FP4 = ("nvidia/Qwen3.8-27B-NVFP4-QAD", "cd46ab575a5a687f0bc3e54251016fc2cc1a6aef")
DIRECTIONS = ("vi-en", "en-vi")

# Winning 5090 sweep defaults (`w8_terse`, 2026-11-28): 51.5 r/s YODAS (+65% vs K=1), 138.0 r/s
# Arch50 (+87% vs K=1, 70.26/45.48 chrF/BLEU), 46.6 r/s mixed en_speech_val (63.87/44.65).
DEFAULT_WINDOW = 8
MAX_WINDOW_CHARS = 2_400
WINDOW_CONTEXT_ROWS = 0
DEFAULT_PACK_INDEPENDENT = {"vivoice": True, "vietspeech": True}

MAX_TOKENS = 512  # hard ceiling per row; per-request caps tighten to bad()'s length gate
BANNED = 1000  # token ids a row's later tries may not emit, at most (under vLLM's 1,024 bias cap)
TRIES = 6  # greedy first, then sampled; the later half drop context rows
CONTEXT_ROWS = 2
GROUP = 12  # shards translated together to keep the 5090 batch saturated across shard tails
MAX_FAILED, MIN_ROWS = 0.01, 5_000

# 13 CUDA graph buckets vs vLLM's 51 default graphs: cuts capture 10s/0.96 GiB -> 3s/0.38 GiB,
# expanding KV+Mamba cache by +61% (217 -> 350 blocks, 5.53 -> 8.91 GiB) on a 32 GB RTX 5090.
COARSE_CUDAGRAPH_SIZES = (1, 2, 4, 8, 16, 32, 64, 96, 128, 192, 256, 320, 384, 512)

# --- Prompts -----------------------------------------------------------------------------------

PROMPT = (
    "Translate this Vietnamese speech segment into English. It may start or stop mid-sentence: translate "
    "exactly what it says, without completing, adding or dropping anything. Use normal capitalization and "
    "punctuation, Vietnamese names without diacritics, no brackets or notes. Output only the translation."
)
WINDOW_PROMPT = (
    "Translate these numbered Vietnamese speech segments into English. Each line may start or stop "
    "mid-sentence: translate exactly what each line says, without completing, adding, dropping, "
    "merging, splitting, reordering or moving words between lines. Output exactly one line "
    "`n|English` for each input line, in the same order, and nothing else. Use normal "
    "capitalization and punctuation, Vietnamese names without diacritics, no brackets or notes."
)
WINDOW_PROMPT_TERSE = (
    "Translate each numbered Vietnamese speech segment to English (`n|English`, same order, nothing else). "
    "Translate fragments verbatim; never merge, split, add, drop, or move words across lines. "
    "Normal casing/punctuation, ASCII Vietnamese names, no brackets or notes."
)
WINDOW_PROMPT_INDEP = (
    "Translate each independent numbered Vietnamese speech segment to English (`n|English`, same order, "
    "nothing else). Each line is unrelated; translate fragments verbatim without merging, splitting, "
    "adding, or dropping. Normal casing/punctuation, ASCII Vietnamese names, no brackets or notes."
)

EN_VI_PROMPT = (
    "Translate this English read-speech transcript into natural, fluent Vietnamese for a Vietnamese "
    "text-to-speech voice to read aloud. Keep proper names as they are, keep dialogue quotes and English "
    "clause order where natural Vietnamese allows, use context for names, gender and Vietnamese pronouns "
    "(anh/em, ông/bà, tôi/ta...), write numbers and symbols as Vietnamese words, use the Latin alphabet "
    "only (never Chinese characters or any other script), and write no notes, brackets or alternatives. "
    "Output only the Vietnamese translation."
)
EN_VI_WINDOW_PROMPT = (
    "Translate these numbered English read-speech lines into natural, fluent Vietnamese for a Vietnamese "
    "text-to-speech voice to read aloud. Output exactly one line `n|Vietnamese` for each input line, "
    "with the same numbers in the same order, and nothing else. Never merge, split, drop, reorder or move "
    "words between lines. Use neighbouring lines as context for names, gender and Vietnamese pronouns "
    "(anh/em, ông/bà, tôi/ta...). Keep proper names as they are, write numbers and symbols as Vietnamese "
    "words, use the Latin alphabet only (never Chinese characters or any other script), and write no "
    "notes, brackets or alternatives."
)
EN_VI_WINDOW_PROMPT_TERSE = (
    "Translate each numbered English speech line to natural spoken Vietnamese (`n|Vietnamese`, same order, "
    "nothing else). Never merge, split, drop, or move words across lines; use neighbours for pronouns. "
    "Keep names, spell out numbers/symbols in Vietnamese, Latin letters only, no brackets or notes."
)
EN_VI_WINDOW_PROMPT_INDEP = (
    "Translate each independent numbered English speech line to natural spoken Vietnamese (`n|Vietnamese`, "
    "same order, nothing else). Lines are unrelated; never merge, split, or drop. Keep names, spell out "
    "numbers/symbols in Vietnamese, Latin letters only, no brackets or notes."
)

SCHEMA = pa.schema([("id", pa.string()), ("text_en", pa.string())])
EN_VI_SCHEMA = pa.schema([("id", pa.string()), ("text_vi", pa.string())])

# Frequent Vietnamese words, each with a diacritic: two of them in a reply mean it was left (partly) in
# Vietnamese. Words that are also name syllables stay out: ASCII ones (trong, khi: "Nguyen Phu Trong"
# is right), and như, lại, từ, which a name the model leaves with its diacritics holds ("Như Xuân").
VIETNAMESE_WORDS = {"và", "của", "là", "được", "những", "các", "này", "với", "không", "có", "một", "đã", "để",
                    "thì", "người", "đến", "về", "cũng", "nhiều", "sẽ", "đó", "phải", "còn", "rằng", "bị"}
ENGLISH_WORDS = {"the", "and", "that", "have", "with", "this", "from", "they", "would", "there",
                 "their", "what", "about", "which", "when", "were", "your", "could", "should", "into"}
VIETNAMESE_LETTER = re.compile(f"[{VI_LETTERS}]", re.IGNORECASE)


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def fold(text: str) -> str:
    """Without diacritics (đ as d)."""
    text = unicodedata.normalize("NFD", text.replace("Đ", "D").replace("đ", "d"))
    return "".join(c for c in text if not unicodedata.combining(c))


# "do" (đó) and "den" (đến) are also English.
FOLDED_WORDS = {fold(w) for w in VIETNAMESE_WORDS} - {"do", "den"}
EDGES = ".,;:!?\"'()…“”‘’"


def left_in_vietnamese(en: str, folded: bool = False) -> bool:
    """Two or more of VIETNAMESE_WORDS; `folded`, two different ones written without their
    diacritics, lowercase and whole (not name syllables such as Thi, nor 've or co- in I've,
    co-founder)."""
    if folded:
        return len({w.strip(EDGES) for w in fold(en).split()} & FOLDED_WORDS) >= 2
    words = re.sub(r"[^\w\s]", " ", unicodedata.normalize("NFC", en).lower()).split()
    return sum(w in VIETNAMESE_WORDS for w in words) >= 2


def vietnamese_letters(text: str) -> bool:
    """A Vietnamese letter, precomposed or as a base letter and combining marks; or any combining
    mark."""
    return bool(VIETNAMESE_LETTER.search(unicodedata.normalize("NFC", text))) or any(
        unicodedata.combining(c) for c in text)


def left_in_english(en: str, vi: str) -> bool:
    """Whether an EN→VI reply echoed its English source instead of translating to Vietnamese."""
    if len(en) >= 15 and vi.strip().lower() == en.strip().lower():
        return True
    if not vietnamese_letters(vi) and len(vi.split()) >= 5:
        words = re.sub(r"[^\w\s]", " ", vi.lower()).split()
        if sum(w in ENGLISH_WORDS for w in words) >= 3:
            return True
    return False


def bad(src: str, tgt: str | None, context: bool, strict: bool, direction: str = "vi-en") -> bool:
    """A reply cut at max_tokens, empty, holding letters of a script its source lacks, brackets or a
    pipe, left in the source language, or far longer than its row."""
    if tgt is None or not tgt.strip() or broken(src, tgt):
        return True
    if "[" in tgt and "[" not in src:  # "[Name]", "[a specific time]": the TTS would read them
        return True
    # The window format's marker echoed into a line ("1|n|Here, ...", "2|N|..."): 1.8% of the first 1.1M yodas_en
    # rows and 0.06-0.39% of the Vietnamese sources' kept it in their text before this (2026-12-01)
    if "|" in tgt and "|" not in src:
        return True
    if direction == "en-vi":
        if len(tgt) > (2.8 * len(src) + 30 if context else 4.0 * len(src) + 50):
            return True
        return left_in_english(src, tgt)
    if len(tgt) > (2.5 * len(src) + 20 if context else 4 * len(src) + 40):
        return True
    if strict and (vietnamese_letters(tgt) or left_in_vietnamese(tgt, folded=True)):
        return True
    return left_in_vietnamese(tgt)


def row_max_tokens(src: str, context: bool, cap: int = MAX_TOKENS, *, direction: str = "vi-en") -> int:
    """Per-row token ceiling aligned with bad()'s character limit, bucketed to multiples of 32."""
    if direction == "en-vi":
        char_limit = 2.8 * len(src) + 30 if context else 4.0 * len(src) + 50
        tokens = max(64, math.ceil(char_limit / 1.6) + 24)
    else:
        char_limit = 2.5 * len(src) + 20 if context else 4 * len(src) + 40
        tokens = max(64, math.ceil(char_limit / 2.2) + 16)
    return min(cap, ((tokens + 31) // 32) * 32)


def window_max_tokens(srcs: list[str], cap: int = 1024, *, direction: str = "vi-en") -> int:
    """Token ceiling for a packed multi-segment window of rows `srcs`."""
    if direction == "en-vi":
        char_limit = sum(2.8 * len(s) + 30 for s in srcs)
        tokens = max(96, math.ceil(char_limit / 1.6) + 24 * len(srcs))
    else:
        char_limit = sum(2.5 * len(s) + 20 for s in srcs)
        tokens = max(96, math.ceil(char_limit / 2.2) + 16 * len(srcs))
    return min(cap, ((tokens + 31) // 32) * 32)


def _trim_context(context: list[str], max_chars: int) -> list[str]:
    if max_chars <= 0 or not context:
        return context
    joined = "\n".join(context)
    if len(joined) <= max_chars:
        return context
    tail = joined[-max_chars:]
    if " " in tail:
        tail = tail.split(" ", 1)[1]
    return [tail] if tail.strip() else []


def prompt(texts: list[str], docs: list[str], k: int, rows: int = CONTEXT_ROWS,
           max_context_chars: int = 0, *, direction: str = "vi-en") -> str:
    """Row k's prompt, with up to `rows` earlier rows of its doc."""
    base = EN_VI_PROMPT if direction == "en-vi" else PROMPT
    context = [texts[j] for j in range(max(0, k - rows), k) if docs[j] == docs[k]]
    context = _trim_context(context, max_context_chars)
    background = ("\n\nContext, earlier in the recording (do not translate):\n" + "\n".join(context)
                  if context else "")
    return f"{base}{background}\n\nSegment:\n{texts[k]}"


def window_prompt(
    texts: list[str],
    docs: list[str],
    indices: list[int],
    context_rows: int = WINDOW_CONTEXT_ROWS,
    max_context_chars: int = 0,
    *,
    direction: str = "vi-en",
    terse: bool = True,
    independent: bool = False,
) -> str:
    """Multi-segment prompt for `indices` (consecutive doc rows or unrelated singletons)."""
    if independent:
        base = EN_VI_WINDOW_PROMPT_INDEP if direction == "en-vi" else WINDOW_PROMPT_INDEP
        background = ""
    else:
        if direction == "en-vi":
            base = EN_VI_WINDOW_PROMPT_TERSE if terse else EN_VI_WINDOW_PROMPT
        else:
            base = WINDOW_PROMPT_TERSE if terse else WINDOW_PROMPT
        first = indices[0]
        context = [texts[j] for j in range(max(0, first - context_rows), first) if docs[j] == docs[first]]
        context = _trim_context(context, max_context_chars)
        background = ("\n\nContext, earlier in the recording (do not translate):\n" + "\n".join(context)
                      if context else "")
    numbered = "\n".join(f"{i}|{texts[idx]}" for i, idx in enumerate(indices, 1))
    return f"{base}{background}\n\nSegments:\n{numbered}"


def parse_window(text: str, n: int) -> list[str] | None:
    """Parse a numbered `n|translation` multi-segment reply; returns None unless all 1..n match."""
    lines = [line for line in text.strip().split("\n") if line.strip()]
    if len(lines) != n:
        return None
    out: list[str] = []
    for i, line in enumerate(lines, 1):
        number, sep, val = line.partition("|")
        if not sep or number.strip() != str(i) or not val.strip():
            return None
        out.append(val.strip())
    return out


def pack_windows(
    todo: list[tuple[int, int]],
    docs_by_shard: list[list[str]],
    texts_by_shard: list[list[str]],
    again: list[bool],
    window: int,
    max_chars: int = MAX_WINDOW_CHARS,
    *,
    pack_independent: bool = False,
) -> tuple[list[list[int]], list[list[int]], list[int]]:
    """Group fresh `todo` rows into `(doc_windows, indep_windows, singles)` (each entry is a
    position in `todo`):
    - `doc_windows`: consecutive same-shard same-doc rows (2..`window`, <= `max_chars`, no newlines).
    - `indep_windows`: when `pack_independent=True`, remaining fresh singletons sorted by length and
      packed into independent numbered windows (for single-row-doc corpora like `vivoice`)."""
    if window <= 1:
        return [], [], list(range(len(todo)))
    doc_windows: list[list[int]] = []
    singles: list[int] = []
    cur: list[int] = []
    cur_chars = 0

    def flush() -> None:
        nonlocal cur, cur_chars
        if len(cur) >= 2:
            doc_windows.append(cur)
        else:
            singles.extend(cur)
        cur, cur_chars = [], 0

    for pos, (s, k) in enumerate(todo):
        text = texts_by_shard[s][k]
        if again[pos] or "\n" in text:
            flush()
            singles.append(pos)
            continue
        text_len = len(text)
        if cur:
            prev_s, prev_k = todo[cur[-1]]
            same_run = (s == prev_s and k == prev_k + 1
                        and docs_by_shard[s][k] == docs_by_shard[prev_s][prev_k])
            if not same_run or len(cur) >= window or cur_chars + text_len > max_chars:
                flush()
        cur.append(pos)
        cur_chars += text_len
    flush()

    if not pack_independent:
        return doc_windows, [], singles

    eligible_singles = sorted(
        (pos for pos in singles if not again[pos] and "\n" not in texts_by_shard[todo[pos][0]][todo[pos][1]]),
        key=lambda pos: (-len(texts_by_shard[todo[pos][0]][todo[pos][1]]), pos),
    )
    indep_windows: list[list[int]] = []
    packed_set: set[int] = set()
    cur, cur_chars = [], 0
    for pos in eligible_singles:
        tlen = len(texts_by_shard[todo[pos][0]][todo[pos][1]])
        if cur and (len(cur) >= window or cur_chars + tlen > max_chars):
            if len(cur) >= 2:
                indep_windows.append(cur)
                packed_set.update(cur)
            cur, cur_chars = [], 0
        cur.append(pos)
        cur_chars += tlen
    if len(cur) >= 2:
        indep_windows.append(cur)
        packed_set.update(cur)
    leftover_singles = [pos for pos in singles if pos not in packed_set]
    return doc_windows, indep_windows, leftover_singles


def _supported_engine_args() -> set[str]:
    try:
        from dataclasses import fields
        from vllm.engine.arg_utils import EngineArgs

        return {f.name for f in fields(EngineArgs)}
    except Exception:
        return set()


def engine(
    gpu_memory: float | None = None,
    *,
    model: str | None = None,
    quantization: str | None = None,
    max_model_len: int = 2048,
    max_num_seqs: int | None = None,
    max_num_batched_tokens: int | None = None,
    kv_cache_dtype: str | None = None,
    mamba_ssm_cache_dtype: str | None = None,
    coarse_cudagraph: bool | None = None,
    async_scheduling: bool = True,
):
    """Build the in-process vLLM engine for `Qwen3.8-27B`.

    On <64 GiB Blackwell GPUs (RTX 5090, 32 GB), loads `nvidia/Qwen3.8-27B-NVFP4-QAD` (17.21 GiB,
    307 NVFP4 W4A4 + 94 FP8 W8A8 layers) with `gpu_memory_utilization=0.97`, `max_num_seqs=384`
    (with automatic step-down if Mamba blocks are tighter), `max_num_batched_tokens=6144`,
    `mamba_ssm_cache_dtype="bfloat16"`, `kv_cache_dtype="fp8"`, and 13 coarse CUDA graph capture
    sizes (reclaiming ~1.6 GiB into 350 KV+Mamba blocks = 8.91 GiB, +61% over default), and its FP8 layers
    on vLLM's CUTLASS kernel (+2–3% over FlashInfer's).
    Prefix caching stays off: hybrid 832-token blocks never hit a short instruction prefix.
    """
    # Force single-threaded OpenMP inside EngineCore so Torch does not spin-wait across host cores.
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ.setdefault("VLLM_HAS_FLASHINFER_CUBIN", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")

    from huggingface_hub import snapshot_download
    from vllm import LLM
    from vllm.platforms import current_platform

    fp4 = current_platform.get_device_total_memory() < 64 * 2**30
    if model is None:
        repo, revision = MODEL_FP4 if fp4 else MODEL
        model_path = snapshot_download(repo, revision=revision)
        quant = quantization if quantization is not None else (None if fp4 else "fp8")
    else:
        model_path = model if Path(model).exists() else snapshot_download(model)
        quant = quantization

    supported = _supported_engine_args()
    gpu_memory = gpu_memory or (0.97 if fp4 else 0.90)
    batched_tokens = max_num_batched_tokens or (6144 if fp4 else 16384)
    kv_cache = kv_cache_dtype or ("fp8" if fp4 else "auto")
    ssm_cache = mamba_ssm_cache_dtype or ("bfloat16" if fp4 else "auto")
    use_coarse_cg = fp4 if coarse_cudagraph is None else coarse_cudagraph

    default_seqs = 384 if fp4 else 512
    seq_candidates = [max_num_seqs] if max_num_seqs else [s for s in (default_seqs, 320, 256, 192) if s <= default_seqs]

    last_err: Exception | None = None
    for seqs in seq_candidates:
        kwargs: dict[str, object] = {
            "model": model_path,
            "quantization": quant,
            "gpu_memory_utilization": gpu_memory,
            "max_model_len": max_model_len,
            "max_num_seqs": seqs,
            "max_num_batched_tokens": batched_tokens,
            "enable_prefix_caching": False,
        }
        if "disable_log_stats" in supported:
            kwargs["disable_log_stats"] = True
        if "language_model_only" in supported:
            kwargs["language_model_only"] = True
        else:
            kwargs["limit_mm_per_prompt"] = {"image": 0, "video": 0}
        if kv_cache != "auto" and "kv_cache_dtype" in supported:
            kwargs["kv_cache_dtype"] = kv_cache
        if ssm_cache != "auto" and "mamba_ssm_cache_dtype" in supported:
            kwargs["mamba_ssm_cache_dtype"] = ssm_cache
        if async_scheduling and "async_scheduling" in supported:
            kwargs["async_scheduling"] = True
        if use_coarse_cg and "compilation_config" in supported:
            sizes = [s for s in COARSE_CUDAGRAPH_SIZES if s <= seqs]
            if seqs not in sizes:
                sizes.append(seqs)
            kwargs["compilation_config"] = {"cudagraph_capture_sizes": sizes}
        if fp4:
            kwargs["kernel_config"] = {"linear_backend_per_quant": {"fp8_w8a8": "cutlass"}}
        try:
            return LLM(**kwargs)
        except Exception as exc:
            last_err = exc
            if len(seq_candidates) == 1 or "Mamba cache blocks" not in str(exc):
                raise
            log(f"engine: max_num_seqs={seqs} exceeded Mamba cache blocks, stepping down")
    raise RuntimeError(f"vLLM failed to start: {last_err}")


def _generate(llm, tokenizer, contents: list[str], params: list) -> list:
    """Pre-render non-thinking chat template and run the parallel Rust batch tokenizer into
    `TokensPrompt` (falling back to `llm.chat` if unavailable)."""
    if hasattr(llm, "generate") and hasattr(tokenizer, "apply_chat_template") and callable(tokenizer):
        try:
            from vllm.inputs import TokensPrompt

            rendered = [
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": content}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                for content in contents
            ]
            token_ids = tokenizer(rendered, add_special_tokens=False)["input_ids"]
            return llm.generate([TokensPrompt(prompt_token_ids=ids) for ids in token_ids], params, use_tqdm=False)
        except Exception:
            pass
    return llm.chat([[{"role": "user", "content": content}] for content in contents],
                    params, use_tqdm=False, chat_template_kwargs={"enable_thinking": False})


def _ban_tokens(tokenizer, src_text: str, reply, strict: bool,
                banned: dict[int, dict[int, None]], k: int, *,
                direction: str = "vi-en") -> None:
    own = set(NON_LATIN.findall(src_text))
    foreign = bool(set(NON_LATIN.findall(reply.text)) - own)
    echoed = direction == "vi-en" and (left_in_vietnamese(reply.text) or (strict and vietnamese_letters(reply.text)))
    if foreign or echoed:
        for t in reply.token_ids:
            piece = tokenizer.decode([t])
            if (foreign and ("\ufffd" in piece or set(NON_LATIN.findall(piece)) - own)
                    or echoed and vietnamese_letters(piece)):
                banned.setdefault(k, {}).pop(t, None)
                banned[k][t] = None


def translate(
    llm,
    src: list[str],
    prompts: list[str],
    bare: list[str],
    again: list[bool],
    *,
    direction: str = "vi-en",
    windows: list[list[int]] | None = None,
    window_prompts: list[str] | None = None,
    window_has_context: list[bool] | None = None,
    max_model_len: int = 2048,
) -> tuple[list[str | None], list[str]]:
    """-> each row's translation (None where it fails every try) and its last reply.

    When `windows` is provided, merges packed windows AND any unpacked fresh singleton rows into ONE
    longest-first greedy generate call (eliminating the double GPU ramp/drain on mixed datasets).
    Accepted windows fill `out`; rejected windows fall back to greedy single-row attempt 0 while
    failed singletons from the merged pass move straight to sampled retries with token bans."""
    from vllm import SamplingParams

    tokenizer = llm.get_tokenizer()
    out: list[str | None] = [None] * len(src)
    last = [""] * len(src)
    banned: dict[int, dict[int, None]] = {}
    greedy_cache: dict[int, SamplingParams] = {}

    def greedy_for(limit: int) -> SamplingParams:
        if limit not in greedy_cache:
            greedy_cache[limit] = SamplingParams(max_tokens=limit, temperature=0)
        return greedy_cache[limit]

    # Merged Pass 0: packed windows + unpacked fresh singletons in one generate call.
    singleton_tried: set[int] = set()
    if windows and window_prompts:
        w_cap = max(MAX_TOKENS, max_model_len // 2)
        w_ctx = window_has_context if window_has_context is not None else [True] * len(windows)
        in_window = {k for w in windows for k in w}
        fresh_singles = [k for k in range(len(src)) if k not in in_window and not again[k]]

        jobs: list[tuple] = []
        for w, wp, has_ctx in zip(windows, window_prompts, w_ctx, strict=True):
            cap = window_max_tokens([src[k] for k in w], cap=w_cap, direction=direction)
            jobs.append(("win", w, wp, cap, has_ctx))

        dedup: dict[tuple[str, int, bool], list[int]] = {}
        for k in fresh_singles:
            has_ctx = prompts[k] != bare[k]
            cap = row_max_tokens(src[k], context=has_ctx, direction=direction)
            dedup.setdefault((prompts[k], cap, has_ctx), []).append(k)
        for (content, cap, has_ctx), members in dedup.items():
            jobs.append(("row", members, content, cap, has_ctx))

        jobs.sort(key=lambda j: -len(j[2]))
        outputs = _generate(llm, tokenizer, [j[2] for j in jobs], [greedy_for(j[3]) for j in jobs])
        accepted_w, accepted_rows = 0, 0
        for job, output in zip(jobs, outputs, strict=True):
            reply = output.outputs[0]
            if job[0] == "win":
                rows, has_ctx = job[1], job[4]
                parsed = parse_window(reply.text, len(rows)) if reply.finish_reason == "stop" else None
                if parsed is not None and all(
                    not bad(src[k], text, context=has_ctx, strict=False, direction=direction)
                    for k, text in zip(rows, parsed, strict=True)
                ):
                    accepted_w += 1
                    accepted_rows += len(rows)
                    for k, text in zip(rows, parsed, strict=True):
                        out[k] = text
                        last[k] = text
            else:
                members, has_ctx = job[1], job[4]
                text = reply.text.strip() if reply.finish_reason == "stop" else None
                for k in members:
                    singleton_tried.add(k)
                    last[k] = reply.text
                    if not bad(src[k], text, context=has_ctx, strict=False, direction=direction):
                        out[k] = text
                    else:
                        _ban_tokens(tokenizer, src[k], reply, False, banned, k, direction=direction)
        packed_total = sum(len(w) for w in windows)
        log(f"windows: {accepted_w}/{len(windows)} accepted ({accepted_rows}/{packed_total} rows, "
            f"{100 * accepted_rows / max(packed_total, 1):.1f}%); "
            f"{packed_total - accepted_rows} fallback to single-row")

    # Single-row passes (attempt 0 covers W=1 runs and rows from rejected windows).
    todo = [k for k in range(len(src)) if out[k] is None]
    for attempt in range(TRIES):
        if not todo:
            break
        sampling = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "seed": int.from_bytes(os.urandom(4))}
        sampled_cache: dict[int, SamplingParams] = {}

        def sampled_for(limit: int) -> SamplingParams:
            if limit not in sampled_cache:
                sampled_cache[limit] = SamplingParams(max_tokens=limit, **sampling)
            return sampled_cache[limit]

        is_greedy = {k: (attempt == 0 and not again[k] and k not in singleton_tried) for k in todo}
        plain = {k: again[k] or attempt >= TRIES // 2 for k in todo}
        content_of = {k: bare[k] if plain[k] else prompts[k] for k in todo}
        has_ctx = {k: not plain[k] and prompts[k] != bare[k] for k in todo}
        cap_of = {k: row_max_tokens(src[k], context=has_ctx[k], direction=direction) for k in todo}

        ordered = sorted(todo, key=lambda k: (-len(content_of[k]), k))
        rep_order: list[int] = []
        groups_by_key: dict[tuple[str, int, bool], list[int]] = {}
        for k in ordered:
            if is_greedy[k]:
                key = (content_of[k], cap_of[k], has_ctx[k])
                if key not in groups_by_key:
                    groups_by_key[key] = [k]
                    rep_order.append(k)
                else:
                    groups_by_key[key].append(k)
            else:
                rep_order.append(k)

        params = [
            greedy_for(cap_of[k]) if is_greedy[k] else
            SamplingParams(max_tokens=cap_of[k], **sampling,
                           logit_bias={t: -100 for t in list(banned[k])[-BANNED:]})
            if k in banned else sampled_for(cap_of[k])
            for k in rep_order
        ]
        outputs = _generate(llm, tokenizer, [content_of[k] for k in rep_order], params)
        for rep_k, output in zip(rep_order, outputs, strict=True):
            reply = output.outputs[0]
            members = (groups_by_key[(content_of[rep_k], cap_of[rep_k], has_ctx[rep_k])]
                       if is_greedy[rep_k] else [rep_k])
            text = reply.text.strip() if reply.finish_reason == "stop" else None
            for k in members:
                last[k] = reply.text
                strict = k in banned or again[k]
                if not bad(src[k], text, context=has_ctx[k], strict=strict, direction=direction):
                    out[k] = text
                    continue
                _ban_tokens(tokenizer, src[k], reply, strict, banned, k, direction=direction)
        failing = [k for k in todo if out[k] is None]
        if len(todo) > MIN_ROWS and len(failing) > len(todo) / 2:
            raise SystemExit(f"{len(failing):,} of {len(todo):,} rows failed try {attempt + 1}, a systematic "
                             f"failure: stopping; e.g. {last[failing[0]][:300]!r}")
        todo = failing
    return out, last


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", choices=sorted(SOURCES))
    parser.add_argument("--direction", choices=DIRECTIONS, default="vi-en",
                        help="translation direction (default vi-en -> text_en; en-vi -> text_vi; both on Qwen3.8-27B)")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--shards", type=lambda s: slice(*(int(n) if n else None for n in s.split(":"))),
                        default=slice(None), help="a slice of the source's segments shards, e.g. 0:1")
    parser.add_argument("--gpu-memory", type=float,
                        help="the engine's share of the GPU, with voice and the ASR server stopped "
                             "(default 0.90, 5090/FP4 0.97)")
    parser.add_argument("--group", type=int, default=GROUP,
                        help=f"shards translated together per batch (default {GROUP})")
    parser.add_argument("--window", type=int, default=DEFAULT_WINDOW,
                        help=f"rows packed per numbered prompt (default {DEFAULT_WINDOW}; 1 disables window packing)")
    parser.add_argument("--max-window-chars", type=int, default=MAX_WINDOW_CHARS,
                        help=f"cap source characters per packed window (default {MAX_WINDOW_CHARS})")
    parser.add_argument("--context-rows", type=int, default=CONTEXT_ROWS,
                        help=f"earlier doc rows as context for single-row prompts (default {CONTEXT_ROWS})")
    parser.add_argument("--window-context-rows", type=int, default=WINDOW_CONTEXT_ROWS,
                        help=f"earlier doc rows as carry-over context for packed windows (default {WINDOW_CONTEXT_ROWS})")
    parser.add_argument("--max-context-chars", type=int, default=0,
                        help="cap context length to trailing N chars (0 = unlimited)")
    parser.add_argument("--terse-prompt", action=argparse.BooleanOptionalAction, default=True,
                        help="use terse window instruction (default True: +2.3-6.3%% faster and higher chrF/BLEU)")
    parser.add_argument("--pack-independent", action=argparse.BooleanOptionalAction, default=None,
                        help="pack unrelated singletons into numbered windows (default True for vivoice and vietspeech)")
    parser.add_argument("--model", type=str,
                        help="override HF repo or local checkpoint path (default Qwen3.8-27B NVFP4/FP8)")
    parser.add_argument("--quantization", type=str,
                        help="override vLLM quantization (default: None for NVFP4, 'fp8' for BF16 base)")
    parser.add_argument("--max-model-len", type=int, default=None,
                        help="vLLM max_model_len (default 2048 for windows, 1024 for single-row)")
    parser.add_argument("--max-num-seqs", type=int,
                        help="vLLM max_num_seqs (default 384 on 5090 with automatic step-down, 512 on >=64 GiB)")
    parser.add_argument("--max-num-batched-tokens", type=int, default=None,
                        help="vLLM max_num_batched_tokens (default 6144 on 5090, 16384 on >=64 GiB)")
    parser.add_argument("--kv-cache-dtype", choices=("auto", "fp8", "fp8_e4m3", "fp8_e5m2"),
                        help="vLLM full-attention KV cache dtype (default fp8 on 5090, auto on >=64 GiB)")
    parser.add_argument("--mamba-ssm-cache-dtype", choices=("auto", "float32", "bfloat16", "float16"),
                        help="vLLM Gated DeltaNet SSM state cache dtype (default bfloat16 on 5090, auto on >=64 GiB)")
    parser.add_argument("--coarse-cudagraph", action=argparse.BooleanOptionalAction, default=None,
                        help="capture 13 coarse CUDA graph sizes instead of 51 (default True on 5090)")
    parser.add_argument("--no-async-scheduling", action="store_true",
                        help="disable vLLM V1 async CPU-GPU scheduling overlap")
    args = parser.parse_args()
    if (spoken := SOURCES[args.source].lang) != args.direction.split("-")[0]:
        raise SystemExit(f"{args.source} speaks {spoken}: translate it with --direction {spoken}-"
                         f"{'vi' if spoken == 'en' else 'en'}")

    from huggingface_hub import HfApi, HfFileSystem

    max_model_len = args.max_model_len or (2048 if args.window > 1 else 1024)
    pack_indep = DEFAULT_PACK_INDEPENDENT.get(args.source, False) if args.pack_independent is None else args.pack_independent
    col, schema = ("text_vi", EN_VI_SCHEMA) if args.direction == "en-vi" else ("text_en", SCHEMA)
    repo = REPO
    sha = HfApi().dataset_info(repo).sha
    fs = HfFileSystem()
    shards = sorted(fs.glob(f"datasets/{repo}@{sha}/{args.source}/segments/*.parquet"),
                    key=lambda f: [int(n) for n in re.findall(r"\d+", Path(f).name)])[args.shards]
    if not shards:
        raise SystemExit(f"no {args.source} segments in {repo}")
    out = args.root / args.source / col
    out.mkdir(parents=True, exist_ok=True)
    lock_file = exclusive(out / "translate.lock", f"another translate run is writing {out}")  # noqa: F841
    log(f"{args.source} ({args.direction}): {len(shards)} shards, Qwen3.8-27B, "
        f"window={args.window}, pack_indep={pack_indep}, group={args.group}, {repo}@{sha[:7]} -> {out}")

    def read(path: str) -> tuple[str, list[str], list[str], list[str], list[str | None], dict[str, str]]:
        """A shard's name, ids, docs, texts (all-capital ones lowercased), existing translations and the rows the
        cleaning drops (`clean.dropped`), which stay untranslated."""
        name = Path(path).name
        local_seg = args.root / args.source / "segments" / name
        if local_seg.exists():
            t = pq.ParquetFile(local_seg).read(columns=["id", "doc", "text"])
        else:
            with fs.open(path, "rb", cache_type="none") as fh:  # only these columns' chunks, not the audio
                t = pq.ParquetFile(fh).read(columns=["id", "doc", "text"])
        ids, docs, texts = (t.column(c).to_pylist() for c in ("id", "doc", "text"))
        existing = [None] * len(ids)
        if (out / name).exists():
            t = pq.read_table(out / name)
            if t.column("id").to_pylist() != ids:
                raise SystemExit(f"{out / name} holds other rows than its segments shard")
            existing = t.column(col).to_pylist()
        return (name, ids, docs, [text.lower() if text.isupper() else text for text in texts], existing,
                dropped(args.root, args.source, name))

    llm, tried, failed, start = None, 0, 0, time.time()
    group_size = max(1, args.group)
    with ThreadPoolExecutor(min(group_size, 8)) as readers:
        groups = [shards[i:i + group_size] for i in range(0, len(shards), group_size)]
        pending = readers.map(read, groups[0])
        for g, group in enumerate(groups):
            loaded = list(pending)
            todo = [(s, k) for s, (_, ids, _, _, existing, drop) in enumerate(loaded)
                    for k, val in enumerate(existing) if val is None and ids[k] not in drop]
            if todo and llm is None:
                llm = engine(
                    args.gpu_memory,
                    model=args.model,
                    quantization=args.quantization,
                    max_model_len=max_model_len,
                    max_num_seqs=args.max_num_seqs,
                    max_num_batched_tokens=args.max_num_batched_tokens,
                    kv_cache_dtype=args.kv_cache_dtype,
                    mamba_ssm_cache_dtype=args.mamba_ssm_cache_dtype,
                    coarse_cudagraph=args.coarse_cudagraph,
                    async_scheduling=not args.no_async_scheduling,
                )
                start = time.time()
            if g + 1 < len(groups):
                pending = readers.map(read, groups[g + 1])
            if not todo:
                log(f"{', '.join(shard[0] for shard in loaded)}: complete")
                continue
            again = [(out / loaded[s][0]).exists() for s, _ in todo]
            doc_wins, indep_wins, _ = pack_windows(
                todo, [shard[2] for shard in loaded], [shard[3] for shard in loaded], again,
                args.window, max_chars=args.max_window_chars, pack_independent=pack_indep,
            )
            todo_texts = [loaded[s][3][k] for s, k in todo]
            all_wins = doc_wins + indep_wins
            w_prompts = [
                window_prompt(
                    loaded[todo[w[0]][0]][3],
                    loaded[todo[w[0]][0]][2],
                    [todo[pos][1] for pos in w],
                    context_rows=args.window_context_rows,
                    max_context_chars=args.max_context_chars,
                    direction=args.direction,
                    terse=args.terse_prompt,
                    independent=False,
                )
                for w in doc_wins
            ] + [
                window_prompt(
                    todo_texts,
                    [],
                    w,
                    context_rows=0,
                    direction=args.direction,
                    terse=args.terse_prompt,
                    independent=True,
                )
                for w in indep_wins
            ]
            w_has_ctx = [True] * len(doc_wins) + [False] * len(indep_wins)
            translated, last = translate(
                llm,
                todo_texts,
                [prompt(loaded[s][3], loaded[s][2], k, rows=args.context_rows,
                        max_context_chars=args.max_context_chars, direction=args.direction) for s, k in todo],
                [prompt(loaded[s][3], loaded[s][2], k, rows=0, direction=args.direction) for s, k in todo],
                again,
                direction=args.direction,
                windows=all_wins,
                window_prompts=w_prompts,
                window_has_context=w_has_ctx,
                max_model_len=max_model_len,
            )
            for (s, k), text in zip(todo, translated, strict=True):
                loaded[s][4][k] = text
            for name, ids, _, _, existing, _ in loaded:
                part = out / f"{name}.part"
                pq.write_table(pa.Table.from_pydict({"id": ids, col: existing}, schema=schema), part)
                os.replace(part, out / name)
            for (s, k), text, reply in zip(todo, translated, last, strict=True):
                if text is None:
                    log(f"failed every try: {loaded[s][1][k]} {loaded[s][3][k][:120]!r} -> {reply[:200]!r}")
            tried += len(todo)
            failed += sum(text is None for text in translated)
            minutes = max((time.time() - start) / 60, 1e-6)
            log(f"{', '.join(shard[0] for shard in loaded)}: {len(todo)} rows translated, "
                f"{sum(text is None for text in translated)} failed; {min((g + 1) * group_size, len(shards))}/{len(shards)} "
                f"shards, {tried / 60 / minutes:.0f} rows/s, {minutes:.1f} min")
            if tried > MIN_ROWS and failed > MAX_FAILED * tried:
                raise SystemExit(f"{failed:,} of {tried:,} rows failed every try, a systematic failure: stopping")
    log(f"{args.source} ({args.direction}): done; {failed} rows without a translation")


if __name__ == "__main__":
    main()
