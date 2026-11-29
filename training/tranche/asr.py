"""The client of the Qwen3-ASR server (`restart.sh asr`: `qwen-asr-serve` on :8100) and the error a transcript is
scored by ([real-vi-tranche](../../docs/agent-memory/real-vi-tranche.md#filters)): YODAS's ingest hears its rows
with the language detected (yodas.py), voice.py its tries with the language forced.
"""
from __future__ import annotations

import io
import itertools
import math
import threading
import time

import numpy as np

URL = "http://localhost:8100/v1/audio/transcriptions"
RATE = 16_000  # the rate the server hears
TIMEOUT_S = 60  # a request takes well under a second
# A looping transcript comes back cut (and scores broken) instead of running on: a 16 s row needs ~160 tokens, and
# 256, not 512, heard 11% more rows/s with 96.7% of 3,000 transcripts identical, the rest loops and noise read as
# Chinese, as variable as batching alone makes them (98.2-98.6%; tranche-yodas.md#for-a-box-that-only-ingests).
MAX_TOKENS = 256
# Connections a pool: httpcore scans a pool's connections on every request, so one pool of 512 cost the client
# 7.1 ms of CPU a row and capped a GIL-bound process near 150 rows/s; 16 pools of 32 cost 2.1 ms (5090 box, 2026-11-29).
POOL = 32


def wav_16k(pcm: np.ndarray, rate: int) -> bytes:
    """Mono PCM at `rate` -> the 16-bit 16 kHz WAV the server hears, resampled by soxr (~3x scipy's
    resample_poly's speed)."""
    import soundfile as sf
    import soxr

    buf = io.BytesIO()
    sf.write(buf, soxr.resample(pcm, rate, RATE), RATE, subtype="PCM_16", format="WAV")
    return buf.getvalue()


def parse(raw: str) -> tuple[str, str]:
    """An unforced reply -> (language, transcript). The model writes `language <Name><asr_text><text>`,
    and `language None` for audio with no speech; a reply without the header is all
    transcript, its language unknown (""), as qwen_asr's own parser reads it. Clips over 30 s,
    which the server would split and join headers into, do not occur (rows are under 22.4 s)."""
    head, tag, text = raw.partition("<asr_text>")
    if not tag or not head.startswith("language "):
        return "", raw.strip()
    language = head.removeprefix("language ").strip()
    return ("", "") if language == "None" else (language, text.strip())


class Client:
    """HTTP pools of POOL connections to the server at `url`, `connections` requests at once. A request that fails to connect or
    send (`httpx.TransportError`) is sent again after `pause_s`, `tries` times in all; an HTTP error raises at once."""

    def __init__(self, url: str, connections: int, tries: int, pause_s: float) -> None:
        import httpx

        self.url, self.tries, self.pause_s = url, tries, pause_s
        self.pools = [httpx.Client(timeout=TIMEOUT_S, limits=httpx.Limits(max_connections=min(connections, POOL)))
                      for _ in range(math.ceil(connections / POOL))]
        self.local, self.threads = threading.local(), itertools.count()

    def http(self):
        """The calling thread's pool: threads take the pools in turn."""
        if not hasattr(self.local, "http"):
            self.local.http = self.pools[next(self.threads) % len(self.pools)]
        return self.local.http

    def hear(self, wav: bytes, language: str | None = None) -> tuple[str, str]:
        """A clip's WAV (`wav_16k`) -> (language, transcript): forced to `language`, the reply as the server gives
        it; without, the language the model detected (`parse`)."""
        import httpx

        data = {"model": "asr"}
        if language:
            data |= {"language": language, "to_language": language}
        data["max_completion_tokens"] = MAX_TOKENS
        for attempt in range(self.tries):
            try:
                reply = self.http().post(self.url, files={"file": ("a.wav", wav, "audio/wav")}, data=data)
                break
            except httpx.TransportError:
                if attempt == self.tries - 1:
                    raise
                if self.pause_s:
                    time.sleep(self.pause_s)
        reply.raise_for_status()
        raw = reply.json()["text"]
        return (language, raw) if language else parse(raw)


def cer(text: str, asr: str, lang: str = "vi") -> float:
    """A transcript's character error rate against its text, both as `filters.spoken` writes them (numbers as
    words of `lang`); against no text, 1 for any transcript and 0 for none."""
    import jiwer

    from training.tranche.filters import spoken

    ref, hyp = " ".join(spoken(text, lang)), " ".join(spoken(asr, lang))
    return jiwer.cer(ref, hyp) if ref else float(bool(hyp))


def cer_within(text: str, asr: str, lang: str = "vi") -> float:
    """A transcript's character errors against the stretch of its text it matches best, over the longer of the
    transcript and the text's core, both as `filters.spoken` writes them. The text is `lead<TAB>core<TAB>tail`
    (`yodas2.caption_between`): a caption reaching past its clip (YODAS2's, timed by cue) whose lead and tail are
    free to skip, its core not. 1 for no transcript."""
    from training.tranche.filters import spoken

    lead, core, tail = (" ".join(spoken(part, lang)) for part in text.split("\t"))
    hyp = " ".join(spoken(asr, lang))
    if not hyp:
        return 1.0
    ref = f"{lead} {core} {tail}"
    begin, end = len(lead) + 1, len(lead) + 1 + len(core)  # the core's letters: ref[begin:end]
    r = np.frombuffer(ref.encode("utf-32-le"), dtype=np.uint32)
    j = np.arange(len(r) + 1)
    d = np.maximum(0, j - begin).astype(np.float64)  # the transcript may start anywhere in the lead
    for i, c in enumerate(np.frombuffer(hyp.encode("utf-32-le"), dtype=np.uint32), 1):
        t = np.empty_like(d)
        t[0] = i
        t[1:] = np.minimum(d[1:] + 1, d[:-1] + (r != c))  # an extra transcript letter, or one matched or substituted
        d = j + np.minimum.accumulate(t - j)  # then letters of the text skipped, one each
    return float((d + np.maximum(0, end - j)).min()) / max(len(hyp), len(core))  # and end anywhere in the tail
