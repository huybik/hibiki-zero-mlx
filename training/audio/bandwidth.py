"""A clip's audio bandwidth as Mimi hears it: HiFiTTS-2's estimate, the highest frequency whose
Welch power is within 50 dB of the spectrum's peak, taken after the clip is resampled to Mimi's
24 kHz (soxr, as every cache build does), so nothing past Mimi's 12 kHz counts. The English corpus
was filtered by the same estimate at its files' own rates (en-speech-corpus.md#quality-filters).
On a viVoice shard (742 rows) the two put every recording and 99.6% of the VoxCPM2 English on the
same side of 10.5 kHz; this one reads at most ~11.5 kHz, where soxr's anti-alias filter rolls off
under 24 kHz's Nyquist. Vectorized over strided Hann frames with scipy.fft.rfft (~3-4x faster than
scipy.signal.welch with 0 Hz max difference on real 24/48 kHz speech)."""
from __future__ import annotations

import functools

import numpy as np
import scipy.fft
import soxr
from scipy.signal.windows import hann

RATE = 24_000  # Mimi's
SEGMENT = 2048  # Welch's segment: 85 ms, as HiFiTTS-2's 4096 at 48 kHz


@functools.cache
def _hann(n: int) -> np.ndarray:
    """Periodic Hann window matching scipy.signal.welch's default."""
    return hann(n, sym=False).astype(np.float32)


def bandwidth_hz(pcm: np.ndarray, rate: int) -> int:
    """Mono float audio's bandwidth in Hz, up to 12,000 (0 for silence)."""
    x = soxr.resample(pcm, rate, RATE).astype(np.float32, copy=False) if rate != RATE else np.asarray(pcm, np.float32)
    n = min(SEGMENT, len(x))
    if n == 0:
        return 0
    step = max(1, n // 2)
    frames = np.lib.stride_tricks.sliding_window_view(x, n)[::step]
    frames = (frames - frames.mean(axis=1, keepdims=True)) * _hann(n)
    power = (np.abs(scipy.fft.rfft(frames, axis=1)) ** 2).mean(axis=0)
    peak = float(power.max())
    if not peak > 0:
        return 0
    return int(int(np.flatnonzero(power >= peak * 1e-5)[-1]) * RATE / n)
