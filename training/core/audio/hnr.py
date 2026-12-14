"""A clip's harmonics-to-noise ratio (`hnr_db`), the voice scores' and the curation's clarity measure
(training/core/scoring/voice_scores.py, curate.py's target clarity gate), and the clearest stretch of a clip by it
(`clearest`), which the box's voicer clones a speaker from (training/tranche/vieneu/engine.py). NumPy and SciPy only,
so the voicer's environment runs it."""
from __future__ import annotations

import math

import numpy as np
import scipy.fft

RATE = 16_000
# 40 ms Hann windows (N=640) at 16 kHz, 10 ms hop (160), autocorrelation lags 40..266 (400..60 Hz). 640 + 266 = 906 <=
# 1024, so a power-of-two 1024-point FFT gives the exact linear autocorrelation for all needed lags (~25% faster than
# 1280, max diff 8e-6 dB).
N = 640
HOP = 160
FFT = 1024
LO, HI = RATE // 400, RATE // 60
WIN = np.hanning(N).astype(np.float32)
WAC = (np.fft.irfft(np.abs(np.fft.rfft(WIN, FFT)) ** 2, FFT)[:HI + 1] / float(np.sum(WIN ** 2))).astype(np.float32)
LOUD = 0.0025  # frames within 26 dB of the loudest count


def frames(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """16 kHz audio's 40 ms frames every 10 ms (a view) and their energies."""
    f = np.lib.stride_tricks.sliding_window_view(np.asarray(x, np.float32), N)[::HOP]
    return f, np.einsum("ij,ij->i", f, f)


def peaks(f: np.ndarray) -> np.ndarray:
    """Each frame's normalized autocorrelation peak r between the lags of 400 and 60 Hz, clipped to 0 .. 0.999."""
    f = (f - f.mean(1, keepdims=True)) * WIN
    ac = scipy.fft.irfft(np.abs(scipy.fft.rfft(f, FFT)) ** 2, FFT)[:, : HI + 1]
    ac /= np.maximum(ac[:, :1], 1e-12)
    ac /= WAC
    return np.clip(ac[:, LO:HI].max(axis=1), 0, 0.999)


def ratio_db(m: float) -> float:
    """The mean peak m as 10 log10(m / (1 - m))."""
    return 10 * math.log10(max(m, 1e-6) / (1 - m))


def hnr_db(x: np.ndarray) -> float:
    """Harmonics-to-noise ratio of 16 kHz audio (a second or more): its frames within 26 dB of the loudest, as
    `ratio_db` of their mean `peaks`. NaN for audio under a frame or silent."""
    if len(x) < N:
        return float("nan")
    f, energy = frames(x)
    peak = float(energy.max())
    if not peak > 0:
        return float("nan")
    return ratio_db(float(peaks(f[energy >= peak * LOUD]).mean()))


def clearest(x: np.ndarray, seconds: float, step: float) -> int:
    """The start, in samples, of the `seconds` of 16 kHz audio with the highest `hnr_db`, among those starting every
    `step` seconds (a multiple of 10 ms); 0 when the audio is no longer. Each frame's peak is taken once: a stretch's
    HNR is exactly `hnr_db` of its slice."""
    size, stride = round(seconds * RATE), round(step * RATE)
    if stride % HOP:
        raise ValueError(f"step {step} s is not a multiple of {HOP / RATE} s")
    if len(x) <= size:
        return 0
    f, energy = frames(x)
    r = peaks(f)
    per = (size - N) // HOP + 1  # frames in a stretch
    best, at = -math.inf, 0
    for start in range(0, len(x) - size + 1, stride):
        e = energy[start // HOP: start // HOP + per]
        peak = float(e.max())
        if not peak > 0:
            continue
        hnr = ratio_db(float(r[start // HOP: start // HOP + per][e >= peak * LOUD].mean()))
        if hnr > best:
            best, at = hnr, start
    return at
