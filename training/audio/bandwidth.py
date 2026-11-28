"""A clip's audio bandwidth as Mimi hears it: HiFiTTS-2's estimate, the highest frequency whose
Welch power is within 50 dB of the spectrum's peak, taken after the clip is resampled to Mimi's
24 kHz (soxr, as every cache build does), so nothing past Mimi's 12 kHz counts. The English corpus
was filtered by the same estimate at its files' own rates (en-speech-corpus.md#quality-filters).
On a viVoice shard (742 rows) the two put every recording and 99.6% of the VoxCPM2 English on the
same side of 10.5 kHz; this one reads at most ~11.5 kHz, where soxr's anti-alias filter rolls off
under 24 kHz's Nyquist, and takes 3.9 ms a clip instead of 13 (the curation's audio pass, ingest's
YODAS2 rows)."""
from __future__ import annotations

import numpy as np
import soxr
from scipy.signal import welch

RATE = 24_000  # Mimi's
SEGMENT = 2048  # Welch's segment: 85 ms, as HiFiTTS-2's 4096 at 48 kHz


def bandwidth_hz(pcm: np.ndarray, rate: int) -> int:
    """Mono float audio's bandwidth in Hz, up to 12,000 (0 for silence)."""
    x = soxr.resample(pcm, rate, RATE) if rate != RATE else pcm
    f, power = welch(x, RATE, nperseg=min(SEGMENT, len(x)))
    if not power.max() > 0:
        return 0
    return int(f[np.flatnonzero(power >= power.max() * 1e-5)[-1]])
