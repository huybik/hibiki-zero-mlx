"""How much a translation's speech sounds like its speaker, and how clean it is: free-running
evaluation's voice scores (`generation.generate_batch`, `inference/tools/gate.py`).

- `speaker_sim`: cosine between WeSpeaker ResNet34-LM (VoxCeleb) embeddings of the source file as
  recorded (not through the level stage, which lifts the pauses' noise) and the translation, each
  cut to its stretches of speech (`speech`), so pauses more than 30 dB under the speech do not
  dilute either (a noisy recording's pauses stay: every model meets the same source embedding).
- `hnr_db`: the translation's harmonics-to-noise ratio over its loud 40 ms frames, voiced or not.
  A rough or breathy voice, or speech turning to noise, scores low; a steady buzz is periodic
  and does not.

Both are "" where the translation has under a second of speech, `speaker_sim` also where the
source has. WeSpeaker's own runtimes (its
package, ONNX Runtime) are not in the trainer's environment, so its ResNet34 and Kaldi filterbank
are written here in PyTorch and load its published checkpoint. WavLM's speaker head, which
transformers has, scored a voice the user heard as unlike theirs as high as the teacher's.
"""

from __future__ import annotations

import functools
import math
from pathlib import Path

import numpy as np
import scipy.fft
import soxr
import sphn
import torch
from huggingface_hub import hf_hub_download
from torch import nn
from torch.nn import functional as F

from training.audio import kaldi

SPEAKER_MODEL = ("Wespeaker/wespeaker-voxceleb-resnet34-LM", "f0c48c298fd835726c27956a5d617bad7115627e")
RATE = 16_000
COLUMNS = ("speaker_sim", "hnr_db")
MIN_SPEECH_S = 1.0
EMBED_STEP_S = 0.04  # `embeddings`' trim: one Kaldi frame step is 0.01 s


class _Block(nn.Module):
    """WeSpeaker's BasicBlock (wespeaker/models/resnet.py)."""

    def __init__(self, cin: int, cout: int, stride: int):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.shortcut = nn.Sequential()
        if stride != 1 or cin != cout:
            self.shortcut = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        return F.relu(self.bn2(self.conv2(out)) + self.shortcut(x))


class SpeakerEncoder(nn.Module):
    """WeSpeaker's ResNet34 with its checkpoint's names: blocks [3, 4, 6, 3] of 32-256 channels,
    mean and standard deviation over time (TSTP), one 256-d embedding layer (`seg_1`). The
    checkpoint's `projection`, a training head, is not loaded."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        cin = 32
        for index, (blocks, cout, stride) in enumerate(((3, 32, 1), (4, 64, 2), (6, 128, 2), (3, 256, 2)), 1):
            layers = []
            for block in range(blocks):
                layers.append(_Block(cin, cout, stride if block == 0 else 1))
                cin = cout
            setattr(self, f"layer{index}", nn.Sequential(*layers))
        self.seg_1 = nn.Linear(256 * 10 * 2, 256)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        """[B, T, 80] filterbanks -> [B, 256] embeddings."""
        x = F.relu(self.bn1(self.conv1(feats.transpose(1, 2).unsqueeze(1))))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x)))).flatten(1, 2)
        return self.seg_1(torch.cat([x.mean(-1), torch.sqrt(x.var(-1) + 1e-7)], dim=-1))


def checkpoint() -> str:
    """The speaker model's checkpoint, from the Hub cache (`h100.sh preflight` fetches it before
    a run, so a run never meets the Hub at its first validation)."""
    return hf_hub_download(SPEAKER_MODEL[0], "avg_model", revision=SPEAKER_MODEL[1])


@functools.cache
def _encoder(device: str) -> SpeakerEncoder:
    state = torch.load(checkpoint(), map_location="cpu", weights_only=True)
    model = SpeakerEncoder()
    model.load_state_dict({k: v for k, v in state.items() if not k.startswith("projection.")})
    return model.eval().to(device)


# The quietest a translation's speech frame may be: above Mimi's decoded silence (about -74 dBFS),
# so a silent translation, whose loudest frame is the decoder's onset click (-53 to -60), keeps
# under a second. A source has none: FLEURS-en's quietest recording peaks at -61.
TRANSLATION_FLOOR_DB = -70.0


def speech(x: np.ndarray, floor_db: float = -120.0, frame: int = 400, gap: int = 12) -> np.ndarray:
    """The 25 ms frames within 30 dB of the loudest and above `floor_db`, and the gaps under
    `gap` frames (0.3 s) between them, joined: whole stretches of speech, since every join of
    loose frames moves the embedding (two borderline frames flipped by 16-bit rounding moved a
    clip's similarity to itself to 0.96). Relative to the clip's own loudest, so a quiet recording
    (FLEURS-en peaks near -48 dBFS) keeps the same speech as a loud one."""
    if len(x) < frame:
        return x[:0]
    frames = x[: len(x) // frame * frame].reshape(-1, frame)
    db = 10 * np.log10(np.mean(frames**2, axis=1) + 1e-12)
    keep = db > max(db.max() - 30, floor_db)
    loud = np.flatnonzero(keep)
    for start, end in zip(loud, loud[1:]):
        if end - start <= gap:
            keep[start:end] = True
    return frames[keep].reshape(-1)


def _embedding(x: np.ndarray, device: str) -> torch.Tensor:
    wav = torch.from_numpy(x * (1 << 15)).to(device)
    with torch.no_grad():
        return F.normalize(_encoder(device)(kaldi.fbank(wav[None], RATE, "hamming"))[0], dim=0)


def embeddings(clips: list[np.ndarray], device: str, batch_s: float = 256.0) -> np.ndarray:
    """Unit embeddings [len(clips), 256] of 16 kHz clips of speech (`speech`'s cuts, a second or
    more each), many at a time: each clip trimmed to a multiple of EMBED_STEP_S, so clips of one
    length share a forward pass and a clip's embedding never depends on the others. Against each
    clip whole (2026-11-29): on 1,536 viVoice clips and their halves, cosine at least 0.988, 0.995
    at the 1st percentile (trimming to 0.1 s, 0.974 and 0.989; cutting each batch of neighbours to
    its shortest instead, 0.873 and 0.953); on 8,106 shorter Common Voice ones, 0.953 and 0.990. A forward pass takes `batch_s` seconds of audio (at
    least one clip), which bounds its activations' memory whatever the clips' length. The ResNet
    runs in float16 and the filterbank in float32 (its power overflows float16 into NaN): on 8,106
    Common Voice clips and halves every cosine to float32 rounded to 1.0000, at 1.7x the speed
    on the RTX 5090 (bfloat16 throughout: 0.9992 at 1.2x)."""
    step = int(EMBED_STEP_S * RATE)
    lengths = np.array([len(clip) // step * step for clip in clips])
    out = np.zeros((len(clips), 256), dtype=np.float32)
    for n in np.unique(lengths):
        same = np.flatnonzero(lengths == n)
        batch = max(1, int(batch_s * RATE) // n)
        for start in range(0, len(same), batch):
            rows = same[start : start + batch]
            # MPS compiles a graph for each input shape it meets and keeps it: a group's leftover
            # counts made new shapes chunk after chunk, and the curation's pass on a viVoice shard
            # slowed from 37 s to 106 s in 12 shards as its process grew to 9 GB. Repeats of the
            # batch's clips pad its count to a power of two, so a length has a few shapes.
            taken = np.resize(rows, min(batch, 1 << (len(rows) - 1).bit_length())) if device == "mps" else rows
            wav = torch.from_numpy(np.stack([clips[row][:n] for row in taken]) * (1 << 15)).to(device)
            with torch.no_grad():
                feats = kaldi.fbank(wav, RATE, "hamming")
                with torch.autocast(torch.device(device).type, dtype=torch.float16):
                    embedded = _encoder(device)(feats)
                out[rows] = F.normalize(embedded[: len(rows)].float(), dim=1).cpu().numpy()
    return out


def _finite(x: np.ndarray, what: str) -> np.ndarray:
    if not np.isfinite(x).all():
        raise ValueError(f"{what} has non-finite samples")
    return x


@functools.lru_cache(maxsize=None)
def _source_embedding(path: str, output_rate: int, device: str) -> torch.Tensor | None:
    """A source file's embedding, None under a second of speech; cached, since every validation
    scores the same rows. Resampled through the translation's rate, so both lose the same band
    (a 16 kHz FLEURS clip scored against itself at 24 kHz went from 0.96-0.99 to 1.00)."""
    data, rate = sphn.read(path)
    x = _finite(np.asarray(data, np.float32).mean(0), f"source {path}")
    cut = speech(soxr.resample(soxr.resample(x, rate, output_rate), output_rate, RATE))
    return _embedding(cut, device) if len(cut) >= MIN_SPEECH_S * RATE else None


def hnr_db(x: np.ndarray) -> float:
    """Harmonics-to-noise ratio of 16 kHz audio (a second or more): 40 ms Hann windows every
    10 ms within 26 dB of the loudest, each with its normalized autocorrelation's peak r between
    the lags of 400 and 60 Hz (clipped to 0 .. 0.999), as 10 log10(m / (1 - m)) of their mean m.
    In float32: within 4e-6 dB of float64 on 400 viVoice and Common Voice clips, at 2.3x the speed
    (the curation's audio pass scores millions)."""
    n = 640
    frames = np.lib.stride_tricks.sliding_window_view(np.asarray(x, np.float32), n)[::160]
    rms = np.sqrt(np.mean(np.square(frames), axis=1))
    frames = frames[rms >= rms.max() * 0.05]
    window = np.hanning(n)
    frames = (frames - frames.mean(1, keepdims=True)) * window.astype(np.float32)
    ac = scipy.fft.irfft(np.abs(scipy.fft.rfft(frames, 2 * n)) ** 2)[:, :n]
    wac = np.fft.irfft(np.abs(np.fft.rfft(window, 2 * n)) ** 2)[:n]
    ac = ac / np.maximum(ac[:, :1], 1e-12) / (wac / wac[0]).astype(np.float32)
    lo, hi = RATE // 400, RATE // 60
    m = float(np.clip(ac[:, lo:hi].max(axis=1), 0, 0.999).mean())
    return 10 * math.log10(max(m, 1e-6) / (1 - m))


def score(source: str | Path, output: np.ndarray, sample_rate: int, device: str | torch.device) -> dict:
    """`speaker_sim` and `hnr_db` of a translation's mono float audio at `sample_rate` against its
    source file."""
    output = _finite(np.asarray(output, np.float32), f"the translation of {source}")
    out = soxr.resample(output, sample_rate, RATE)
    cut = speech(out, TRANSLATION_FLOOR_DB)
    if len(cut) < MIN_SPEECH_S * RATE:
        return {"speaker_sim": "", "hnr_db": ""}
    source_embedding = _source_embedding(str(source), sample_rate, str(device))
    return {
        "speaker_sim": "" if source_embedding is None
        else round(float(source_embedding @ _embedding(cut, str(device))), 4),
        "hnr_db": round(hnr_db(out), 2),
    }
