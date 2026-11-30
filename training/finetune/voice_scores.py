"""How much a translation's speech sounds like its speaker, and how clean it is: free-running
evaluation's voice scores (`generation.generate_batch`, `inference/tools/gate.py`), and the
curation's audio pass (`curate_audio.py`).

- `speaker_sim`: cosine between WeSpeaker ResNet34-LM (VoxCeleb) embeddings of the source file as
  recorded (not through the level stage, which lifts the pauses' noise) and the translation, each
  cut to its stretches of speech (`speech`), so pauses more than 30 dB under the speech do not
  dilute either (a noisy recording's pauses stay: every model meets the same source embedding).
- `hnr_db`: the translation's harmonics-to-noise ratio over its loud 40 ms frames, voiced or not.
  A rough or breathy voice, or speech turning to noise, scores low; a steady buzz is periodic
  and does not.

Both are "" where the translation has under a second of speech, `speaker_sim` also where the
source has. WeSpeaker's own runtimes (its package, ONNX Runtime) are not in the trainer's
environment, so its ResNet34 and Kaldi filterbank are written here in PyTorch and load its
published checkpoint. WavLM's speaker head, which transformers has, scored a voice the user heard
as unlike theirs as high as the teacher's.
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
# Right-padded length buckets for batched `embeddings()`, in seconds: 1 s steps up to 6 s, then 2 s
# steps (short clips, GigaSpeech 2's median 2.8 s, padded 28% at 2 s throughout); a handful of
# shapes per chunk instead of ~350-400 at 0.04 s, with masked frame-mean and masked TSTP pooling
# (min cosine 0.994, median 0.9992 against exact unbatched float32).
EMBED_BUCKETS_S = (1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24)


def bucket_samples(lengths: np.ndarray) -> np.ndarray:
    """Each clip's padded length in samples: the smallest bucket of EMBED_BUCKETS_S that holds it,
    and past the last, the next multiple of its last step."""
    edges = np.array(EMBED_BUCKETS_S, dtype=np.int64) * RATE
    step = (EMBED_BUCKETS_S[-1] - EMBED_BUCKETS_S[-2]) * RATE
    at = np.searchsorted(edges, lengths)
    past = edges[-1] + -(-(lengths - edges[-1]) // step) * step
    return np.where(at < len(edges), edges[np.minimum(at, len(edges) - 1)], past)

# HNR constants: 40 ms Hann windows (n=640) at 16 kHz, 10 ms hop (160), autocorrelation lags
# 40..266 (400..60 Hz). 640 + 266 = 906 <= 1024, so a power-of-two 1024-point FFT gives the exact
# linear autocorrelation for all needed lags (~25% faster than 1280, max diff 8e-6 dB).
_HNR_N = 640
_HNR_HOP = 160
_HNR_FFT = 1024
_HNR_LO, _HNR_HI = RATE // 400, RATE // 60
_HNR_WIN = np.hanning(_HNR_N).astype(np.float32)
_HNR_WAC = (np.fft.irfft(np.abs(np.fft.rfft(_HNR_WIN, _HNR_FFT)) ** 2, _HNR_FFT)[:_HNR_HI + 1]
            / float(np.sum(_HNR_WIN ** 2))).astype(np.float32)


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

    def pooled(self, feats: torch.Tensor, valid_frames: torch.Tensor) -> torch.Tensor:
        """Un-centred, right-padded filterbanks [B, T, 80] and each clip's valid frames -> TSTP's
        statistics [B, 2 x 2560] in float32: the mean, then the sample variance, over each clip's
        valid output steps (`steps`), the filterbank's mean subtracted over its valid frames first.
        Statistics, not embeddings, so two stretches of one clip combine (`combine`)."""
        t_idx = torch.arange(feats.shape[1], device=feats.device)[None, :]
        fmask = (t_idx < valid_frames[:, None]).unsqueeze(-1)
        mean = (feats * fmask).sum(1, keepdim=True) / valid_frames[:, None, None].clamp(min=1)
        feats = (feats - mean) * fmask
        x = feats.to(self.conv1.weight.dtype).transpose(1, 2).unsqueeze(1)
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x)))).flatten(1, 2).float()
        t_out = x.shape[-1]
        out_valid = ((valid_frames + 7) // 8).clamp(min=1, max=t_out)
        omask = (torch.arange(t_out, device=x.device)[None, :] < out_valid[:, None]).unsqueeze(1).float()
        cnt = out_valid[:, None].float()
        m = (x * omask).sum(-1) / cnt
        var = (((x - m.unsqueeze(-1)) * omask) ** 2).sum(-1) / (cnt - 1).clamp(min=1)
        return torch.cat([m, var], dim=-1)

    def forward(self, feats: torch.Tensor, valid_frames: torch.Tensor | None = None) -> torch.Tensor:
        """[B, T, 80] filterbanks -> [B, 256] embeddings. When `valid_frames` is given, `feats` is
        un-centered and right-padded (`pooled`)."""
        if valid_frames is None:
            x = F.relu(self.bn1(self.conv1(feats.transpose(1, 2).unsqueeze(1))))
            x = self.layer4(self.layer3(self.layer2(self.layer1(x)))).flatten(1, 2)
            return self.seg_1(torch.cat([x.mean(-1), torch.sqrt(x.var(-1) + 1e-7)], dim=-1))
        m, var = self.pooled(feats, valid_frames).chunk(2, dim=-1)
        return self.seg_1(torch.cat([m, torch.sqrt(var + 1e-7)], dim=-1))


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


@functools.cache
def _encoder_fast(device: str) -> SpeakerEncoder:
    """Encoder for batched `embeddings()`: native float16 conv/BN trunk with float32 `seg_1` on
    CUDA/MPS (avoids per-call autocast overhead; ~1.55x faster on MPS at cosine 0.99999 vs fp32)."""
    if torch.device(device).type not in ("cuda", "mps"):
        return _encoder(device)
    state = torch.load(checkpoint(), map_location="cpu", weights_only=True)
    model = SpeakerEncoder()
    model.load_state_dict({k: v for k, v in state.items() if not k.startswith("projection.")})
    fold_batchnorm(model)
    model = model.eval().to(device).half()
    model.seg_1.float()
    return model


def _fold(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Conv2d:
    """`bn(conv(x))` in eval mode as one convolution."""
    scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    fused = nn.Conv2d(conv.in_channels, conv.out_channels, conv.kernel_size, conv.stride, conv.padding, bias=True)
    with torch.no_grad():
        fused.weight.copy_(conv.weight * scale[:, None, None, None])
        bias = conv.bias if conv.bias is not None else torch.zeros_like(bn.running_mean)
        fused.bias.copy_((bias - bn.running_mean) * scale + bn.bias)
    return fused


def fold_batchnorm(model: SpeakerEncoder) -> None:
    """Every BatchNorm folded into the convolution before it, in place (eval only: the same
    function with ~36 fewer passes over the activations)."""
    model.conv1, model.bn1 = _fold(model.conv1, model.bn1), nn.Identity()
    for layer in (model.layer1, model.layer2, model.layer3, model.layer4):
        for block in layer:
            block.conv1, block.bn1 = _fold(block.conv1, block.bn1), nn.Identity()
            block.conv2, block.bn2 = _fold(block.conv2, block.bn2), nn.Identity()
            if len(block.shortcut):
                block.shortcut = nn.Sequential(_fold(block.shortcut[0], block.shortcut[1]))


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


def _padded(clips: list[np.ndarray], rows: np.ndarray, n: int, size: int) -> tuple[np.ndarray, np.ndarray]:
    """`rows`' clips right-padded to n samples at int16 scale in a [size, n] batch (rows past
    len(rows) silent), and each one's valid filterbank frames."""
    wav = np.zeros((size, n), dtype=np.float32)
    frames = np.ones(size, dtype=np.int64)
    for i, row in enumerate(rows):
        clip = clips[row]
        wav[i, : len(clip)] = clip if clip.dtype == np.int16 else clip * (1 << 15)
        frames[i] = max(1, (len(clip) - 400) // 160 + 1)
    return wav, frames


# The Neural Engine's share of a chunk's audio beside MPS (`embeddings(ane=...)`): ~286 against ~136
# clips/s on the M4 Pro, less the MPS filterbanks the Neural Engine's batches need.
ANE_SHARE = 0.72
ANE_SUBMIT = 8  # Neural Engine batches a submit: it starts on the first while the rest are prepared
# Seconds of padded audio a `device` batch: 640 held 5.2 GB of MPS cache (and ~2 GB more wired) on the
# Mac, 320 half that at the same rows/s of the pass (119 against 127, run to run).
BATCH_S = 320.0


def steps(lengths: np.ndarray) -> np.ndarray:
    """TSTP's pooled output steps of clips of these lengths in samples (the ResNet's stride is 8)."""
    frames = np.maximum(1, (np.asarray(lengths) - 400) // 160 + 1)
    return (frames + 7) // 8


@functools.cache
def _head() -> tuple[np.ndarray, np.ndarray]:
    seg = _encoder("cpu").seg_1
    return seg.weight.detach().numpy().T.astype(np.float32).copy(), seg.bias.detach().numpy().astype(np.float32)


def head(stats: np.ndarray) -> np.ndarray:
    """Pooled statistics [N, 5120] (`pooled_stats`, `combine`) -> unit embeddings [N, 256]: WeSpeaker's
    `seg_1` on the mean and standard deviation, in float32."""
    if not len(stats):
        return np.zeros((0, 256), dtype=np.float32)
    weight, bias = _head()
    half = stats.shape[1] // 2
    x = np.concatenate([stats[:, :half], np.sqrt(np.maximum(stats[:, half:], 0) + 1e-7)], axis=1)
    # macOS's Accelerate matmul raises spurious overflow/divide flags on finite inputs (even in float64);
    # the result matches torch's seg_1 within 2e-7.
    with np.errstate(all="ignore"):
        x = x @ weight + bias
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


def combine(a: np.ndarray, na: np.ndarray, b: np.ndarray, nb: np.ndarray) -> np.ndarray:
    """The statistics of two stretches pooled together, from each one's [N, 5120] statistics and
    steps: the means weighted by steps, the sample variances by their sums of squares plus the
    spread between the two means. Exact over the ResNet's output steps; against a pass over the
    whole clip it differs only by each stretch's own filterbank mean and the convolutions'
    context at the join."""
    half = a.shape[1] // 2
    na, nb = na[:, None].astype(np.float64), nb[:, None].astype(np.float64)
    n = na + nb
    ma, mb = a[:, :half].astype(np.float64), b[:, :half].astype(np.float64)
    ss = (a[:, half:] * np.maximum(na - 1, 1) + b[:, half:] * np.maximum(nb - 1, 1)
          + (na * nb / n) * (ma - mb) ** 2)
    return np.concatenate([(na * ma + nb * mb) / n, ss / np.maximum(n - 1, 1)], axis=1).astype(np.float32)


def pooled_stats(clips: list[np.ndarray], device: str, batch_s: float = BATCH_S, ane=None,
                 ane_share: float = ANE_SHARE) -> np.ndarray:
    """TSTP's statistics [len(clips), 5120] (mean, then sample variance) of 16 kHz clips of speech
    (`speech`'s cuts, a second or more each; float32 in [-1, 1] or int16), many at a time. Clips are
    right-padded to `bucket_samples` (EMBED_BUCKETS_S) and pooled with masked frame-mean and masked
    TSTP in native fp16 (float32 fbank and pooling): a handful of shapes per chunk instead of ~350-400
    at 0.04 s, ~5x faster on MPS and closer to the clip alone (min cosine 0.994, median 0.9992 against
    exact unbatched float32).

    With `ane` (a `speaker_ane.SpeakerANE`), `ane_share` of the audio runs on the Neural Engine in
    batches of its BATCH clips while `device` (MPS) runs the rest, both at once; the Neural Engine's
    filterbanks are computed on `device` first and submitted ANE_SUBMIT batches at a time."""
    if not clips:
        return np.zeros((0, 5120), dtype=np.float32)
    buckets = bucket_samples(np.array([len(clip) for clip in clips], dtype=np.int64))
    out = np.zeros((len(clips), 5120), dtype=np.float32)
    gpu = np.ones(len(clips), dtype=bool)
    pending, chosen = [], []
    if ane is not None:
        from training.finetune.speaker_ane import BATCH

        eligible = np.flatnonzero(buckets <= EMBED_BUCKETS_S[-1] * RATE)
        groups = [same[i : i + BATCH] for n in np.unique(buckets[eligible])
                  for same in [eligible[buckets[eligible] == n]] for i in range(0, len(same), BATCH)]
        total, ane_s, batches = float(buckets.sum()), 0.0, []
        for rows in groups:  # in bucket order, so the Neural Engine switches programs least
            if ane_s < ane_share * total:
                n = int(buckets[rows[0]])
                wav, frames = _padded(clips, rows, n, BATCH)
                with torch.no_grad():
                    feats = kaldi.fbank(torch.from_numpy(wav).to(device), RATE, "hamming", subtract_mean=False)
                batches.append((feats.half().cpu().numpy(), frames.astype(np.float32)))
                chosen.append(rows)
                gpu[rows] = False
                ane_s += n * len(rows)
                if len(batches) == ANE_SUBMIT:  # the Neural Engine starts while the rest are prepared
                    pending.append(ane.submit(batches))
                    batches = []
        if batches:
            pending.append(ane.submit(batches))
    model = _encoder_fast(device)
    is_mps = torch.device(device).type == "mps"
    for n in np.unique(buckets[gpu]):
        same = np.flatnonzero(gpu & (buckets == n))
        batch = max(1, int(batch_s * RATE) // int(n))
        for start in range(0, len(same), batch):
            rows = same[start : start + batch]
            # MPS caches a compiled graph per shape: power-of-two batch sizes keep shapes tiny.
            bsz = min(batch, 1 << (len(rows) - 1).bit_length()) if is_mps else len(rows)
            wav, frames = _padded(clips, rows, int(n), bsz)
            wt = torch.from_numpy(wav).to(device)
            vf = torch.from_numpy(frames).to(device)
            with torch.no_grad():
                feats = kaldi.fbank(wt, RATE, "hamming", subtract_mean=False)
                out[rows] = model.pooled(feats, vf)[: len(rows)].cpu().numpy()
    if pending:
        for rows, stats in zip(chosen, (s for future in pending for s in future.result()), strict=True):
            out[rows] = stats[: len(rows)]
    return out


def embeddings(clips: list[np.ndarray], device: str, batch_s: float = BATCH_S, ane=None,
               ane_share: float = ANE_SHARE) -> np.ndarray:
    """Unit embeddings [len(clips), 256] of 16 kHz clips of speech: `head` of `pooled_stats`."""
    return head(pooled_stats(clips, device, batch_s, ane, ane_share))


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
    Exact power-of-two 1024-point FFT in float32 (within 8e-6 dB of the 1280-point version)."""
    x32 = np.asarray(x, np.float32)
    if len(x32) < _HNR_N:
        return float("nan")
    frames = np.lib.stride_tricks.sliding_window_view(x32, _HNR_N)[::_HNR_HOP]
    energy = np.einsum("ij,ij->i", frames, frames)
    peak = float(energy.max())
    if not peak > 0:
        return float("nan")
    frames = frames[energy >= peak * 0.0025]
    frames = (frames - frames.mean(1, keepdims=True)) * _HNR_WIN
    ac = scipy.fft.irfft(np.abs(scipy.fft.rfft(frames, _HNR_FFT)) ** 2, _HNR_FFT)[:, : _HNR_HI + 1]
    ac /= np.maximum(ac[:, :1], 1e-12)
    ac /= _HNR_WAC
    m = float(np.clip(ac[:, _HNR_LO:_HNR_HI].max(axis=1), 0, 0.999).mean())
    return 10 * math.log10(max(m, 1e-6) / (1 - m))


@functools.cache
def _hnr_gpu_tables(device_str: str) -> tuple[torch.Tensor, torch.Tensor]:
    win = torch.hann_window(_HNR_N, periodic=False, device=device_str)
    wac = torch.fft.irfft(torch.fft.rfft(win, _HNR_FFT).abs().square(), _HNR_FFT)[: _HNR_HI + 1]
    return win, wac / win.square().sum()


def hnr_db_batch(clips: list[np.ndarray], device: str, max_frames: int = 131_072) -> np.ndarray:
    """Batched `hnr_db` on `device` (exact within 1e-5 dB of CPU `hnr_db`; accepts float32 or
    int16 16 kHz clips). Offloads HNR from CPU workers to CUDA in `curate_audio.py`."""
    out = np.full(len(clips), np.nan, dtype=np.float32)
    if not clips:
        return out
    win, wac = _hnr_gpu_tables(str(torch.device(device)))
    pending_frames: list[np.ndarray] = []
    pending_meta: list[tuple[int, int]] = []  # (clip index, frame count)
    total = 0

    def flush() -> None:
        nonlocal total
        if not pending_frames:
            return
        cat = torch.from_numpy(np.concatenate(pending_frames, axis=0)).to(device, dtype=torch.float32)
        with torch.no_grad():
            cat = (cat - cat.mean(dim=1, keepdim=True)) * win
            ac = torch.fft.irfft(torch.fft.rfft(cat, _HNR_FFT).abs().square(), _HNR_FFT)[:, : _HNR_HI + 1]
            ac = ac / ac[:, :1].clamp(min=1e-12) / wac
            peaks = ac[:, _HNR_LO:_HNR_HI].amax(dim=1).clamp(0.0, 0.999).cpu().numpy()
        off = 0
        for idx, cnt in pending_meta:
            m = float(peaks[off : off + cnt].mean())
            out[idx] = 10.0 * math.log10(max(m, 1e-6) / (1.0 - m))
            off += cnt
        pending_frames.clear()
        pending_meta.clear()
        total = 0

    for idx, clip in enumerate(clips):
        if len(clip) < _HNR_N:
            continue
        x32 = clip.astype(np.float32) if clip.dtype == np.int16 else np.asarray(clip, np.float32)
        frames = np.lib.stride_tricks.sliding_window_view(x32, _HNR_N)[::_HNR_HOP]
        energy = np.einsum("ij,ij->i", frames, frames)
        peak = float(energy.max())
        if not peak > 0:
            continue
        sel = np.ascontiguousarray(frames[energy >= peak * 0.0025])
        if total and total + len(sel) > max_frames:
            flush()
        pending_frames.append(sel)
        pending_meta.append((idx, len(sel)))
        total += len(sel)
    flush()
    return out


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
