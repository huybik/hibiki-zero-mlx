"""Kaldi's log mel filterbank in PyTorch, on any device: the features of WeSpeaker's speaker scores
(`core/scoring/voice_scores`, Hamming windows) and of VieNeu's speaker encoder (`tranche/voice`, povey windows, as its
SDK's kaldi-native-fbank). Neither env has torchaudio or the other's runtime."""
from __future__ import annotations

import functools

import torch


@functools.cache
def _mel_banks_cpu(bins: int, fft: int, rate: int, low: float = 20.0) -> torch.Tensor:
    mel = lambda f: 1127.0 * torch.log1p(torch.as_tensor(f, dtype=torch.float64) / 700.0)  # noqa: E731
    lo, hi = mel(low), mel(rate / 2)
    delta = (hi - lo) / (bins + 1)
    left = lo + torch.arange(bins, dtype=torch.float64)[:, None] * delta
    freqs = mel(rate / fft * torch.arange(fft // 2, dtype=torch.float64))[None]
    banks = torch.clamp(torch.minimum((freqs - left) / delta, (left + 2 * delta - freqs) / delta), min=0)
    return torch.nn.functional.pad(banks, (0, 1)).float()


def mel_banks(bins: int, fft: int, rate: int, low: float = 20.0) -> torch.Tensor:
    """Kaldi's triangular mel filters (torchaudio.compliance.kaldi.get_mel_banks), `low` to Nyquist over an rfft's
    fft // 2 + 1 bins (the last, Nyquist, unused): [bins, fft // 2 + 1]."""
    return _mel_banks_cpu(bins, fft, rate, low)


@functools.cache
def _mel_banks_t(bins: int, fft: int, rate: int, device_str: str) -> torch.Tensor:
    return _mel_banks_cpu(bins, fft, rate).to(device_str).T.contiguous()


@functools.cache
def _window(n: int, window: str, device_str: str) -> torch.Tensor:
    if window == "povey":
        return torch.hann_window(n, periodic=False, device=device_str).pow(0.85)
    if window == "hamming":
        return torch.hamming_window(n, periodic=False, device=device_str)
    raise ValueError(f"window {window!r}")


def fbank(wav: torch.Tensor, rate: int, window: str, bins: int = 80, *, subtract_mean: bool = True) -> torch.Tensor:
    """Equal-length clips [B, N] -> [B, frames, bins]: 25 ms frames every 10 ms (edges snipped), DC removed,
    pre-emphasis 0.97, a `window` ("povey" or "hamming") window, the power spectrum, the mel filters, the log floored
    at float32's epsilon, less its mean over the clip (when `subtract_mean`). No dither."""
    n, hop = rate // 40, rate // 100
    fft = 1 << (n - 1).bit_length()
    f = wav.float().unfold(-1, n, hop)
    f = f - f.mean(-1, keepdim=True)
    f = torch.cat([f[..., :1] * (1 - 0.97), f[..., 1:] - 0.97 * f[..., :-1]], -1)
    dev = str(f.device)
    power = torch.fft.rfft(f * _window(n, window, dev), n=fft).abs().pow(2)
    feats = (power @ _mel_banks_t(bins, fft, rate, dev)).clamp(min=torch.finfo(torch.float32).eps).log()
    return feats - feats.mean(-2, keepdim=True) if subtract_mean else feats
