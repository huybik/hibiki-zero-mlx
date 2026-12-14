"""WeSpeaker's ResNet34 (`voice_scores.SpeakerEncoder`) on the Mac's Neural Engine, beside the GPU, for
the curation's audio pass (`curate_audio.py --device ane`).

The programs are `voice_scores`' masked, right-padded forward (frame mean and TSTP pooling over each
clip's valid frames) as float16 Core ML programs, one of fixed shape per `voice_scores.EMBED_BUCKETS_S`
bucket (BATCH clips each; with enumerated shapes instead, Core ML left the ResNet off the Neural
Engine and ran ~520 s of audio/s, slower than the CPU alone): it takes un-centred filterbanks [BATCH, T, 80], which the caller computes
on the GPU (`kaldi.fbank(subtract_mean=False)`), and each clip's valid frames. Measured on the M4 Pro
(2026-11-29): 8 clips of 10 s in 28 ms, ~286 clips/s against ~136 for the float16 ResNet on MPS, cosine
>= 0.99996 to the same forward in float32 on the CPU. It runs in a process of its own: Core ML's predict
holds the GIL, which the main process's MPS share and the worker pool's result thread need. They are
converted once into weights/coreml/<dir>/ under a key of the checkpoint, the shapes, `convert`'s source and the
coremltools version; the Neural Engine compiles it on its first load (~1-2 min), which macOS keeps.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import multiprocessing
import os
import tempfile
import threading
from concurrent.futures import Future, ProcessPoolExecutor
from importlib.metadata import version
from multiprocessing.connection import wait
from pathlib import Path
from typing import Any

import numpy as np

from training.core.paths import REPO_ROOT

BATCH = 8  # clips a predict: 8 and 16 ran alike (~286 clips/s), 8 pads less
MODEL_DIR = REPO_ROOT / "weights" / "coreml"


def bucket_frames(seconds: int) -> int:
    """Filterbank frames of a clip right-padded to `seconds` (25 ms every 10 ms at 16 kHz)."""
    return (seconds * 16_000 - 400) // 160 + 1


def shapes() -> list[int]:
    """Frames of each program: one per `voice_scores.EMBED_BUCKETS_S` bucket (a longer clip goes to
    the GPU)."""
    from training.core.scoring.voice_scores import EMBED_BUCKETS_S

    return [bucket_frames(s) for s in EMBED_BUCKETS_S]


def convert(out: Path, frames: int) -> None:
    """The masked ResNet34's trunk and pooling as a compiled float16 Core ML program at `out` (an
    .mlmodelc): feats [BATCH, frames, 80] (un-centred) and valid frames [BATCH] to the pooled statistics
    [BATCH, 2 x 2560] (mean, then sample variance, over each clip's valid steps), which
    `voice_scores.head` turns into embeddings."""
    import coremltools as ct
    import torch

    from training.core.scoring.voice_scores import _encoder

    class Masked(torch.nn.Module):
        def __init__(self, encoder: torch.nn.Module):
            super().__init__()
            self.e = encoder

        def forward(self, feats: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
            t = torch.arange(feats.shape[1], dtype=feats.dtype)[None, :]
            fm = (t < valid[:, None]).to(feats.dtype).unsqueeze(-1)
            feats = (feats - (feats * fm).sum(1, keepdim=True) / valid[:, None, None]) * fm
            e = self.e
            x = torch.relu(e.bn1(e.conv1(feats.transpose(1, 2).unsqueeze(1))))
            x = e.layer4(e.layer3(e.layer2(e.layer1(x)))).flatten(1, 2)
            steps = x.shape[-1]
            ov = torch.clamp(torch.floor((valid + 7) / 8), 1, steps)  # SpeakerEncoder's (valid + 7) // 8
            om = (torch.arange(steps, dtype=x.dtype)[None, :] < ov[:, None]).to(x.dtype).unsqueeze(1)
            count = ov[:, None]
            mean = (x * om).sum(-1) / count
            var = (((x - mean.unsqueeze(-1)) * om) ** 2).sum(-1) / torch.clamp(count - 1, min=1)
            return torch.cat([mean, var], dim=-1)

    body = Masked(_encoder("cpu").float()).eval()
    with torch.no_grad():
        traced = torch.jit.trace(body, (torch.zeros(BATCH, frames, 80), torch.full((BATCH,), float(frames))))
    program = ct.convert(
        traced,
        inputs=[
            # float32 in: coremltools widens a float16 input itself, in Python, and that segfaulted
            # intermittently on real batches (`_update_float16_multiarray_input_to_float32`).
            ct.TensorType("feats", shape=(BATCH, frames, 80), dtype=np.float32),
            ct.TensorType("valid", shape=(BATCH,), dtype=np.float32),
        ],
        outputs=[ct.TensorType("stats", dtype=np.float32)],
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.CPU_AND_NE,
        minimum_deployment_target=ct.target.macOS15,
        skip_model_load=True,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        package = Path(tmp) / "speaker.mlpackage"
        program.save(str(package))
        Path(ct.utils.compile_model(str(package), str(Path(tmp) / out.name))).rename(out)


_models: dict[int, Any] = {}  # the Neural Engine process's loaded programs, by frames


def _load(directory: str) -> None:
    import faulthandler

    import coremltools as ct

    faulthandler.enable()

    for frames in shapes():
        _models[frames] = ct.models.CompiledMLModel(f"{directory}/speaker-{frames}.mlmodelc",
                                                    compute_units=ct.ComputeUnit.CPU_AND_NE)
    parent = multiprocessing.parent_process()
    if parent is not None:  # exit with the pass
        threading.Thread(target=lambda: (wait([parent.sentinel]), os._exit(1)), daemon=True).start()


_inputs: dict[int, dict[str, np.ndarray]] = {}  # each program's last inputs, alive until its next predict


def _predict(batches: list[tuple[np.ndarray, np.ndarray]]) -> list[np.ndarray]:
    out = []
    for feats, valid in batches:
        frames = feats.shape[1]
        # Core ML reads an input's memory after predict returns: freed right after it (or with the
        # pipe's message), a later predict segfaulted, at batch 33 of 36 of real PhoAudiobook
        # batches and every pass of `curate_audio` (2026-11-29). So each program keeps its last
        # inputs, owned float32 copies, until its next call.
        inputs = {"feats": np.array(feats, dtype=np.float32, order="C"),
                  "valid": np.array(valid, dtype=np.float32, order="C")}
        stats = np.array(_models[frames].predict(inputs)["stats"], dtype=np.float32)
        _inputs[frames] = inputs
        if not np.isfinite(stats).all():
            raise FloatingPointError("the Neural Engine gave non-finite speaker statistics")
        out.append(stats)
    return out


class SpeakerANE:
    """The ResNet34 on the Neural Engine, in its own process."""


    def __init__(self):
        from training.core.scoring.voice_scores import checkpoint

        program = json.dumps([checkpoint().rsplit("/", 2)[-2], BATCH, shapes(), inspect.getsource(convert),
                              version("coremltools")])
        key = hashlib.sha256(program.encode()).hexdigest()[:8]
        path = MODEL_DIR / f"wespeaker-resnet34-{key}"
        for frames in shapes():
            if not (path / f"speaker-{frames}.mlmodelc").exists():
                convert(path / f"speaker-{frames}.mlmodelc", frames)
        self.pool = ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn"), initializer=_load,
                                        initargs=(str(path),))
        self.pool.submit(_predict, []).result()  # loaded (and compiled, the first time) before the pass starts

    def submit(self, batches: list[tuple[np.ndarray, np.ndarray]]) -> Future:
        """Pooled statistics [BATCH, 5120] of each (feats [BATCH, T in shapes(), 80], float16 over the pipe
        and widened here, valid frames [BATCH] float32), in order."""
        return self.pool.submit(_predict, batches)
