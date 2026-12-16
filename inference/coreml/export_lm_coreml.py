"""Export a Hibiki-Zero LM step (`lm_step.py`), a phone student's or the 3B's, as compiled Core ML
models for the Apple Neural Engine: fp16, one frame per call, the KV cache as state (iOS 18).

    python -m inference.coreml.export_lm_coreml MODEL_DIR OUT_DIR [--bits 6] [--audio-bits 6] [--ffn-bits 3]

MODEL_DIR is the model staged by `convert_mlx.py` in bf16. OUT_DIR becomes a model directory for
the Swift runtime (`NeuralLM`): the main transformer and the text head (`lm-trunk.mlmodelc`, or
for more than TRUNK_CHUNK_LAYERS layers chunks of them, `lm-trunk-0.mlmodelc`, ..., in order,
named in `lm_coreml.trunk`), `lm-embeddings.bin` (the input tables in fp16, which the host sums:
text_emb, then each audio_embs), for a model with the direction table `lm-direction.bin` (its
entries in fp16, which the host adds to every frame's input: the one the user picks, named in
`lm_coreml.direction`), the audio head, the tokenizer and Mimi checkpoint, and
MODEL_DIR's `config.json` with `lm_coreml` in place of the MLX weights (`moshi_name`). The audio
head is `lm-heads.mlmodelc` (the 16 parallel heads) or, for a depformer, `lm-depformer.mlmodelc`
(all slices in one model, with in-graph top-k Gumbel-max sampling; past DEPFORMER_CHUNK_LAYERS
layers of its own weights chunks of slices, `lm-depformer-0.mlmodelc`, ..., named in `lm_coreml.depformer`, each
passing the next its keys, values and input embedding) and slice 0's table in
`lm-depformer-embeddings.bin`. Mimi's decoder comes from `export_mimi_coreml.py`, as for any model
directory. `--bits N` palettizes every model's weights to N bits (k-means, one table per 16 output
channels), `--audio-bits M` the audio head's to M instead (a 4-bit trunk under 6-bit slices,
`training.core.model.palettize`'s parts), `--ffn-bits F` the SwiGLU feed-forward weights of both to F (a 3-bit
FFN under 4-bit attention, `palettize.FFN`); without them weights stay fp16.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch

from inference.coreml import lm_step as ls
from inference.coreml.coreml import convert, palettize, save_compiled

# The most main-transformer layers in one Core ML model: the students' 14-layer trunk (738 MB at
# 6 bits) runs on the A15's Neural Engine, and iOS keeps a Neural Engine model to ~1 GB of weights
# (Apple's ml-stable-diffusion splits its UNet for iOS for that), which the 3B's 28 layers pass.
TRUNK_CHUNK_LAYERS = 14


# The most depformer layers with their own weights (weight sets x layers) in one Core ML model.
# On the A15 the 3B's slices 0-3 (4 sets x 6 layers) and 8-15 (one set used 8 times) load on the
# Neural Engine, where its slices 0-7 (8 x 6) fall off it into the app's memory (1.8 GB, 71 ms a
# call) and its whole depformer past the 4 GB limit; a student's (9 x 2) stays one model.
DEPFORMER_CHUNK_LAYERS = 24


def depformer_chunks(schedule: tuple[int, ...], layers: int) -> list[tuple[int, int]]:
    """The depformer's slices (slice k uses weight set `schedule[k]`) cut in order into the
    fewest chunks of at most DEPFORMER_CHUNK_LAYERS layers of their own: (start, stop) each."""
    chunks, start, sets = [], 0, set()
    for k, s in enumerate(schedule):
        if sets and s not in sets and (len(sets) + 1) * layers > DEPFORMER_CHUNK_LAYERS:
            chunks.append((start, k))
            start, sets = k, set()
        sets.add(s)
    return chunks + [(start, len(schedule))]


def trunk_chunks(layers: int) -> list[tuple[int, int]]:
    """The main transformer's layers split evenly into the fewest chunks of at most
    TRUNK_CHUNK_LAYERS: (start, stop) each."""
    n = -(-layers // TRUNK_CHUNK_LAYERS)
    bounds = [round(i * layers / n) for i in range(n + 1)]
    return list(zip(bounds, bounds[1:]))


def export_audio_head(
    cfg: ls.Config,
    w: dict[str, torch.Tensor],
    out_dir: Path,
    bits: int | None,
    *,
    top_k: int | None = None,
    ffn_bits: int | None = None,
) -> dict:
    """The heads, or the depformer and its host input table, into `out_dir`, its feed-forward weights at `ffn_bits`
    if given. Returns extra fields for `config["lm_coreml"]`."""
    if cfg.depformer is None:
        heads = convert(
            ls.Heads(cfg, w),
            {"hidden": ((1, cfg.dim), np.float16), "text": ((1, cfg.dim), np.float16)},
            ["audio_logits"],
        )
        save_compiled(palettize(heads, bits, ffn_bits) if bits else heads, out_dir / "lm-heads.mlmodelc")
        return {}
    d = cfg.depformer
    ls.depformer_text_embeddings(w).tofile(out_dir / "lm-depformer-embeddings.bin")
    chunks = depformer_chunks(d.schedule, d.layers)
    names = ["lm-depformer"] if len(chunks) == 1 else [f"lm-depformer-{i}" for i in range(len(chunks))]
    for name, (start, stop) in zip(names, chunks):
        dep = ls.DepformerStep(cfg, w, top_k=top_k, start=start, stop=stop)
        inputs = {
            "hidden": ((1, cfg.dim), np.float16),
            "emb": ((1, d.dim), np.float16),
            "noise": ((sum(dep.codebooks(k) for k in range(start, stop)), cfg.card), np.float16),
        }
        if start:
            inputs |= {n: ((d.layers, d.heads, start, d.head_dim), np.float16) for n in ("keys", "values")}
        model = convert(dep, inputs, ["tokens"] if dep.last else ["tokens", "new_keys", "new_values", "next_emb"])
        save_compiled(palettize(model, bits, ffn_bits) if bits else model, out_dir / f"{name}.mlmodelc")
        del model
    return {"depformer_top_k": dep.top_k, "depformer": names}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("model_dir", type=Path, help="the student staged in bf16")
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--bits", type=int, choices=(4, 6), help="palettize to this many bits")
    parser.add_argument("--audio-bits", type=int, choices=(4, 6), help="the audio head's bits, if not --bits")
    parser.add_argument("--ffn-bits", type=int, choices=(3, 4, 6), help="the feed-forward weights' bits, if not their part's")
    args = parser.parse_args()
    if (args.audio_bits or args.ffn_bits) and not args.bits:
        parser.error("--audio-bits and --ffn-bits need --bits")
    audio_bits = args.audio_bits or args.bits
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_grad_enabled(False)
    cfg, w = ls.load(args.model_dir)

    ls.embeddings(cfg, w).tofile(args.out_dir / "lm-embeddings.bin")
    config = json.loads((args.model_dir / "config.json").read_text())
    for name in (config["tokenizer_name"], config["mimi_name"]):
        shutil.copy(args.model_dir / name, args.out_dir / name)
    del config["moshi_name"]
    lm_coreml: dict = {"bits": args.bits, "audio_bits": audio_bits} | ({"ffn_bits": args.ffn_bits} if args.ffn_bits else {})
    if cfg.directions:
        ls.direction_rows(cfg, w).tofile(args.out_dir / "lm-direction.bin")
        lm_coreml["direction"] = list(cfg.directions)

    half = cfg.head_dim // 2
    chunks = trunk_chunks(cfg.layers)
    lm_coreml["trunk"] = ["lm-trunk"] if len(chunks) == 1 else [f"lm-trunk-{i}" for i in range(len(chunks))]
    for name, (start, stop) in zip(lm_coreml["trunk"], chunks):
        cache = (stop - start, cfg.kv_heads, cfg.context, cfg.head_dim)
        trunk = convert(
            ls.Trunk(cfg, w, start, stop),
            {
                "x": ((1, cfg.dim), np.float16),
                "cos": ((1, half), np.float16),
                "sin": ((1, half), np.float16),
                "mask": ((1, cfg.context), np.float16),
                "slot": ((1,), np.int32),
            },
            ["hidden", "text_logits"] if stop == cfg.layers else ["residual"],
            {"keys": cache, "values": cache},
        )
        save_compiled(palettize(trunk, args.bits, args.ffn_bits) if args.bits else trunk, args.out_dir / f"{name}.mlmodelc")
        del trunk
    top_k = config.get("lm_gen_config", {}).get("top_k")
    lm_coreml |= export_audio_head(cfg, w, args.out_dir, audio_bits, top_k=top_k, ffn_bits=args.ffn_bits)
    config["lm_coreml"] = lm_coreml
    # Last: a directory whose config names a Core ML LM holds one.
    (args.out_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")


if __name__ == "__main__":
    main()
