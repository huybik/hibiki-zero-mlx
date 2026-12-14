#!/usr/bin/env python
"""Teacher-forced losses of a base or full-SFT model on the validation streams of a cache.

The streams and batches are planned as `train.py` plans its validation (fixed seed, silence track
encoded on the CPU), from the cache's Hub folder (hf://datasets/<owner>/<repo>/<path>), whose codes
are fetched first (`fetch.py`). To reproduce a cache's entry in the `teacher_forced` metrics of a run's `val_log.jsonl`, pass its
--stream-seconds, --max-frames, --batch-frames and loss weights (--first-codebook-weight,
--acoustic-ar-weight) and use --dtype float32, as training validates its fp32 weights.
"""

from __future__ import annotations

import argparse
import atexit
import json
import tempfile
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from training.core.data import streams
from training.core.data.fetch import Fetcher
from training.core.data.manifest import CacheFolder
from training.core.data.rows import Codes, load_rows
from training.core.model.losses import LossWeights, evaluate_teacher_forced
from training.core.model.model import (
    check_device,
    dtype_from_name,
    load_checkpoint_info,
    load_lm,
    run_tokenizer,
)
from training.core.paths import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_MIMI_WEIGHT,
    DEFAULT_MODEL_WEIGHT,
    repo_display_path,
    require_file,
    resolve_repo_path,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cache-dir", type=CacheFolder.parse, required=True,
                        help="A Hub folder, hf://datasets/<owner>/<repo>/<path> (manifest.py).")
    parser.add_argument("--pair-cache-dir", type=CacheFolder.parse, nargs="+", required=True,
                        help="The other direction's cache of the same rows, which times each row's source (rows.load_rows).")
    parser.add_argument(
        "--checkpoint", type=Path, help="Optional full-model .safetensors checkpoint."
    )
    parser.add_argument("--out-json", type=Path, help="Optional metrics JSON path.")
    parser.add_argument("--config-path", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--model-weight", type=Path, default=DEFAULT_MODEL_WEIGHT)
    parser.add_argument("--mimi-weight", type=Path, default=DEFAULT_MIMI_WEIGHT)
    parser.add_argument("--tokenizer", type=Path, help="Default: the one the checkpoint (else the model weight) is on (its text_tokenizer metadata), in weights/.")
    parser.add_argument("--hf-repo", default="kyutai/hibiki-zero-3b-pytorch-bf16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--dtype",
        choices=("float16", "bfloat16", "float32"),
        default="bfloat16",
        help="Model dtype.",
    )
    parser.add_argument("--batch-frames", type=int, default=4608)
    parser.add_argument(
        "--stream-seconds", type=float, nargs=2, default=list(streams.STREAM_SECONDS)
    )
    parser.add_argument("--max-frames", type=int, default=280)
    parser.add_argument("--max-batches", type=int, default=0, help="0 means every batch.")
    parser.add_argument("--audio-loss-weight", type=float, default=1.0)
    parser.add_argument("--text-loss-weight", type=float, default=1.0)
    parser.add_argument("--first-codebook-weight", type=float, default=100.0)
    parser.add_argument("--acoustic-ar-weight", type=float, default=1.0)
    parser.add_argument("--text-pad-weight", type=float, default=0.5)
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = check_device(args.device)
    dtype = dtype_from_name(args.dtype)
    torch.set_float32_matmul_precision("high")  # TF32 matmuls, as training validates

    checkpoint = require_file(args.checkpoint, "checkpoint") if args.checkpoint else None
    args.config_path = require_file(args.config_path, "config")
    if checkpoint is None:  # a checkpoint replaces the base weights, which are never read
        args.model_weight = require_file(args.model_weight, "model weight")
    args.mimi_weight = require_file(args.mimi_weight, "Mimi weight")
    args.tokenizer = run_tokenizer(args.tokenizer, checkpoint or args.model_weight)

    checkpoint_info = load_checkpoint_info(args)
    frames = streams.frame_range(args.stream_seconds)
    rows, layout, shards = load_rows([args.cache_dir], args.max_frames, args.tokenizer, args.pair_cache_dir)
    # Pinned while it scores: no fetcher on the box deletes them before it ends.
    fetcher = Fetcher(shards, [], 0, 0, shards, Path(tempfile.mkdtemp(prefix="validate-fetch-")))
    atexit.register(fetcher.close)
    silence = streams.silence_track(checkpoint_info.get_mimi(device="cpu"), frames[1], layout.dep_q)
    dataset = streams.StreamDataset(rows, Codes(shards, layout), silence, frames, streams.VALIDATION_SEED,
                                    int(checkpoint_info.lm_config["dep_q"]))
    dataloader = DataLoader(
        dataset,
        batch_sampler=dataset.batches(args.batch_frames, streams.VALIDATION_SEED),
        collate_fn=streams.collate,
        num_workers=args.num_workers,
        # Forked, as train.py's: 3.14's default forkserver would pickle every row into each worker.
        multiprocessing_context="fork" if args.num_workers else None,
    )
    print(f"Planned {len(dataset)} streams from {len(rows)} rows of {args.cache_dir}")

    lm = load_lm(checkpoint_info, checkpoint, device, dtype)
    fetcher.wait_pinned()

    weights = LossWeights(
        audio=args.audio_loss_weight,
        text=args.text_loss_weight,
        first_codebook=args.first_codebook_weight,
        text_pad=args.text_pad_weight,
        acoustic_ar=args.acoustic_ar_weight,
    )
    metrics = evaluate_teacher_forced(
        lm, dataloader, device, weights, args.max_batches
    )
    result = {
        "cache_dir": str(args.cache_dir),
        "checkpoint": repo_display_path(checkpoint) if checkpoint is not None else "",
        **metrics,
    }
    print(
        f"loss={metrics['loss']:.4f} audio={metrics['audio_loss']:.4f} "
        f"semantic={metrics['semantic_loss']:.4f} ar={metrics['acoustic_ar_loss']:.4f} "
        f"par={metrics['acoustic_par_loss']:.4f} text={metrics['text_loss']:.4f} "
        f"content={metrics['content_text_loss']:.4f} pad={metrics['pad_text_loss']:.4f} "
        f"acc={metrics['content_acc']:.3f} pad_acc={metrics['pad_acc']:.3f} "
        f"streams={metrics['streams']}"
    )
    if args.out_json:
        out_path = resolve_repo_path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"Wrote metrics -> {repo_display_path(out_path)}")


if __name__ == "__main__":
    main()
