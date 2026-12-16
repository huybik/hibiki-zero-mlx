#!/usr/bin/env python
"""Full-model Hibiki-Zero SFT on multi-sentence streams, of one direction or both.

Trains every parameter from the upstream weight with fp32 masters, bf16 autocast and fused
AdamW, under a linear warmup then --schedule: cosine decay to 0 by default; `constant` holds the
peak, the stable phase of a warmup-stable-decay run, and `decay` falls from the peak to 0 as
1 - sqrt of the progress, its decay, run as a new run from one of the constant run's pairs (its
model as --model-weight, its AdamW moments as --optimizer-state). The caches are Hub folders
(hf://datasets/<owner>/<repo>/<path>): their rows are planned from the folders' manifests
(`manifest.py`) and their codes stream onto the box behind the run (`fetch.py`), so it starts in
minutes. Streams are planned once from the grounded cache rows with --seed, a block of shards at a
time (`streams.py`), and batched up to --batch-frames padded frames, one update a batch, shuffled
within their block; a block's batches start once its codes are on disk, and every epoch replays
that order. Each validation reports teacher-forced losses on a fixed, seeded stream plan
and batch order of each validation cache (so --val-batches takes a random subset of each) and translates
the rows of every --eval-pairs file free-running in one pass, sampled as `eval.py` samples, and
scores each file as its own set. By default these are FLEURS dev (real Vietnamese speech) and
held-out Common Voice and Libriheavy rows of the training data's own domain. Of the checkpoints
whose every set passes the generation health gates, the one with the highest mean chrF over the
first set of each direction (`eval_rows.selecting_sets`: the first set, for a run of one) is
promoted to best_stepNNNNNN.safetensors.
With --teacher-weight (a model reading the cache's codebooks, on the same tokenizer), each token's
training loss is its KL from that frozen bf16 teacher's distribution on the same stream
(`losses.token_kl`) instead of its cross-entropy, with the same weights, where both models score
(their delays may differ, as a heads student's do): a phone student distils the model it was cut
from ([phone-student](../../docs/agent-memory/phone-student.md)). The teacher reads every codebook
of the stream, the model its own cut. Validation is unchanged.

With --palettize-bits (a phone student, or the 3B for the phone: qat-3b.md), each step trains
against the Core ML export's palettization (`training.core.model.palettize`): the forward and backward
run on the weights snapped to their k-means tables, the optimizer updates the full-precision ones,
and validation scores the palettized model; saved checkpoints hold the full-precision weights, which
`palettize` snaps for the export. --palettize-audio-bits gives the audio part other bits than the
trunk's (4-bit trunk, 6-bit slices), --palettize-ffn-bits the feed-forward weights of both (3-bit FFN under 4-bit
attention); --palettize-freeze-after N refits the tables no more after step
N, and every pair from N on holds them, which a resume and the snap read.

With --freeze-trunk only the audio part trains (the depformer, its slices or heads, their inputs
and the codebooks' output linears: `slices.AUDIO_PARTS`); the main transformer, its embeddings and
the text head keep the start model's weights, and no backward runs through them.

With --room-share S, that share of the training streams hold a room's noise in their source
wherever nobody speaks (the lead, the gaps between sentences, after the last), instead of digital
silence, as GRPO's streams do (`rooms.run_rooms`, from the noise bank in --bank-dir); the targets
keep their silence there, so the model learns to stay quiet in a room, as a phone's microphone hears
one between sentences. Validation keeps digital silence, so its losses compare across runs
([noisy-source](../../docs/agent-memory/noisy-source.md#rooms)).

A model with the direction toggle (`direction.py`, its config's `direction` table) is told each
stream's direction and needs --repeat-cache-dir, caches whose targets are real speech: their clips
add repeat rows (`rows.repeat_rows`), heard in the target language and said back, so only the
toggle tells the model whether to translate. The table trains at --condition-lr. Validation adds a
`<set>/repeat` set for each selecting set (`eval_rows.repeat_sets`): a fixed sample of its clips under the other
direction, scored against their own language's text; the repeat sets gate nothing.

With --patience N the run ends early, after N validations in a row without a clear gain: no healthy
validation whose mean chrF over its sets (the repeat sets aside) beat either the last clear gain's or
the previous validation's by --min-gain (`stale_validations`). The rate stays where it is, so a
constant-rate run trains epoch after epoch until its validations stop improving, and a restart of a
run that ended so ends again.

Checkpoint pairs (model + optimizer) are saved every --save-every steps from a pinned-memory
snapshot written by a background thread, so a save stalls training only for the copy off the
GPU. A start in an --out-dir that holds complete pairs resumes the newest one, so a preempted run
continues by running the same command again.
"""
from __future__ import annotations

import argparse
import atexit
import contextlib
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from training.core.data import streams
from training.core.data.fetch import Fetcher
from training.core.data.manifest import FRAME_RATE, CacheFolder
from training.core.data.rooms import add_room_args, run_rooms
from training.core.data.rows import Codes, load_rows
from training.core.model import bf16_adamw, direction, palettize, slices
from training.core.model.losses import LossWeights, compute_batch_losses, evaluate_teacher_forced
from training.core.model.model import (
    HostOffload,
    adam_states,
    check_device,
    fused_adamw,
    load_checkpoint_info,
    load_policy,
    load_teacher,
    require_torch_compile,
    run_tokenizer,
    seed_all,
    teacher_checkpoint_info,
)
from training.core.paths import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_MIMI_WEIGHT,
    DEFAULT_MODEL_WEIGHT,
    repo_display_path,
    require_dir,
    require_file,
    resolve_repo_path,
)
from training.core.run.checkpoints import (
    CheckpointWriter,
    append_log,
    claim_run_config,
    jsonable,
    keep_log_lines,
    load_newest_pair,
    load_optimizer_state,
    open_run,
    pair_entry,
    promote_best,
    run_revisions,
)
from training.core.run.run_files import BEST_METRIC, checkpoint_pairs
from training.core.scoring.eval_rows import REPEAT, repeat_sets, selecting_sets
from training.core.scoring.generation import load_eval_rows, validate_free_running
from training.core.scoring.metrics import score_summary
from training.sft.distill import can_chunked_distill, compute_distill_losses_chunked

# Rooms where nobody speaks (--room-share), drawn and encoded once a run. More than GRPO's 256: a
# full pass draws ~890,000 room streams, so each room's codes (its lead's above all) recur ~430
# times, not ~3,500; the encode takes minutes at the run's start.
ROOMS = 2048
# --min-gain's default, a clear gain for --patience in chrF on the mean of a validation's sets: two evaluations of
# one model's weights differ by up to ~0.7 on a mean (exposure-bias-runs.md#noise).
CLEAR_GAIN = 0.7
# A resumed run must match these run_config.json entries.
RESUME_KEYS = (
    "cache_dir",
    "pair_cache_dir",
    "repeat_cache_dir",
    "condition_lr",
    "val_cache_dir",
    "config_path",
    "model_weight",
    "teacher_config",
    "teacher_weight",
    "optimizer_state",
    "palettize_bits",
    "palettize_audio_bits",
    "palettize_ffn_bits",
    "freeze_trunk",
    "palettize_refit",
    "palettize_freeze_after",
    "bf16_adamw",
    "fp8",
    "fp8_teacher",
    "room_share",
    "mimi_weight",
    "tokenizer",
    "epochs",
    "max_steps",
    "batch_frames",
    "stream_seconds",
    "single_row_share",
    "max_frames",
    "lr",
    "schedule",
    "warmup_fraction",
    "adam_beta1",
    "adam_beta2",
    "weight_decay",
    "grad_clip",
    "audio_loss_weight",
    "text_loss_weight",
    "first_codebook_weight",
    "acoustic_ar_weight",
    "text_pad_weight",
    "val_batches",
    "eval_pairs",
    "eval_batch_size",
    "val_every",
    "save_every",
    "keep_checkpoints",
    "seed",
    "train_rows",
    "train_streams",
    "val_rows",
    "val_streams",
    "eval_rows",
    "total_steps",
    "plan",
)
LOG_LOSSES = (
    "loss",
    "audio_loss",
    "semantic_loss",
    "acoustic_loss",
    "acoustic_ar_loss",
    "acoustic_par_loss",
    "text_loss",
    "content_text_loss",
    "pad_text_loss",
)
SCHEDULES = ("cosine", "constant", "decay")  # what follows the warmup (learning_rate)


def parse_args() -> argparse.Namespace:
    # No abbreviations: h100.sh must be able to reject --out-dir.
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--cache-dir", type=CacheFolder.parse, nargs="+", action="extend", required=True,
                        help="The training caches, Hub folders (hf://datasets/<owner>/<repo>/<path>, manifest.py).")
    parser.add_argument("--curation", type=Path, help="A curation (training.curation.curate's table): the rows it leaves out of their direction are not trained (rows.load_rows).")
    parser.add_argument("--pair-cache-dir", type=CacheFolder.parse, nargs="+", action="extend", default=[], help="The other direction's caches of the training and validation rows, read only for their manifests' text, which times each row's source (rows.load_rows); not needed for caches given with --cache-dir or --val-cache-dir.")
    parser.add_argument("--repeat-cache-dir", type=CacheFolder.parse, nargs="+", action="extend", default=[], help="Caches whose targets are real speech: their clips add repeat rows to a direction-toggle model's training (rows.repeat_rows).")
    parser.add_argument(
        "--val-cache-dir", type=CacheFolder.parse, nargs="+", action="extend", required=True,
        help="Teacher-forced validation caches, each direction's: each is the others' pair (rows.load_rows).",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--config-path", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--model-weight", type=Path, default=DEFAULT_MODEL_WEIGHT)
    parser.add_argument(
        "--teacher-weight", type=Path,
        help="Distil this frozen model's per-token distributions instead of training on the targets alone.",
    )
    parser.add_argument("--teacher-config", type=Path, help="The teacher's config; default the 3B's.")
    parser.add_argument(
        "--palettize-bits", type=int, choices=(4, 6, 8),
        help="Train against the Core ML export's palettization at this many bits.",
    )
    parser.add_argument(
        "--palettize-audio-bits", type=int, choices=(4, 6, 8),
        help="The audio part's palettization bits (the depformer, its slices or heads), if not --palettize-bits.",
    )
    parser.add_argument(
        "--palettize-ffn-bits", type=int, choices=(3, 4, 6, 8),
        help="The SwiGLU feed-forward weights' palettization bits, the trunk's and the depformer's "
        "(palettize.FFN), if not their part's.",
    )
    parser.add_argument(
        "--palettize-refit", type=int, default=100,
        help="Refit the palettization tables every this many steps; must divide --save-every.",
    )
    parser.add_argument(
        "--palettize-freeze-after", type=int,
        help="Refit the tables no more after this step (a multiple of --palettize-refit), so the weights "
        "settle on fixed entries before the snap.",
    )
    parser.add_argument(
        "--freeze-trunk", action="store_true",
        help="Train only the audio part (slices.AUDIO_PARTS): the main transformer, its embeddings "
        "and the text head keep the start model's weights.",
    )
    parser.add_argument(
        "--park-states", action="store_true",
        help="Park AdamW's states and the teacher in pinned host memory while validation translates "
        "free-running, which reads neither: the heads student's validation on a 32 GB card.",
    )
    parser.add_argument(
        "--grad-checkpoint", action="store_true",
        help="Checkpoint main transformer and depformer layers during training to cut activation "
        "memory (~6-8x smaller activations for ~20-25%% more compute).",
    )
    parser.add_argument(
        "--grad-checkpoint-layers", type=int, default=0, metavar="N",
        help="With --grad-checkpoint, checkpoint the first N main transformer layers plus the "
        "depformer; 0 checkpoints all main and depformer layers.",
    )
    parser.add_argument(
        "--bf16-adamw", action="store_true",
        help="All-GPU bf16 weights, gradients and AdamW moments with fused Triton stochastic "
        "rounding and fused gradient clipping (1D norms/scales stay fp32): 8 bytes/param instead "
        "of 16, fitting full 3B SFT on a 32 GB RTX 5090.",
    )
    parser.add_argument(
        "--fp8", action="store_true",
        help="Rowwise FP8 (E4M3 via torch._scaled_mm) on the main transformer's linears, and a "
        "depformer's (its slices') and their depformer_in, for Blackwell (RTX 5090 / RTX PRO 6000) "
        "speedup; the output linears stay bf16.",
    )
    parser.add_argument(
        "--fp8-teacher", choices=("none", "all"), default="none",
        help="'all' pre-quantizes the frozen teacher's main-transformer and depformer linears once "
        "to rowwise E4M3 FP8; text_linear and the audio output linears stay bf16.",
    )
    add_room_args(parser, 0.0)
    parser.add_argument("--mimi-weight", type=Path, default=DEFAULT_MIMI_WEIGHT)
    parser.add_argument("--tokenizer", type=Path, help="Default: the one the model weight is on (its text_tokenizer metadata), in weights/.")
    parser.add_argument("--hf-repo", default="kyutai/hibiki-zero-3b-pytorch-bf16")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=0, help="0 trains all epochs.")
    parser.add_argument(
        "--patience", type=int, default=0,
        help="End the run after this many validations in a row without a clear gain (stale_validations); "
             "0 trains every step.",
    )
    parser.add_argument(
        "--min-gain", type=float, default=CLEAR_GAIN,
        help="The chrF a validation's mean must gain over the last gain's or the previous validation's to count "
             "as one for --patience.",
    )
    parser.add_argument(
        "--batch-frames", type=int, default=4608,
        help="Padded frames per batch (streams x frames), one update each; an 80 GB card fits 4,608 at once.",
    )
    parser.add_argument(
        "--stream-seconds",
        type=float,
        nargs=2,
        default=list(streams.STREAM_SECONDS),
        metavar=("MIN", "MAX"),
        help="Each stream's length is drawn from this range.",
    )
    parser.add_argument(
        "--single-row-share", type=float, default=streams.SINGLE_ROW_STREAMS,
        help="The share of training streams that hold one row, the source ending after it as an app's turn "
             "ends; validation streams keep the default, so their losses compare across runs.",
    )
    parser.add_argument(
        "--max-frames", type=int, default=280, help="Cache rows longer than this are dropped."
    )
    parser.add_argument(
        "--lr", type=float, default=2.25e-6,
        help="Peak learning rate. 2.25e-6 is round 4's 3e-6 at 8,192-frame batches times "
        "sqrt(4,608 / 8,192), Adam's square-root rule for the smaller batch.",
    )
    parser.add_argument(
        "--condition-lr", type=float, default=1e-4,
        help="Peak learning rate of the direction table (direction.py), on --lr's warmup and schedule: "
        "its projection starts at zero, and at the model's rate it would take thousands of updates to matter.",
    )
    parser.add_argument(
        "--warmup-fraction", type=float, default=0.05, help="Share of steps warming up linearly."
    )
    parser.add_argument(
        "--schedule", choices=SCHEDULES, default="cosine",
        help="After the warmup: cosine to 0; constant at the peak (warmup-stable-decay's stable "
        "phase); decay from the peak to 0 as 1 - sqrt(progress) (its decay, from a pair of the stable run).",
    )
    parser.add_argument(
        "--optimizer-state", type=Path,
        help="A pair's trainer_stepNNNNNN.pt whose model is --model-weight, beside it under its "
        "own name: a new run continues its AdamW moments, as a decay branched from a constant run does.",
    )
    parser.add_argument("--adam-beta1", type=float, default=0.9)
    parser.add_argument("--adam-beta2", type=float, default=0.95)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--audio-loss-weight", type=float, default=1.0)
    parser.add_argument("--text-loss-weight", type=float, default=1.0)
    parser.add_argument(
        "--first-codebook-weight",
        type=float,
        default=100.0,
        help="Weight of audio codebook 0 against each acoustic codebook.",
    )
    parser.add_argument(
        "--acoustic-ar-weight",
        type=float,
        default=1.0,
        help="Weight of autoregressive acoustic codebooks (cb 1..7 on slices14) against each "
        "parallel acoustic codebook (cb 8..15).",
    )
    parser.add_argument(
        "--text-pad-weight", type=float, default=0.5, help="Weight of a text PAD against a word."
    )
    parser.add_argument("--val-every", type=int, default=9000)
    parser.add_argument("--val-batches", type=int, default=0, help="0 validates every batch.")
    parser.add_argument(
        "--eval-pairs",
        type=Path,
        nargs="+",
        default=[
            Path("data/eval/fleurs-vi/dev.jsonl"),
            Path("data/eval/en-vi-val/cv27.jsonl"),
            Path("data/eval/en-vi-val/libriheavy.jsonl"),
        ],
        help="Pairs files (training.tranche.eval_sets) translated free-running at each validation, "
        "each scored as its own set; the first of each direction selects the checkpoint (their mean chrF).",
    )
    # bf16 at batch 64 decodes FLEURS dev with an 8 s tail in ~1,750 steps of ~22 ms on the H100.
    parser.add_argument("--eval-batch-size", type=int, default=64)
    # Frequent saves bound the work a preemption loses; the snapshot stalls training ~0.6 s.
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--keep-checkpoints", type=int, default=2)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=4, help="Stream-assembly workers.")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    for name in ("epochs", "batch_frames", "max_frames", "eval_batch_size"):
        if getattr(args, name) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    for name in ("max_steps", "patience", "min_gain", "grad_checkpoint_layers", "grad_clip", "val_every", "val_batches",
                 "save_every"):
        if getattr(args, name) < 0:
            raise ValueError(f"--{name.replace('_', '-')} must be non-negative")
    if args.patience and not args.val_every:
        raise ValueError("--patience counts validations: it needs --val-every")
    if args.grad_checkpoint_layers and not args.grad_checkpoint:
        raise ValueError("--grad-checkpoint-layers needs --grad-checkpoint")
    if args.keep_checkpoints < 0:
        raise ValueError("--keep-checkpoints must be non-negative")
    if len(set(args.val_cache_dir)) != len(args.val_cache_dir):
        raise ValueError("--val-cache-dir names a cache twice")
    shortest, longest = args.stream_seconds
    if not 0 < shortest <= longest:
        raise ValueError("--stream-seconds needs 0 < MIN <= MAX")
    if not 0 <= args.warmup_fraction < 1:
        raise ValueError("--warmup-fraction must be in [0, 1)")
    if args.teacher_config is not None and args.teacher_weight is None:
        raise ValueError("--teacher-config needs --teacher-weight")
    if args.fp8_teacher != "none" and args.teacher_weight is None:
        raise ValueError("--fp8-teacher needs --teacher-weight")
    if args.acoustic_ar_weight <= 0:
        raise ValueError("--acoustic-ar-weight must be positive")
    if not 0 <= args.room_share <= 1:
        raise ValueError("--room-share must be in [0, 1]")
    if not 0 <= args.single_row_share <= 1:
        raise ValueError("--single-row-share must be in [0, 1]")
    if args.schedule == "decay" and (args.optimizer_state is None or args.warmup_fraction):
        raise ValueError("--schedule decay continues a constant run's pair: it needs "
                         "--optimizer-state and --warmup-fraction 0")
    # A resumed pair must sit on a refit step, so it gets the tables its run had.
    if args.palettize_bits and (args.palettize_refit <= 0 or not args.save_every
                                or args.save_every % args.palettize_refit):
        raise ValueError("--palettize-refit must be positive and divide a positive --save-every")
    if (args.palettize_audio_bits or args.palettize_ffn_bits
            or args.palettize_freeze_after is not None) and not args.palettize_bits:
        raise ValueError("--palettize-audio-bits, --palettize-ffn-bits and --palettize-freeze-after need "
                         "--palettize-bits")
    # The freeze lands on a refit step, so every pair from it on holds the tables it fit.
    if args.palettize_freeze_after is not None and (
            args.palettize_freeze_after <= 0 or args.palettize_freeze_after % args.palettize_refit):
        raise ValueError("--palettize-freeze-after must be a positive multiple of --palettize-refit")
    # Best-model promotion hard-links the checkpoint saved at the validation step.
    if args.val_every and (not args.save_every or args.val_every % args.save_every):
        raise ValueError("--val-every must be a multiple of a positive --save-every")
    require_torch_compile()


def learning_rate(
    step: int, peak: float, warmup_steps: int, total_steps: int, schedule: str = "cosine"
) -> float:
    """Linear warmup to `peak`, then `schedule` towards `total_steps`: `cosine` decays to 0
    (moshi-finetune's OneCycle shape, without its momentum cycling); `constant` holds the peak;
    `decay` falls to 0 as 1 - sqrt(progress), the cooldown that matched cosine in Hägele et al.
    2024 (arXiv 2405.18392). `step` counts updates from 0."""
    if step < warmup_steps:
        return peak * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    if schedule == "constant":
        return peak
    if schedule == "decay":
        return peak * (1 - math.sqrt(progress))
    return peak * 0.5 * (1 + math.cos(math.pi * progress))


def stale_validations(items: list[dict[str, Any]], min_gain: float) -> int:
    """How many validations in a row, to the last of `items` (val_log.jsonl's, in order), brought no
    clear gain: a healthy validation whose mean chrF over its free-running sets, the repeat sets
    aside, is at least `min_gain` above either the last such validation's or the one just before's
    (user, 2026-12-06: "apply both rule, either fires should reset the count"). The first healthy
    one is a gain. The last gain's catches a steady climb under `min_gain` a validation; the one
    before's, a recovery from a dip that has yet to pass the last gain."""
    reference = previous = None
    stale = 0
    for item in items:
        sets = [metrics for name, metrics in item["free_running"].items() if not name.endswith(REPEAT)]
        mean = sum(float(metrics["chrf"]) for metrics in sets) / len(sets)
        gained = reference is None or mean >= min(reference, previous) + min_gain
        if all(metrics["health_eligible"] for metrics in sets) and gained:
            reference, stale = mean, 0
        else:
            stale += 1
        previous = mean
    return stale


def main() -> None:
    # Validation builds and frees a bf16 model and generation caches between training steps;
    # expandable segments keep the freed memory reusable, and exact pinned blocks above 1 MB save
    # ~5-7 GiB of host RAM on CheckpointWriter and HostOffload.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True,pinned_max_round_threshold_mb:1")
    args = parse_args()
    validate_args(args)
    seed_all(args.seed)

    device = check_device("cuda")
    torch.set_float32_matmul_precision("high")

    args.config_path = require_file(args.config_path, "config")
    args.model_weight = require_file(args.model_weight, "upstream model weight")
    args.mimi_weight = require_file(args.mimi_weight, "Mimi weight")
    args.tokenizer = run_tokenizer(args.tokenizer, args.model_weight)
    args.eval_pairs = [require_file(path, "evaluation pairs") for path in args.eval_pairs]
    if args.room_share > 0:
        require_dir(args.bank_dir / "RIRS_NOISES", "noise bank (augment.fetch_bank)")

    out_dir = resolve_repo_path(args.out_dir)
    resuming, best_state = open_run(out_dir)
    if args.optimizer_state is not None:  # read only at the start: a resume has its own pairs
        args.optimizer_state = (resolve_repo_path(args.optimizer_state) if resuming
                                else require_file(args.optimizer_state, "optimizer state"))

    checkpoint_info = load_checkpoint_info(args)
    if args.acoustic_ar_weight != 1.0 and checkpoint_info.audio_heads != slices.KIND:
        raise ValueError("--acoustic-ar-weight weights a slices student's autoregressive codebooks")
    codebooks = int(checkpoint_info.lm_config["dep_q"])  # a stream's, fewer for a phone student
    # A table without repeat rows is ignored (direction.py), and repeat rows without it can't be told apart.
    toggled = direction.toggled(checkpoint_info.lm_config)
    if toggled != bool(args.repeat_cache_dir):
        raise ValueError("a direction-toggle model (direction.py) trains with --repeat-cache-dir, and only it does")
    teacher_info = None if args.teacher_weight is None else teacher_checkpoint_info(args)
    frames = streams.frame_range(args.stream_seconds)
    curation = require_file(args.curation, "curation") if args.curation is not None else None
    # Every cache folder listed at the commits the run started at (run_config.json's revisions).
    revisions = run_revisions(out_dir, resuming, args.cache_dir + args.pair_cache_dir + args.repeat_cache_dir
                              + args.val_cache_dir)
    rows, layout, shards = load_rows(args.cache_dir, args.max_frames, args.tokenizer, args.pair_cache_dir, curation,
                                     args.repeat_cache_dir, revisions)
    # On the CPU in float32, so every machine and resume encodes the same silence (up to a rare
    # near-tie in a residual code); at the cache's codebooks, which streams are assembled at.
    # Keep Mimi on CPU during training (~0.4 GiB saved on 32 GB cards); move to GPU only for
    # room encoding and free-running validation.
    mimi = checkpoint_info.get_mimi(device="cpu")
    silence = streams.silence_track(mimi, frames[1], layout.dep_q)
    # A teacher reads the whole stream; the model's rows are cut from each batch on the GPU.
    student_rows = None
    if teacher_info is not None:
        if int(teacher_info.lm_config["dep_q"]) != layout.dep_q:
            raise ValueError(f"the teacher must read the cache's {layout.dep_q} codebooks a stream")
        student_rows = torch.tensor(streams.model_rows(layout, codebooks), device=device)
    if args.room_share > 0:
        mimi.to(device)
    rooms = run_rooms(args, mimi, silence, ROOMS)
    if args.room_share > 0:
        mimi.to("cpu")
        torch.cuda.empty_cache()
    dataset = streams.StreamDataset(
        rows, Codes(shards, layout), silence, frames, args.seed, layout.dep_q if teacher_info else codebooks,
        rooms, args.room_share, args.single_row_share,
    )
    batches = dataset.batches(args.batch_frames, args.seed)
    batch_blocks = [int(dataset.stream_block[batch[0]]) for batch in batches]
    exposure = dataset.exposure()
    print(
        f"Planned {exposure['streams']} streams from {exposure['rows']} cache rows; "
        f"stream_frames={exposure['stream_frames']:,} source_hours={exposure['source_hours']:.2f} "
        f"batches={len(batches)} in {len(dataset.blocks)} blocks of {len(shards)} shards' codes "
        f"({sum(shard.codes_bytes for shard in shards) / 1e9:.0f} GB)"
    )
    # Each validation cache is planned and scored apart, as `validate.py` scores one: a direction's
    # losses stay visible beside the other's. Its rows' pairs are in the other validation caches or
    # --pair-cache-dir (rows.load_rows). In the main process: forking workers at a validation would fork the checkpoint
    # writer's thread too, and 300 batches assemble in ~3 s.
    val_loaders: dict[str, DataLoader] = {}
    val_row_counts: dict[str, int] = {}
    val_stream_counts: dict[str, int] = {}
    val_shards = []
    for val_cache_dir in args.val_cache_dir:
        name = str(val_cache_dir)
        val_rows, val_layout, val_shards_here = load_rows([val_cache_dir], args.max_frames, args.tokenizer,
                                                          args.val_cache_dir + args.pair_cache_dir, revisions=revisions)
        if val_layout != layout:
            raise RuntimeError(f"Validation layout {val_layout} of {name} differs from training {layout}")
        val_shards += val_shards_here
        val_dataset = streams.StreamDataset(val_rows, Codes(val_shards_here, layout), silence, frames,
                                            streams.VALIDATION_SEED, codebooks)
        val_loaders[name] = DataLoader(
            val_dataset,
            batch_sampler=val_dataset.batches(args.batch_frames, streams.VALIDATION_SEED),
            collate_fn=streams.collate,
        )
        val_row_counts[name], val_stream_counts[name] = len(val_rows), len(val_dataset)
        print(f"Planned {len(val_dataset)} validation streams from {len(val_rows)} rows of {name}")
    # Checkpoints are selected on free-running translation, sampled as eval.py samples. The sets
    # share batches, so one pass translates them all.
    eval_sets, eval_rows = load_eval_rows(args.eval_pairs)
    selecting = selecting_sets(eval_sets, eval_rows)
    if toggled:
        repeat_names, repeats = repeat_sets(selecting, eval_rows)
        eval_sets, eval_rows = eval_sets + repeat_names, eval_rows + repeats
    print(
        f"Validation translates {len(eval_rows)} rows of {', '.join(eval_sets)}; "
        f"{', '.join(selecting)} select the checkpoint"
    )

    batches_per_epoch = len(batches)
    total_steps = args.max_steps or batches_per_epoch * args.epochs
    # A finished run stops before loading the model, so a boot hook that retries the run until it
    # succeeds ends here.
    pairs = checkpoint_pairs(out_dir)
    if pairs:
        last = pairs[-1][0]
        logged = keep_log_lines(out_dir / "val_log.jsonl", last)
        if last in {int(item["step"]) for item in logged}:
            if last == total_steps:
                print(f"The run finished at step {total_steps}")
                return
            if args.patience and stale_validations(logged, args.min_gain) >= args.patience:
                print(f"The run ended at step {last}: {args.patience} validations without a clear gain")
                return
    warmup_steps = round(total_steps * args.warmup_fraction)
    weights = LossWeights(
        audio=args.audio_loss_weight,
        text=args.text_loss_weight,
        first_codebook=args.first_codebook_weight,
        text_pad=args.text_pad_weight,
        acoustic_ar=args.acoustic_ar_weight,
    )
    run_config = {key: jsonable(value) for key, value in vars(args).items()}
    run_config.update(
        {
            # The plan, its batches' order included, which a resume must replay.
            "plan": streams.plan_digest(dataset, np.concatenate(batches), [len(batch) for batch in batches]),
            "revisions": revisions,
            "blocks": len(dataset.blocks),
            "train_rows": exposure["rows"],
            "train_streams": exposure["streams"],
            "total_steps": total_steps,
            "batches_per_epoch": batches_per_epoch,
            "warmup_steps": warmup_steps,
            "stream_frames": list(frames),
            "frame_bucket": streams.FRAME_BUCKET,
            "best_metric": BEST_METRIC,
            "val_rows": val_row_counts,
            "val_streams": val_stream_counts,
            "eval_rows": len(eval_rows),
        }
    )
    # Before the model loads: a resume with other arguments or data stops here, in seconds.
    claim_run_config(out_dir, run_config, RESUME_KEYS, resuming)
    # The codes stream in from here, while the model loads: position p is block p mod blocks of
    # epoch p // blocks, from the resumed step's to the last step's.
    blocks_per_epoch = len(dataset.blocks)

    def position(step: int) -> int:
        epoch, index = divmod(step, batches_per_epoch)
        return epoch * blocks_per_epoch + batch_blocks[index]

    end_position = position(total_steps - 1) + 1
    start_position = end_position if (pairs and pairs[-1][0] >= total_steps) else position(pairs[-1][0] if pairs else 0)
    fetcher = Fetcher(shards, dataset.blocks, start_position, end_position, val_shards, out_dir)
    atexit.register(fetcher.close)

    print(f"Loading the start model from {repo_display_path(args.model_weight)}")
    lm = load_policy(checkpoint_info, device, bf16_adamw_mode=args.bf16_adamw)
    if args.grad_checkpoint:
        lm.transformer.checkpointing = True
        lm.transformer.checkpoint_layers = args.grad_checkpoint_layers
        ckpt_dep = hasattr(lm.depformer, "checkpointing") and not (
            slices.is_slices(lm) and args.grad_checkpoint_layers > 0
        )
        if ckpt_dep:
            lm.depformer.checkpointing = True
        dep_note = " + depformer layers" if ckpt_dep else " (slices uncheckpointed)"
        scope = (
            f"first {args.grad_checkpoint_layers} main{dep_note}"
            if args.grad_checkpoint_layers
            else f"all main{dep_note}"
        )
        print(f"Gradient checkpointing enabled ({scope})")
    if args.fp8:
        lm.transformer.use_fp8 = True
        scope = "main transformer"
        if hasattr(lm.depformer, "layers"):  # a depformer or its slices, not a heads student's heads
            lm.depformer.use_fp8 = True
            scope += ", depformer and depformer_in"
        print(f"Rowwise FP8 enabled on {scope} linears")
    # The training forward attends causally over the whole stream (lm_training): the longest
    # padded stream must fit the attention context, checked here rather than at its first batch.
    context = lm.transformer.layers[0].self_attn.context
    longest = math.ceil(frames[1] / streams.FRAME_BUCKET) * streams.FRAME_BUCKET
    if context is not None and longest > context:
        raise ValueError(f"--stream-seconds allows {longest} frames, over the context of {context}")
    if args.freeze_trunk:
        for name, param in lm.named_parameters():
            param.requires_grad_(name.startswith(slices.AUDIO_PARTS))
    trunk_params = [p for n, p in lm.named_parameters() if p.requires_grad and not n.startswith(slices.AUDIO_PARTS)]
    audio_params = [p for n, p in lm.named_parameters() if p.requires_grad and n.startswith(slices.AUDIO_PARTS)]
    params = trunk_params + audio_params
    print(f"Trainable params: {sum(param.numel() for param in params):,}")
    # Each group's peak rate (the loop sets its rate on the schedule): the direction table's its own.
    table = {id(p) for n, p in lm.named_parameters() if n.startswith("condition_provider.")}
    groups = [{"params": [p for p in params if id(p) not in table], "peak_lr": args.lr}]
    if table_params := [p for p in params if id(p) in table]:
        groups.append({"params": table_params, "peak_lr": args.condition_lr})
    teacher = None
    if teacher_info is not None:
        print(f"Loading the teacher from {repo_display_path(args.teacher_weight)}")
        teacher = load_teacher(
            teacher_info, args.teacher_weight, device, codebooks, fp8=args.fp8_teacher == "all"
        )
    text_tokenizer = checkpoint_info.get_text_tokenizer()

    if args.bf16_adamw:
        optimizer = bf16_adamw.BF16StochasticAdamW(
            groups,
            lr=args.lr,
            betas=(args.adam_beta1, args.adam_beta2),
            weight_decay=args.weight_decay,
            seed=args.seed,
        )
    else:
        optimizer = fused_adamw(groups, args)
    autocast = torch.autocast("cuda", dtype=torch.bfloat16)
    offload = HostOffload()
    teacher_params = [] if teacher is None else list(teacher.parameters()) + list(teacher.buffers())
    use_chunked_distill = can_chunked_distill(lm, teacher)
    if use_chunked_distill:
        print(
            "Chunked linear+KL distillation enabled"
            + (" (frozen trunk: skipping text_linear and text_kl)" if args.freeze_trunk else "")
        )
    # Only the chunked path's no-grad trunk forward reads the cached FP8 weights.
    if use_chunked_distill and args.freeze_trunk and args.fp8 and not args.palettize_bits:
        from training.core.model import fp8_linear

        frozen_fp8 = fp8_linear.cache_frozen_fp8_weights(lm)
        if frozen_fp8:
            teacher_params.extend(frozen_fp8)
            print(f"Cached rowwise FP8 weights for {len(frozen_fp8) // 2} frozen student trunk linears")

    val_log_path = out_dir / "val_log.jsonl"
    log_path = out_dir / "train_log.jsonl"
    global_step = load_newest_pair(lm, optimizer, out_dir, device) if resuming else 0
    if not global_step and args.optimizer_state is not None:
        branched = load_optimizer_state(optimizer, args.optimizer_state, args.model_weight, device)
        print(f"AdamW continues from step {branched} of {repo_display_path(args.optimizer_state)}")
    palettizer = None
    if args.palettize_bits:
        palettizer = palettize.Palettizer(lm, args.palettize_bits, args.palettize_audio_bits, args.palettize_ffn_bits)
        frozen = pair_entry(out_dir, global_step, "palettize_tables") if global_step else None
        if frozen is None:
            palettizer.refit()
        else:
            palettizer.load(frozen)
        in_ffn = [args.palettize_ffn_bits is not None and palettize.FFN.fullmatch(name) is not None
                  for name in palettizer.names]
        audio = sum(bits != args.palettize_bits and not f for bits, f in zip(palettizer.bits, in_ffn, strict=True))
        ffn = sum(in_ffn)
        print(f"Palettizing {len(palettizer.params)} weights at {args.palettize_bits} bits"
              + (f", the audio part's {audio} at {args.palettize_audio_bits}" if audio else "")
              + (f", the {ffn} feed-forward ones at {args.palettize_ffn_bits}" if ffn else "")
              + (f", the tables frozen since step {args.palettize_freeze_after}" if frozen is not None else ""))
        del frozen  # its tensors map the whole trainer file, which the run's pruning deletes

    def frozen_tables(step: int) -> bool:
        return args.palettize_freeze_after is not None and step >= args.palettize_freeze_after

    def pair_extra(step: int) -> dict | None:
        """What a pair saved at `step` holds besides AdamW: a frozen run's tables."""
        return {"palettize_tables": palettizer.state()} if palettizer is not None and frozen_tables(step) else None

    def palettized():
        """The palettized weights in place for a forward and its backward, or a validation."""
        return palettizer.applied() if palettizer is not None else contextlib.nullcontext()
    # Steps already validated. A pair is saved before its validation, so a run cut short there
    # validates on resume; a replacement pod without val_log validates again.
    val_items = keep_log_lines(val_log_path, global_step)
    validated = {int(item["step"]) for item in val_items}
    keep_log_lines(log_path, global_step)
    if global_step > total_steps:
        raise RuntimeError("The run is beyond the requested stop")

    writer = CheckpointWriter(lm, optimizer, args, out_dir)

    def epoch_batches(epoch: int, offset: int):
        """The epoch's planned batches from `offset` on, each block's once its codes are on disk.
        Uses `wait_block` so DataLoader prefetching ahead never advances the eviction floor past
        blocks that workers are still reading."""
        waited = None
        for index in range(offset, batches_per_epoch):
            at = epoch * blocks_per_epoch + batch_blocks[index]
            if at != waited:
                fetcher.wait_block(at)
                waited = at
            yield batches[index]

    def training_batches(start_step: int):
        """The planned batches from `start_step` on, epoch after epoch."""
        epoch, offset = divmod(start_step, batches_per_epoch)
        while True:
            writer.wait()  # the workers fork; the writer's thread must not be running
            # Forked, not Python 3.14's default forkserver, which would pickle the dataset into each
            # worker: every row, ~6 million for the two-way run, four times.
            yield from DataLoader(
                dataset,
                batch_sampler=epoch_batches(epoch, offset),
                collate_fn=streams.collate,
                num_workers=args.num_workers,
                pin_memory=True,
                multiprocessing_context="fork" if args.num_workers else None,
            )
            epoch, offset = epoch + 1, 0

    data_iter = training_batches(global_step)

    def empty_log() -> dict[str, Any]:
        return {
            "losses": {key: 0.0 for key in LOG_LOSSES},
            "steps": 0,
            "audio_tokens": 0,
            "text_tokens": 0,
            "streams": 0,
            "stream_frames": 0,
            "padded_frames": 0,
            "source_frames": 0,
            "min_batch": math.inf,
            "max_batch": 0,
            "max_frames": 0,
            "grad_norm": 0.0,
            "trunk_grad_norm": 0.0,
            "audio_grad_norm": 0.0,
            "clipped_steps": 0,
            "max_grad_norm": None,
            "data_seconds": 0.0,
        }

    def check_gradients(step: int) -> None:
        """Raise on a non-finite gradient norm since the last log. The losses cannot show the last
        step's update, so a save checks first: a NaN update saved at a save step would be resumed
        by every restart."""
        if log["max_grad_norm"] is not None and not math.isfinite(float(log["max_grad_norm"])):
            raise RuntimeError(f"Non-finite gradient norm by step {step}")

    log = empty_log()
    last_log_time = time.time()

    def run_validation(step: int) -> None:
        nonlocal best_state, last_log_time
        fetcher.wait_pinned()  # fetched first, and never dropped
        started = time.time()
        # The next step zeroes the gradients anyway; freed now, they leave room for generation.
        optimizer.zero_grad(set_to_none=True)
        with palettized():  # a palettizing run scores the model it would export
            teacher_forced = {
                name: evaluate_teacher_forced(lm, loader, device, weights, args.val_batches)
                for name, loader in val_loaders.items()
            }
            # On a bf16 copy of the model, in the room the gradients freed above, and with
            # --park-states AdamW's states and the teacher.
            if args.park_states:
                offload.to_host(adam_states(optimizer) + teacher_params)
            mimi.to(device)
            try:
                free_running = validate_free_running(
                    lm, checkpoint_info, mimi, text_tokenizer, eval_rows, eval_sets,
                    args.eval_batch_size, out_dir / "eval" / f"step{step:06d}", args.seed,
                )
            finally:
                mimi.to("cpu")
                torch.cuda.empty_cache()
            offload.to_device()
        healthy = all(metrics["health_eligible"] for name, metrics in free_running.items()
                      if not name.endswith(REPEAT))
        for name, losses in teacher_forced.items():
            print(
                f"val step={step} {name} loss={losses['loss']:.4f} "
                f"semantic={losses['semantic_loss']:.4f} "
                f"ar={losses['acoustic_ar_loss']:.4f} par={losses['acoustic_par_loss']:.4f} "
                f"content={losses['content_text_loss']:.4f} "
                f"acc={losses['content_acc']:.3f} pad_acc={losses['pad_acc']:.3f}"
            )
        print(f"val step={step} health={'pass' if healthy else 'fail'}")
        for name, metrics in free_running.items():
            print(f"val step={step} {name} {score_summary(metrics)}")
        # chrF weighs recall, so overlong output barely lowers it: the gates come first. Promotion
        # links the step's model file, so its write must be done, and precedes the log line,
        # which marks the step done for a resume.
        if healthy:
            writer.wait()
            chrf = sum(float(free_running[name]["chrf"]) for name in selecting) / len(selecting)
            best_state = promote_best(step, chrf, out_dir, best_state)
        seconds = time.time() - started
        item = {
            "step": step,
            "seconds": seconds,
            "teacher_forced": teacher_forced,
            "free_running": free_running,
        }
        append_log(val_log_path, item)
        val_items.append(item)
        validated.add(step)
        print(f"val step={step} took {seconds:.0f} s")
        last_log_time += seconds  # the next train-log line times training steps only

    resumed_at_validation = args.val_every and global_step % args.val_every == 0
    if global_step and resumed_at_validation and global_step not in validated:
        run_validation(global_step)

    def patience_spent() -> bool:
        return bool(args.patience) and stale_validations(val_items, args.min_gain) >= args.patience

    while global_step < total_steps and not patience_spent():
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(global_step, group["peak_lr"], warmup_steps, total_steps, args.schedule)
        lr_value = optimizer.param_groups[0]["lr"]
        optimizer.zero_grad(set_to_none=True)
        fetch_started = time.time()
        batch = next(data_iter)
        log["data_seconds"] += time.time() - fetch_started  # the wait for the stream workers
        fetcher.advance(position(global_step))
        codes = batch["codes"].to(device=device, non_blocking=True)
        batch_size, frames_padded = int(codes.shape[0]), int(codes.shape[-1])
        teacher_conditions = None if teacher is None else direction.conditions(teacher, batch["directions"])
        student_codes = codes if student_rows is None else codes.index_select(1, student_rows)
        with palettized():  # the straight-through estimator: gradients at the palettized weights
            if use_chunked_distill:
                with autocast:
                    losses = compute_distill_losses_chunked(
                        lm,
                        teacher,
                        student_codes,
                        codes,
                        direction.conditions(lm, batch["directions"]),
                        teacher_conditions,
                        weights,
                        freeze_trunk=args.freeze_trunk,
                    )
            else:
                teacher_output = None
                if teacher is not None:
                    with torch.no_grad(), autocast:
                        teacher_output = teacher(codes, condition_tensors=teacher_conditions)
                with autocast:
                    losses = compute_batch_losses(
                        lm, student_codes, direction.conditions(lm, batch["directions"]), weights,
                        teacher=teacher_output,
                    )
                teacher_output = None  # the loss's graph keeps what its backward needs
            losses["loss"].backward()
        step_losses = {key: value.detach() for key, value in losses.items()}
        del losses
        for key in LOG_LOSSES:
            log["losses"][key] += step_losses[key]
        log["audio_tokens"] += step_losses["semantic_n"] + step_losses["acoustic_n"]
        log["text_tokens"] += step_losses["content_n"] + step_losses["pad_n"]
        del step_losses

        trunk_grads = [p.grad for p in trunk_params if p.grad is not None]
        audio_grads = [p.grad for p in audio_params if p.grad is not None]
        trunk_norm = torch.nn.utils.get_total_norm(trunk_grads) if trunk_grads else None
        audio_norm = torch.nn.utils.get_total_norm(audio_grads) if audio_grads else None
        del trunk_grads, audio_grads
        if trunk_norm is not None and audio_norm is not None:
            grad_norm = torch.hypot(trunk_norm.float(), audio_norm.float())
        elif audio_norm is not None:
            grad_norm = audio_norm.float()
        elif trunk_norm is not None:
            grad_norm = trunk_norm.float()
        else:
            grad_norm = torch.zeros((), device=device, dtype=torch.float32)

        if args.bf16_adamw:
            if args.grad_clip > 0:
                clip_coef = (args.grad_clip / (grad_norm + 1e-6)).clamp(max=1.0)
            else:
                clip_coef = None
            optimizer.step(clip_coef=clip_coef)
        else:
            if args.grad_clip > 0:
                # The clip inside fused AdamW: its grad_scale (GradScaler's hook) divides each gradient as the
                # kernel reads it, clip_grads_with_norm_'s coefficient without a pass of its own over the gradients
                # (8.7 ms of a 260 ms step on the H100, sft-speed.md).
                optimizer.grad_scale = ((grad_norm + 1e-6) / args.grad_clip).clamp(min=1.0)
            optimizer.step()
        global_step += 1
        # On the last step too: its validation and the snapped export then share one fit. Not past a freeze.
        if palettizer is not None and (global_step % args.palettize_refit == 0 or global_step == total_steps) \
                and (args.palettize_freeze_after is None or global_step <= args.palettize_freeze_after):
            palettizer.refit()

        # Summed on the GPU, as the losses are: checked and logged without a sync per step.
        grad_norm = grad_norm.detach()
        log["grad_norm"] += grad_norm
        if trunk_norm is not None:
            log["trunk_grad_norm"] += trunk_norm.detach()
        if audio_norm is not None:
            log["audio_grad_norm"] += audio_norm.detach()
        if args.grad_clip > 0:
            log["clipped_steps"] += (grad_norm > args.grad_clip).to(torch.int64)
        previous_max = log["max_grad_norm"]
        log["max_grad_norm"] = (
            grad_norm if previous_max is None else torch.maximum(previous_max, grad_norm)
        )
        log["steps"] += 1
        log["streams"] += batch_size
        log["stream_frames"] += int(batch["frames"].sum())
        log["padded_frames"] += batch_size * frames_padded
        log["source_frames"] += int(batch["source_frames"].sum())
        log["min_batch"] = min(log["min_batch"], batch_size)
        log["max_batch"] = max(log["max_batch"], batch_size)
        log["max_frames"] = max(log["max_frames"], frames_padded)

        if args.log_every and global_step % args.log_every == 0:
            steps = log["steps"]
            means = {key: float(value) / steps for key, value in log["losses"].items()}
            if not math.isfinite(means["loss"]):
                raise RuntimeError(f"Non-finite loss by step {global_step}")
            check_gradients(global_step)
            if writer.error is not None:
                writer.wait()  # raises the failed write now, not at the next save
            now = time.time()
            item = {
                "epoch": (global_step - 1) // batches_per_epoch + 1,
                "step": global_step,
                **means,
                "audio_tokens": int(log["audio_tokens"]),
                "text_tokens": int(log["text_tokens"]),
                "streams": log["streams"],
                "stream_frames": log["stream_frames"],
                "padded_frames": log["padded_frames"],
                "source_hours": log["source_frames"] / FRAME_RATE / 3600,
                "min_batch_size": int(log["min_batch"]),
                "max_batch_size": log["max_batch"],
                "max_padded_frames": log["max_frames"],
                "sec_per_step": (now - last_log_time) / steps,
                "data_sec_per_step": log["data_seconds"] / steps,
                "log_steps": steps,
                "lr": lr_value,
                "grad_norm": float(log["grad_norm"]) / steps,
                "trunk_grad_norm": float(log["trunk_grad_norm"]) / steps,
                "audio_grad_norm": float(log["audio_grad_norm"]) / steps,
                "clipped_frac": float(log["clipped_steps"]) / steps,
                "max_grad_norm": float(log["max_grad_norm"]),
            }
            append_log(log_path, item)
            print(
                f"step={global_step} loss={item['loss']:.4f} "
                f"audio={item['audio_loss']:.4f} (sem={item['semantic_loss']:.3f} "
                f"ar={item['acoustic_ar_loss']:.3f} par={item['acoustic_par_loss']:.3f}) "
                f"text={item['text_loss']:.4f} "
                f"B={item['streams'] / steps:.1f} T<={item['max_padded_frames']} "
                f"lr={item['lr']:.1e} grad_norm={item['grad_norm']:.3f} "
                f"s/step={item['sec_per_step']:.3f} data={item['data_sec_per_step']:.3f}"
            )
            log = empty_log()
            last_log_time = now

        if args.save_every and global_step % args.save_every == 0:
            check_gradients(global_step)
            writer.save(global_step, pair_extra(global_step))
        if args.val_every and global_step % args.val_every == 0:
            run_validation(global_step)

    check_gradients(global_step)
    writer.save(global_step, pair_extra(global_step))
    if global_step not in validated:
        run_validation(global_step)
    writer.wait()
    if global_step < total_steps:
        print(f"Ended at step {global_step}: {args.patience} validations without a clear gain")
    print(
        f"Saved final full-model checkpoint at step {global_step} "
        f"in {repo_display_path(out_dir)}"
    )


if __name__ == "__main__":
    main()
