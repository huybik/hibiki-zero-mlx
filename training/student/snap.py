"""Snap a checkpoint onto its palettization tables, the ones its next training step would use, or a run's
frozen tables (`--tables`), so it exports to Core ML without loss
([phone-student](../../docs/agent-memory/phone-student.md#palettization); the tables:
training/core/model/palettize.py).

    python -m training.student.snap --weight runs/RUN/best_stepNNNNNN.safetensors \\
        --bits 4 [--audio-bits 6] [--ffn-bits 3] [--tables runs/RUN/trainer_stepNNNNNN.pt] \\
        --out weights/NAME_pal4_6.safetensors
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import torch

from training.core.model.palettize import GROUP_ROWS, exported, fit, palettized, part_bits, snap


def main() -> None:
    from training.core.model.model import save_state
    from training.core.paths import repo_display_path, require_file, resolve_repo_path

    parser = argparse.ArgumentParser(description="Snap a checkpoint onto its palettization tables.")
    parser.add_argument("--weight", type=Path, required=True)
    parser.add_argument("--bits", type=int, choices=(4, 6, 8), required=True)
    parser.add_argument("--audio-bits", type=int, choices=(4, 6, 8), help="the audio part's, if not --bits")
    parser.add_argument("--ffn-bits", type=int, choices=(3, 4, 6, 8),
                        help="the feed-forward weights' (palettize.FFN), if not their part's")
    parser.add_argument("--tables", type=Path, help="a trainer pair of a run that froze its tables: snap onto those")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    weight = require_file(args.weight, "checkpoint")
    from safetensors import safe_open

    with safe_open(str(weight), framework="pt") as handle:
        metadata = dict(handle.metadata() or {})
        state = {key: handle.get_tensor(key) for key in handle.keys()}
    frozen = None
    if args.tables is not None:
        pair = torch.load(require_file(args.tables, "trainer pair"), map_location="cpu", mmap=True, weights_only=False)
        frozen = pair.get("palettize_tables")
        if frozen is None:
            raise ValueError(f"{args.tables} holds no frozen tables (--palettize-freeze-after)")
        # The tables are the ones the run trained on from its freeze on; a checkpoint before it trained on others.
        after = int(pair["args"]["palettize_freeze_after"])
        step = re.search(r"step(\d+)", weight.name)
        if step is None or int(step[1]) < after:
            raise ValueError(f"{weight.name} is not a checkpoint of step {after} or later (its name's stepNNNNNN), "
                             "the steps the frozen tables are for: snap it without --tables")
    chosen = palettized(iter(state.items()))
    if frozen is not None and set(frozen) != {name for name, _ in chosen}:
        raise ValueError("the frozen tables are not this checkpoint's palettized weights")
    for name, tensor in chosen:
        on = tensor.to(args.device, copy=True)
        view = exported(name, on)
        bits = part_bits(name, args.bits, args.audio_bits, args.ffn_bits)
        tables = frozen[name].to(args.device) if frozen is not None else fit(view, bits)
        if tables.shape[1] != 1 << bits:
            raise ValueError(f"{name}'s frozen tables have {tables.shape[1]} entries, not {1 << bits}")
        view.copy_(snap(view, tables))
        state[name] = on.cpu()
    parts = f"{args.bits} bits" if args.audio_bits is None else f"{args.bits} bits trunk, {args.audio_bits} audio"
    if args.ffn_bits is not None:
        parts += f", {args.ffn_bits} feed-forward"
    metadata["palettized"] = f"{parts}, {GROUP_ROWS} rows a table" + (", frozen tables" if frozen is not None else "")
    out = resolve_repo_path(args.out)
    save_state(state, out, metadata)
    print(f"Snapped {repo_display_path(weight)} onto {parts} tables: {repo_display_path(out)}")


if __name__ == "__main__":
    main()
