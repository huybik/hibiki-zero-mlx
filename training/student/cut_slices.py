"""Give a phone student new depformer slices ([student-slices](../../docs/agent-memory/student-slices.md),
the slices themselves: training/core/model/slices.py).

It copies the parent student's trunk, text and input embeddings, drops its audio part (heads or
depformer), sets its target delays to the source stream's (the teacher's), and initializes the slices
as moshi initializes a depformer (`--seed`) or copies them from a model of the same slice shape
(`--audio-from`, the teacher, whose depformer at 1024 x 3 is the slices' but for its depth:
`--audio-layers` picks the layers; the last slice's codebooks 8..15 read their output linears from
the teacher's).

    python -m training.student.cut_slices --weight weights/student_heads14_cb16_final.safetensors \\
        --config-path weights/student_heads14_cb16/config.json --out-dir weights/student_slices14
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from training.core.model.slices import AUDIO_PARTS, audio_source, slices_config


def main() -> None:
    from safetensors import safe_open

    from training.core.model.model import (
        build_lm,
        load_checkpoint_info,
        save_state,
        weight_tokenizer,
    )
    from training.core.paths import (
        DEFAULT_MIMI_WEIGHT,
        DEFAULT_TOKENIZER,
        read_json,
        repo_display_path,
        require_file,
    )

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weight", type=Path, required=True, help="the parent student's weight (safetensors)")
    parser.add_argument("--config-path", type=Path, required=True, help="the parent student's config")
    parser.add_argument("--out-dir", type=Path, required=True, help="gets config.json and model.safetensors")
    parser.add_argument("--dim", type=int, default=512, help="the slices' width")
    parser.add_argument("--num-heads", type=int, default=8, help="the slices' attention heads")
    parser.add_argument("--layers", type=int, default=2, help="the slices' layers")
    parser.add_argument("--parallel", type=int, default=8, help="codebooks the last slice predicts at once")
    parser.add_argument("--seed", type=int, default=0, help="the slices' initialization")
    parser.add_argument("--audio-from", type=Path, help="copy the slices from this model's audio part (safetensors)")
    parser.add_argument("--audio-layers", help="with --audio-from, its depformer layers to copy, e.g. 0,2,5")
    args = parser.parse_args()
    if (args.audio_from is None) != (args.audio_layers is None):
        parser.error("--audio-from and --audio-layers go together")

    weight = require_file(args.weight, "parent weight")
    config = slices_config(read_json(require_file(args.config_path, "parent config")),
                           args.dim, args.num_heads, args.layers, args.parallel)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    config_path, out_weight = args.out_dir / "config.json", args.out_dir / "model.safetensors"
    config.update(moshi_name=out_weight.name, tokenizer_name=weight_tokenizer(weight))
    staged = args.out_dir / ".config.json.tmp"  # config.json only once the weight is in
    staged.write_text(json.dumps(config, indent=2) + "\n")

    with safe_open(str(weight), "pt") as f:
        metadata = dict(f.metadata() or {})
        parent = {key: f.get_tensor(key) for key in f.keys() if not key.startswith(AUDIO_PARTS)}
    dtype = parent["text_linear.weight"].dtype
    info = load_checkpoint_info(argparse.Namespace(
        hf_repo="kyutai/hibiki-zero-3b-pytorch-bf16", model_weight=weight, mimi_weight=DEFAULT_MIMI_WEIGHT,
        tokenizer=DEFAULT_TOKENIZER, config_path=staged))  # Mimi and the tokenizer are never read here
    torch.manual_seed(args.seed)
    child = build_lm(info, "cpu", dtype, load_weight=False).state_dict()
    audio = None if args.audio_from is None else audio_source(
        require_file(args.audio_from, "audio source"), [key for key in child if key.startswith(AUDIO_PARTS)],
        [int(part) for part in args.audio_layers.split(",")], args.layers)
    state = {}
    for key, tensor in child.items():
        if key.startswith(AUDIO_PARTS):
            if audio is not None:
                if audio[key].shape != tensor.shape:
                    raise ValueError(f"student {key} {tuple(tensor.shape)}, its source {tuple(audio[key].shape)}")
                tensor = audio.pop(key).to(dtype)
            state[key] = tensor.contiguous()
            continue
        if key not in parent or parent[key].shape != tensor.shape:
            raise ValueError(f"student {key} {tuple(tensor.shape)} has no parent tensor of that shape")
        state[key] = parent.pop(key).contiguous()
    if parent:
        raise ValueError(f"parent tensors the student has no place for: {sorted(parent)[:5]}")
    record = {"dim": args.dim, "num_heads": args.num_heads, "layers": args.layers,
              "parallel": args.parallel, "parent_student": metadata.get("student")}
    if args.audio_from is None:
        record["seed"] = args.seed
    else:
        record.update(audio_from=repo_display_path(args.audio_from), audio_layers=args.audio_layers)
    metadata["student_of"] = repo_display_path(weight)
    metadata["student"] = json.dumps(record)
    save_state(state, out_weight, metadata)
    staged.replace(config_path)
    audio_params = sum(t.numel() for key, t in state.items() if key.startswith(AUDIO_PARTS))
    origin = f"seed {args.seed}" if args.audio_from is None else f"from {args.audio_from.name} layers {args.audio_layers}"
    print(f"student: {len(state)} tensors, {sum(t.numel() for t in state.values()) / 1e9:.3f}B parameters "
          f"({audio_params / 1e6:.1f}M in {config['dep_q'] - args.parallel + 1} slices of {args.dim} x {args.layers}, "
          f"{origin}) -> {repo_display_path(out_weight)}, {repo_display_path(config_path)}")


if __name__ == "__main__":
    main()
