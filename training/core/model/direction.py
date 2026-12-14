"""The direction toggle ([upstream-sft](../../../docs/agent-memory/upstream-sft.md#direction)): moshi's
`lut` conditioner `direction`, one entry a direction (<source>-<target>, as the caches and the
evaluation rows name them), summed into every frame's input, so the user says which way to
translate instead of the model guessing it from the voice.

A table alone is ignored (closed PRs #125/#126, [two-way](../../../docs/agent-memory/two-way.md#wrong-language)):
in every translation row the audio already tells the direction. Repeat rows (`rows.load_rows`'s
`repeat_dirs`) hear speech in the target language and say it back, so the same audio trains under
both entries with different outputs, and only the table tells the model which.

This module adds the table to a checkpoint. Its output projection starts at zero, so the model's
outputs are the checkpoint's exactly until training moves it; its 16-wide entries start random
(--seed), so the projection's first gradients are not zero. The out directory gets the parent's
config.json with the conditioner (its own weight and tokenizer named: `moshi_name`,
`tokenizer_name`) and model.safetensors, the parent's tensors and the table's, the parent's
metadata kept and `direction_of` added. Train from it with `train.py --config-path <out>/config.json
--model-weight <out>/model.safetensors`.

  python -m training.core.model.direction --weight weights/upstream_3b_vi6k.safetensors \\
      --out-dir weights/upstream_3b_vi6k_direction
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from moshi.conditioners import ConditionAttributes
from moshi.conditioners.text import TokenizedText
from safetensors import safe_open

from training.core.model.model import save_state, weight_tokenizer
from training.core.paths import DEFAULT_CONFIG_PATH, read_json, repo_display_path, require_file

DIRECTION = "direction"
DIRECTIONS = ("vi-en", "en-vi")
TABLE_DIM = 16  # each entry's width before the projection, as Hibiki's own LUT conditioner
PREFIX = f"condition_provider.conditioners.{DIRECTION}."
# Event-tracked pool of pinned int32 host buffers: each slot is reused only after its prior async
# H2D copy completes (`event.query()`), avoiding both per-step `pin_memory()` churn and wrap-around
# DMA overwrites when CPU queueing runs ahead of the GPU.
_TOKEN_POOL: list[tuple[torch.Tensor, torch.cuda.Event]] = []


def _device_tokens(ids: list[int], device: torch.device) -> torch.Tensor:
    """Transfer 1D direction indices to `device` as `[B, 1]` int32 without blocking the stream."""
    n = len(ids)
    if device.type != "cuda":
        return torch.tensor(ids, dtype=torch.int32, device=device)[:, None]
    buf = None
    slot = -1
    for i, (candidate, event) in enumerate(_TOKEN_POOL):
        if event.query():
            buf = candidate
            slot = i
            break
    if buf is None or buf.numel() < n:
        buf = torch.empty(max(n, 256), dtype=torch.int32, pin_memory=True)
    view = buf[:n]
    view.copy_(torch.tensor(ids, dtype=torch.int32))
    out = view.to(device, non_blocking=True)[:, None]
    done = torch.cuda.Event()
    done.record()
    if slot >= 0:
        _TOKEN_POOL[slot] = (buf, done)
    else:
        _TOKEN_POOL.append((buf, done))
    return out


def other(direction: str) -> str:
    """The other direction: `en-vi` for `vi-en`."""
    source, target = direction.split("-")
    return f"{target}-{source}"


def toggled(lm_config: dict[str, Any]) -> bool:
    """Whether a checkpoint's config has the direction table: its trainer (`train.py`, `grpo.py`) then
    needs repeat rows, and its evaluation the repeat sets."""
    return DIRECTION in (lm_config.get("conditioners") or {})


def has_direction(lm: Any) -> bool:
    """Whether `lm` has the direction table."""
    provider = lm.condition_provider
    return provider is not None and DIRECTION in provider.conditioners


def conditions(lm: Any, directions: list[str]) -> Any | None:
    """The condition tensors of rows or streams translated in `directions` (one each): the
    direction table's entries, computed in the model's graph, so training reaches the table through
    them. A model without the table (upstream's, a student's) gets what moshi's
    `get_condition_tensors` gives it: nothing, or None without a fuser. Every forward and generator
    of a policy or a teacher takes its conditions here."""
    provider = lm.condition_provider
    if provider is None or not provider.conditioners:
        return None if lm.fuser is None else {}
    if set(provider.conditioners) != {DIRECTION}:
        raise ValueError(f"unsupported conditioners {sorted(provider.conditioners)}")
    # moshi's NoopTokenizer would read an unknown value as the padding entry.
    if unknown := set(directions) - set(DIRECTIONS):
        raise ValueError(f"unknown directions {sorted(unknown)}, not one of {DIRECTIONS}")
    # moshi's prepare, without per-step pageable syncs or repeated pin_memory allocations: token
    # indices copy asynchronously from an event-tracked pool of pinned host buffers, and the
    # all-True mask is built directly on the device.
    conditioner = provider.conditioners[DIRECTION]
    device = conditioner.embed.weight.device
    possible = getattr(conditioner.tokenizer, "possible_values", None)
    if possible is not None:
        ids = [possible[d] for d in directions]
        tokens = _device_tokens(ids, device)
        mask = torch.ones((len(ids), 1), dtype=torch.bool, device=device)
    else:
        tokens, mask = conditioner.tokenizer(list(directions))
        if device.type == "cuda":
            tokens, mask = tokens.pin_memory(), mask.pin_memory()
        tokens = tokens.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
    return provider({DIRECTION: TokenizedText(tokens, mask)})


def direction_config(parent: dict[str, Any]) -> dict[str, Any]:
    """The parent's config with the direction table summed into every frame."""
    if parent.get("conditioners") or parent["fuser"]["sum"]:
        raise ValueError(f"the parent is already conditioned: {parent['conditioners']}, {parent['fuser']}")
    table = {"n_bins": len(DIRECTIONS), "dim": TABLE_DIM, "tokenizer": "noop", "possible_values": list(DIRECTIONS)}
    return {**parent, "conditioners": {DIRECTION: {"type": "lut", "lut": table}},
            "fuser": {**parent["fuser"], "sum": [DIRECTION]}}


def direction_state(dim: int, seed: int) -> dict[str, torch.Tensor]:
    """The table's tensors, as moshi's LUTConditioner names them: the entries (and the padding row
    moshi adds, never used: every row names its direction), the projection at zero, and the
    padding vector, zero."""
    generator = torch.Generator().manual_seed(seed)
    return {
        PREFIX + "embed.weight": torch.randn(len(DIRECTIONS) + 1, TABLE_DIM, generator=generator),
        PREFIX + "output_proj.weight": torch.zeros(dim, TABLE_DIM),
        PREFIX + "learnt_padding": torch.zeros(1, 1, dim),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weight", type=Path, required=True, help="the parent checkpoint (safetensors)")
    parser.add_argument("--config-path", type=Path, default=DEFAULT_CONFIG_PATH, help="the parent's config")
    parser.add_argument("--out-dir", type=Path, required=True, help="gets config.json and model.safetensors")
    parser.add_argument("--seed", type=int, default=0, help="the table's entries")
    args = parser.parse_args()

    weight = require_file(args.weight, "parent weight")
    config = direction_config(read_json(require_file(args.config_path, "parent config")))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    config_path, out_weight = args.out_dir / "config.json", args.out_dir / "model.safetensors"
    config.update(moshi_name=out_weight.name, tokenizer_name=weight_tokenizer(weight))  # not the parent's

    with safe_open(str(weight), "pt") as handle:
        metadata = dict(handle.metadata() or {})
        state = {key: handle.get_tensor(key) for key in handle.keys()}
    if any(key.startswith("condition_provider.") for key in state):
        raise ValueError(f"{weight} already holds conditioner tensors")
    state |= direction_state(int(config["dim"]), args.seed)
    metadata["direction_of"] = repo_display_path(weight)
    save_state(state, out_weight, metadata)
    config_path.write_text(json.dumps(config, indent=2) + "\n")  # once the weight is in
    print(f"{repo_display_path(weight)} + the direction table ({', '.join(DIRECTIONS)}) -> "
          f"{repo_display_path(out_weight)}, {repo_display_path(config_path)}")


if __name__ == "__main__":
    main()
