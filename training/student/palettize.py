"""Training against the phone's palettization
([phone-student](../../docs/agent-memory/phone-student.md#palettization)).

The Core ML export (`inference/tools/export_lm_coreml.py --bits N`) palettizes every weight of the
heads student's trunk and heads with more than 2^16 elements: k-means, one table of 2^N values for
each 16 output channels (rows of the torch weight; convert_mlx.py keeps the rows in order).
Measured on a layer used as lm_step uses it (`x @ W.T`, 2026-11-21): the tables come out
[rows / 16, 1, 2^N, 1], and a weight whose every 16 rows already hold at most 2^N values comes back
exact. So a model trained with the same tables and `snap`ped onto them exports without loss. A
slices student's depformer also holds the input tables of its slices after the first in the graph
(`depformer_emb.K`, lm_step's `sK_emb_weight`: every row but the padding one, as [dim, card]), which
the export palettizes as such a weight; `exported` gives each weight as the export sees it.

`Palettizer` puts that quantizer in train.py's step (`--palettize-bits`). Before each forward the
palettized weights become their nearest table entry; the backward's gradients at those weights
update the full-precision ones (the straight-through estimator), which come back before the
optimizer steps. The trunk (`TRUNK`: the main transformer and the text head, the export's
`lm-trunk` models) and the audio part (the depformer, its slices or heads and their inputs, the
export's `lm-depformer` or `lm-heads`) can take different bits (`--palettize-audio-bits`,
`export_lm_coreml.py --audio-bits`). The tables are refit (`fit`: entries spread as the density's
cube root, the optimal spacing of a fine scalar quantizer, then Lloyd iterations) on the
full-precision weights at the start, after every `refit` steps and after the last, so a resumed
pair, saved on a refit step, gets the tables its run had, and `python -m training.student.palettize`
snaps a saved checkpoint with the tables its next step would use (a fit is deterministic on a
device; the CLI fits on CUDA where there is one, as training does). A run that freezes its tables
(`--palettize-freeze-after`: at 4 bits a late refit moves the weights' 16 values right before the
snap) keeps them in every trainer pair from then on (`state`), and the CLI snaps onto those
(`--tables`, any such pair of the run).

    python -m training.student.palettize --weight runs/RUN/best_stepNNNNNN.safetensors \\
        --bits 4 [--audio-bits 6] [--tables runs/RUN/trainer_stepNNNNNN.pt] --out weights/NAME_pal4_6.safetensors
"""

from __future__ import annotations

import argparse
import contextlib
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch

GROUP_ROWS = 16  # export_lm_coreml's group_size: one table per 16 output channels
THRESHOLD = 1 << 16  # its weight_threshold: a weight with more elements than this is palettized
# The weights lm_step's Trunk, Heads and DepformerStep hold (the text and input embeddings stay on the host, in
# fp16; the slices' input tables after the first are in the depformer's graph).
PALETTIZED = re.compile(
    r"transformer\.layers\.\d+\..+\.weight|text_linear\.weight|depformer\.heads\.\d+\.weight"
    r"|depformer\.layers\.\d+\..+\.weight|depformer_in\.\d+\.weight|linears\.\d+\.weight"
    r"|depformer_emb\.\d+\.weight"
)
SLICE_INPUTS = re.compile(r"depformer_emb\.\d+\.weight")
# The weights the export's trunk models hold; every other palettized weight is the audio part's.
TRUNK = ("transformer.", "text_linear.")
LLOYD_ITERATIONS = 10
BINS = 1024  # the equal-count bins `fit` places its first entries by


def exported(name: str, tensor: torch.Tensor) -> torch.Tensor:
    """The weight `name` as the export palettizes it, a view of `tensor`: a slice's input table [card + 1, dim] as
    lm_step holds it, [dim, card] without the padding row (generated tokens never reach it); any other as it is."""
    return tensor[:-1].T if SLICE_INPUTS.fullmatch(name) else tensor


def palettized(named: Iterator[tuple[str, torch.Tensor]]) -> list[tuple[str, torch.Tensor]]:
    """The (name, tensor) pairs of `named` that the export palettizes."""
    chosen = []
    for name, tensor in named:
        if PALETTIZED.fullmatch(name) and tensor.ndim == 2 and exported(name, tensor).numel() > THRESHOLD:
            if exported(name, tensor).shape[0] % GROUP_ROWS:
                raise ValueError(f"{name} has {exported(name, tensor).shape[0]} rows as exported, not a multiple of "
                                 f"{GROUP_ROWS}")
            chosen.append((name, tensor))
    if not chosen:
        raise ValueError("no weight to palettize")
    return chosen


def part_bits(name: str, bits: int, audio_bits: int | None) -> int:
    """The bits of weight `name`: `audio_bits` for the audio part's when given, else `bits`."""
    return bits if audio_bits is None or name.startswith(TRUNK) else audio_bits


def _groups(weight: torch.Tensor) -> torch.Tensor:
    """[rows / GROUP_ROWS, GROUP_ROWS * columns]: one table's values a row, float32."""
    return weight.detach().float().reshape(weight.shape[0] // GROUP_ROWS, -1)


def _nearest(groups: torch.Tensor, tables: torch.Tensor, bounds: torch.Tensor | None = None) -> torch.Tensor:
    """Each value's nearest entry of its group's sorted table, as an index."""
    if bounds is None:
        bounds = ((tables[:, 1:] + tables[:, :-1]) / 2).contiguous()
    return torch.searchsorted(bounds, groups.contiguous())


def _start(ordered: torch.Tensor, entries: int) -> torch.Tensor:
    """First tables for groups of sorted values: each group's entries at the (i + 0.5) / entries
    quantiles of its density raised to 1/3 (Panter and Dite's spacing for a fine scalar
    quantizer), from BINS bins of equal count, so the bulk is resolved however far the outliers
    reach; interpolated within a bin. Equal-count quantiles themselves would crowd the bulk and
    leave the tails coarse."""
    edges = ordered[:, torch.linspace(0, ordered.shape[1] - 1, BINS + 1, device=ordered.device).long()]
    width = edges[:, 1:] - edges[:, :-1]
    # A bin of equal count has density ∝ 1 / width, so its share of ∫ density^(1/3) ∝ width^(2/3).
    cdf = width.pow(2 / 3).cumsum(dim=1)
    cdf = cdf / cdf[:, -1:].clamp(min=1e-30)
    targets = ((torch.arange(entries, device=ordered.device) + 0.5) / entries).expand(len(ordered), -1)
    at = torch.searchsorted(cdf, targets.contiguous()).clamp(max=BINS - 1)
    below = torch.where(at > 0, cdf.gather(1, (at - 1).clamp(min=0)), torch.zeros_like(targets))
    inside = ((targets - below) / (cdf.gather(1, at) - below).clamp(min=1e-30)).clamp(0, 1)
    return edges.gather(1, at) + inside * width.gather(1, at)


@torch.no_grad()
def fit(weight: torch.Tensor, bits: int, iterations: int = LLOYD_ITERATIONS) -> torch.Tensor:
    """Sorted tables [rows / GROUP_ROWS, 2^bits] for `weight` [rows, columns]: `_start`, then Lloyd
    iterations on each group's sorted values, where an entry's values are one contiguous range
    (found by searching its bounds, ties going to the lower entry as in `snap`) and their mean
    comes from float64 prefix sums: no atomics, so a fit is the same on every run on a device.
    An entry no value picks (a start entry between far outliers) moves to the worst-fit value of
    another entry's range, the n-th empty entry to the n-th worst range, so no two land on one
    value."""
    ordered = _groups(weight).sort(dim=1).values
    count = ordered.shape[1]
    prefix = torch.nn.functional.pad(ordered.double().cumsum(dim=1), (1, 0))
    tables = _start(ordered, 1 << bits)
    for _ in range(iterations):
        bounds = (tables[:, 1:] + tables[:, :-1]) / 2
        edges = torch.searchsorted(ordered, bounds.contiguous(), right=True)
        starts = torch.nn.functional.pad(edges, (1, 0))
        ends = torch.nn.functional.pad(edges, (0, 1), value=count)
        sizes = ends - starts
        means = ((prefix.gather(1, ends) - prefix.gather(1, starts)) / sizes.clamp(min=1)).float()
        empty = sizes == 0
        low = ordered.gather(1, starts.clamp(max=count - 1))
        high = ordered.gather(1, (ends - 1).clamp(min=0))
        far = torch.where(means - low > high - means, low, high)  # each range's worst-fit value
        error = torch.where(empty, -1.0, torch.maximum(means - low, high - means))
        candidates = far.gather(1, error.argsort(dim=1, descending=True))
        rank = (empty.long().cumsum(dim=1) - 1).clamp(min=0)
        tables = torch.where(empty, candidates.gather(1, rank), means).sort(dim=1).values
    return tables


@torch.no_grad()
def snap(weight: torch.Tensor, tables: torch.Tensor, bounds: torch.Tensor | None = None) -> torch.Tensor:
    """`weight` with every value replaced by its group's nearest table entry, in its dtype."""
    groups = _groups(weight)
    return tables.gather(1, _nearest(groups, tables, bounds)).reshape(weight.shape).to(weight.dtype)


class Palettizer:
    """The export's palettization in a training step: `applied()` holds the palettized weights in
    place of the full-precision ones for a forward and its backward (or a validation), and
    restores them after; `refit()` fits the tables to the full-precision weights; `state()` and
    `load()` keep a frozen run's tables in its trainer pairs, by weight name."""

    def __init__(self, lm: Any, bits: int, audio_bits: int | None = None):
        chosen = palettized(lm.named_parameters())
        self.names = [name for name, _ in chosen]
        self.params = [param for _, param in chosen]
        self.bits = [part_bits(name, bits, audio_bits) for name in self.names]
        self.full = [torch.empty_like(param) for param in self.params]
        self.tables: list[torch.Tensor] = []
        self.bounds: list[torch.Tensor] = []
        self.frozen_snapped: list[torch.Tensor | None] = []

    def _prepare_cache(self) -> None:
        self.bounds = [((t[:, 1:] + t[:, :-1]) / 2).contiguous() for t in self.tables]
        self.frozen_snapped = [
            None if param.requires_grad else snap(exported(name, param.data), tables, bounds)
            for name, param, tables, bounds in zip(self.names, self.params, self.tables, self.bounds, strict=True)
        ]

    def refit(self) -> None:
        self.tables = [fit(exported(name, param.data), bits)
                       for name, param, bits in zip(self.names, self.params, self.bits, strict=True)]
        self._prepare_cache()

    def state(self) -> dict[str, torch.Tensor]:
        return {name: tables.cpu() for name, tables in zip(self.names, self.tables, strict=True)}

    def load(self, state: dict[str, torch.Tensor]) -> None:
        if set(state) != set(self.names):
            raise ValueError("the saved tables are not this model's palettized weights")
        self.tables = []
        for name, param, bits in zip(self.names, self.params, self.bits, strict=True):
            tables = state[name].to(param.device, copy=True)  # not a view of the trainer file's map
            if tables.shape != (exported(name, param).shape[0] // GROUP_ROWS, 1 << bits):
                raise ValueError(f"{name}'s saved tables are {tuple(tables.shape)}, not {bits}-bit ones")
            self.tables.append(tables)
        self._prepare_cache()

    @contextlib.contextmanager
    def applied(self) -> Iterator[None]:
        if not self.tables:
            raise RuntimeError("Palettizer.applied before refit")
        with torch.no_grad():
            for name, param, full, tables, bounds, cached in zip(
                self.names, self.params, self.full, self.tables, self.bounds, self.frozen_snapped, strict=True
            ):
                full.copy_(param.data)
                view = exported(name, param.data)
                view.copy_(cached if cached is not None else snap(view, tables, bounds))
        try:
            yield
        finally:
            with torch.no_grad():
                for param, full in zip(self.params, self.full, strict=True):
                    param.data.copy_(full)


def main() -> None:
    from training.finetune.model import save_state
    from training.paths import repo_display_path, require_file, resolve_repo_path

    parser = argparse.ArgumentParser(description="Snap a checkpoint onto its palettization tables.")
    parser.add_argument("--weight", type=Path, required=True)
    parser.add_argument("--bits", type=int, choices=(4, 6, 8), required=True)
    parser.add_argument("--audio-bits", type=int, choices=(4, 6, 8), help="the audio part's, if not --bits")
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
        bits = part_bits(name, args.bits, args.audio_bits)
        tables = frozen[name].to(args.device) if frozen is not None else fit(view, bits)
        if tables.shape[1] != 1 << bits:
            raise ValueError(f"{name}'s frozen tables have {tables.shape[1]} entries, not {1 << bits}")
        view.copy_(snap(view, tables))
        state[name] = on.cpu()
    parts = f"{args.bits} bits" if args.audio_bits is None else f"{args.bits} bits trunk, {args.audio_bits} audio"
    metadata["palettized"] = f"{parts}, {GROUP_ROWS} rows a table" + (", frozen tables" if frozen is not None else "")
    out = resolve_repo_path(args.out)
    save_state(state, out, metadata)
    print(f"Snapped {repo_display_path(weight)} onto {parts} tables: {repo_display_path(out)}")


if __name__ == "__main__":
    main()
