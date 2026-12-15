"""A Hibiki-Zero LM step as fixed-shape PyTorch modules, for the Apple Neural Engine: one frame
per call, the KV cache as Core ML state. Its audio comes from parallel heads (`"audio_heads":
"parallel"`, `training/core/model/heads.py`) or from a depformer: moshi's, a slice a codebook (no
`audio_heads`: the 3B), or one whose last slice emits the last codebooks at once
(`"depformer_parallel"`):

    host:   x = text_emb[text] + sum of audio_embs[q][audio q]        (the tables in `embeddings`)
                (+ direction[d], the toggle's entry, where the model has the table: `direction_rows`)
    Trunk:  x, cos, sin, mask, slot  ->  hidden, text_logits          (state: keys, values)
            (in chunks of layers, each with its own state: the chunks before the last
             return the residual stream, the next chunk's x)
    host:   text token sampled from text_logits
    Heads:  hidden, text_emb[sampled text]  ->  audio_logits [dep_q, card]
  or, for a depformer (`DepformerStep`):
    host:   emb = slice 0's table [the sampled text]; noise = temp * Gumbel(0, 1) [dep_q, card]
    DepformerStep: hidden, emb, noise -> tokens [dep_q] (all slices + top-k sampling on ANE)

Text is sampled before the audio because the heads and the first slice read its embedding, as
`inference.core.lm.lm.ParallelHeads` and `DepFormer` do. The host computes the RoPE tables of the frame's
position and the mask of its cache slots (`Inputs`), so positions, which grow without bound,
never enter a half-precision graph. The cache is a ring of `context` slots: frame t writes slot
t mod context and attends to the frames t - context + 1 .. t, as moshi's training does.

Loads a model directory staged by `convert_mlx.py` in bf16 (its MLX weight names); each module
computes in fp32 on its own copy of the weights it holds, and the export casts to fp16.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import nn

from inference.core.lm.lm import directions


@dataclass(frozen=True)
class Config:
    dim: int
    heads: int
    kv_heads: int
    layers: int
    context: int
    max_period: float
    card: int
    text_card: int
    n_q: int
    dep_q: int
    depformer: Depformer | None = None  # None: parallel heads
    directions: tuple[str, ...] = ()  # the direction table's entries, in order; none without it

    @property
    def head_dim(self) -> int:
        return self.dim // self.heads

    @staticmethod
    def read(model_dir: Path) -> Config:
        c = json.loads((model_dir / "config.json").read_text())
        if c.get("audio_heads") not in (None, "parallel", "depformer_parallel"):
            raise ValueError(f"{model_dir}: audio_heads {c['audio_heads']}")
        if c["norm"] != "rms_norm_f32" or c["positional_embedding"] != "rope_concat" or c["gating"] != "silu":
            raise ValueError("only RMS norms, rope_concat and SiLU gating are implemented")
        if c.get("layer_scale") is not None or c.get("cross_attention"):
            raise ValueError("layer scale and cross-attention are not implemented")
        if c.get("demux_second_stream") or c.get("text_card_out") is not None:
            raise ValueError("a demuxed or separate text output vocabulary is not implemented")
        return Config(
            dim=c["dim"], heads=c["num_heads"], kv_heads=c["num_heads"] // c["kv_repeat"],
            layers=c["num_layers"], context=c["context"], max_period=c["max_period"],
            card=c["card"], text_card=c["text_card"], n_q=c["n_q"], dep_q=c["dep_q"],
            depformer=None if c.get("audio_heads") == "parallel" else Depformer.read(c),
            directions=directions(c),
        )


@dataclass(frozen=True)
class Depformer:
    """A depformer: `slices` sequential steps a frame, one codebook each, the last emitting the
    last `parallel` codebooks at once (1 but in a `depformer_parallel` model). Each slice has its
    own input table, output head and output LayerNorm (`depformer_norm`), and the transformer and
    input linear of its weight set (moshi's `depformer_weights_per_step`, `depformer_multi_linear`):
    `schedule[k]`, slice k's set, which several slices share in the 3B (its codebooks 8-15). The
    layers are RMS-normed, with no positional embedding."""

    dim: int
    heads: int
    layers: int
    parallel: int
    schedule: tuple[int, ...]

    @property
    def head_dim(self) -> int:
        return self.dim // self.heads

    @staticmethod
    def read(c: dict) -> Depformer:
        parallel = c["parallel_codebooks"] if c.get("audio_heads") == "depformer_parallel" else 1
        slices = c["dep_q"] - parallel + 1
        if not 1 <= parallel <= c["dep_q"]:
            raise ValueError(f"parallel_codebooks {parallel} for dep_q {c['dep_q']}")
        if not (c["depformer_weights_per_step"] and c["depformer_multi_linear"]):
            raise ValueError("a depformer has weights and an input linear per step")
        # moshi's schedule, codebook -> weight set (none: one a codebook)
        schedule = c.get("depformer_weights_per_step_schedule") or list(range(c["dep_q"]))
        if len(schedule) != c["dep_q"]:
            raise ValueError(f"a weights-per-step schedule of {len(schedule)} for dep_q {c['dep_q']}")
        if parallel > 1 and schedule != [min(j, slices - 1) for j in range(c["dep_q"])]:
            raise ValueError("a depformer_parallel model has a slice a codebook, the last one the last codebooks'")
        if c["depformer_pos_emb"] != "none" or c.get("depformer_kv_repeat", c["kv_repeat"]) != 1:
            raise ValueError("a depformer positional embedding or grouped queries are not implemented")
        if c.get("depformer_norm") != "layer_norm" or c.get("depformer_low_rank_embeddings"):
            raise ValueError("only a depformer LayerNorm before each output and full embeddings are implemented")
        return Depformer(
            dim=c["depformer_dim"], heads=c["depformer_num_heads"], layers=c["depformer_num_layers"],
            parallel=parallel, schedule=tuple(schedule[:slices]),
        )

    def slices(self, dep_q: int) -> int:
        return dep_q - self.parallel + 1


def load(model_dir: Path) -> tuple[Config, dict[str, torch.Tensor]]:
    """The config and the bf16 weights of a bf16 model directory (a module holds its own in
    fp32: the 3B's 15 GB in fp32 at once would crowd the Mac)."""
    cfg = Config.read(model_dir)
    name = json.loads((model_dir / "config.json").read_text())["moshi_name"]
    w = load_file(str(model_dir / name))
    if any(k.endswith(".scales") for k in w):
        raise ValueError(f"{model_dir} is quantized: export from the bf16 staging")
    return cfg, w


def embeddings(cfg: Config, w: dict[str, torch.Tensor]) -> np.ndarray:
    """The input tables the host sums, fp16, in order: text_emb [text_card + 1, dim], then
    audio_embs 0 .. n_q - 1, each [card + 1, dim]."""
    tables = [w["text_emb.weight"]] + [w[f"audio_embs.{q}.weight"] for q in range(cfg.n_q)]
    return torch.cat(tables).to(torch.float16).numpy()


def direction_rows(cfg: Config, w: dict[str, torch.Tensor]) -> np.ndarray:
    """The direction table's entries as the model adds them to every frame's input, [entries,
    dim] in fp16, in `cfg.directions`' order (`convert_mlx.py` stages them as `direction.weight`)."""
    rows = w["direction.weight"]
    if rows.shape != (len(cfg.directions), cfg.dim):
        raise ValueError(f"direction.weight {tuple(rows.shape)} for {cfg.directions} of {cfg.dim}")
    return rows.to(torch.float16).numpy()


def depformer_text_embeddings(w: dict[str, torch.Tensor]) -> np.ndarray:
    """Slice 0's input table [text_card + 1, depformer dim] in fp16, which the host reads for
    `DepformerStep`; its later slices embed their sampled tokens inside the graph."""
    return w["depformer.slices.0.emb.weight"].to(torch.float16).numpy()


def _rms_norm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-8) * weight


def _rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """rope_concat (MLX `traditional=False`): each head's two halves rotate as pairs."""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


def _topk_threshold(
    logits: torch.Tensor, k: int, lo: float = -64.0, bins: int = 64, passes: int = 3, snaps: int = 2
) -> torch.Tensor:
    """Each row's k-th largest value [rows, 1], for rows with max 0, by counting: of `bins` even steps from `lo`
    to 0, the highest that k values reach, refined `passes` times within its step, then raised through the next
    distinct values while k still reach them. The steps (1, 1/64, 1/4096) are powers of two, so each threshold is
    exact or fp16's own rounding, which is no finer than the last step from -0.25 down; above it the snaps cover
    two distinct values. A row with fewer than k values over `lo` keeps more. It compares, sums and selects, as
    the Neural Engine does, where `topk` runs on the A15's CPU. Each count is compared as count - k >= 0: the
    Neural Engine compares a tensor with a constant near k coarsely (249 >= 250 holds)."""
    step = -lo / bins
    base = torch.full_like(logits[:, :1], lo)
    for _ in range(passes):
        t = base + step * torch.arange(bins, dtype=logits.dtype)
        counts = (logits[:, None, :] >= t[:, :, None]).to(logits.dtype).sum(-1)
        base = torch.where(counts - k >= 0, t, torch.full_like(t, -6e4)).max(dim=-1, keepdim=True).values
        step /= bins
    for _ in range(snaps):
        up = torch.where(logits > base, logits, torch.full_like(logits, 6e4)).min(dim=-1, keepdim=True).values
        base = torch.where((logits >= up).to(logits.dtype).sum(-1, keepdim=True) - k >= 0, up, base)
    return base


# KV-cache chunk size for online-softmax attention in `Trunk`: summing 3,000 fp16 values in one
# accumulator drifts past ~1,500 frames on the Neural Engine; splitting into chunks of 250 keeps
# fp16 headroom per partial sum with zero 6-bit latency cost (`lm-npu.md#precision`).
_ATTN_CHUNK = 250


class Trunk(nn.Module):
    """Layers `start` .. `stop` - 1 of the main transformer, one frame per call; the last chunk
    (`stop` = the layers) ends with the output norm and the text head.

    x [1, dim]; cos, sin [1, head_dim / 2]; mask [1, context] (0 where a slot holds a frame this
    one sees, -1e4 elsewhere); slot [1] int32, where this frame's key and value go
    -> hidden [1, dim] (normed), text_logits [1, text_card]; or, from a chunk before the last,
    residual [1, dim], the next chunk's x.
    """

    def __init__(self, cfg: Config, w: dict[str, torch.Tensor], start: int = 0, stop: int | None = None):
        super().__init__()
        if cfg.context % _ATTN_CHUNK:
            raise ValueError(f"a context of {cfg.context} is not whole chunks of {_ATTN_CHUNK}")
        self.cfg = cfg
        self.start, self.stop = start, cfg.layers if stop is None else stop
        self.last = self.stop == cfg.layers
        names = [f"transformer.layers.{i}." for i in range(self.start, self.stop)]
        for name, t in w.items():
            if any(name.startswith(p) for p in names) or (
                self.last and name in ("out_norm.weight", "text_linear.weight")
            ):
                self.register_buffer(name.replace(".", "_"), t.float())
        shape = (self.stop - self.start, cfg.kv_heads, cfg.context, cfg.head_dim)
        self.register_buffer("keys", torch.zeros(shape, dtype=torch.float16))
        self.register_buffer("values", torch.zeros(shape, dtype=torch.float16))

    def _w(self, name: str) -> torch.Tensor:
        return getattr(self, name.replace(".", "_"))

    def forward(self, x, cos, sin, mask, slot):
        cfg = self.cfg
        h, hkv, d = cfg.heads, cfg.kv_heads, cfg.head_dim
        for i in range(self.start, self.stop):
            p = f"transformer.layers.{i}."
            c = i - self.start  # the layer's place in this chunk's cache
            qkv = _rms_norm(x, self._w(p + "norm1.weight")) @ self._w(p + "self_attn.in_proj.weight").T
            q = _rope(qkv[:, : h * d].reshape(h, d), cos, sin)
            k = _rope(qkv[:, h * d : (h + hkv) * d].reshape(hkv, d), cos, sin)
            v = qkv[:, (h + hkv) * d :].reshape(hkv, d)
            self.keys[c : c + 1, :, slot : slot + 1] = k.reshape(1, hkv, 1, d).to(self.keys.dtype)
            self.values[c : c + 1, :, slot : slot + 1] = v.reshape(1, hkv, 1, d).to(self.values.dtype)
            keys, values = self.keys[c].to(x.dtype), self.values[c].to(x.dtype)
            # Grouped queries: query head j reads key/value head j // (h / hkv).
            scores = q.reshape(hkv, h // hkv, d) @ keys.transpose(1, 2) / math.sqrt(d) + mask
            # Online-softmax across `.split(_ATTN_CHUNK)` (Core ML MLState rejects reshaping
            # state directly to 4-D, whereas split stays 100% on the Neural Engine).
            outs, lses = [], []
            for sc, vc in zip(scores.split(_ATTN_CHUNK, dim=-1), values.split(_ATTN_CHUNK, dim=1)):
                mc = sc.max(dim=-1, keepdim=True).values
                wc = torch.exp(sc - mc)
                lc = wc.sum(dim=-1, keepdim=True)
                outs.append((wc / lc) @ vc)
                lses.append(mc + torch.log(lc))
            cw = F.softmax(torch.cat(lses, dim=-1), dim=-1)
            attn = sum(o * cw[..., idx : idx + 1] for idx, o in enumerate(outs)).reshape(1, h * d)
            x = x + attn @ self._w(p + "self_attn.out_proj.weight").T
            gate, up = (_rms_norm(x, self._w(p + "norm2.weight")) @ self._w(p + "gating.linear_in.weight").T).chunk(2, -1)
            x = x + (F.silu(gate) * up) @ self._w(p + "gating.linear_out.weight").T
        if not self.last:
            return x
        hidden = _rms_norm(x, self._w("out_norm.weight"))
        return hidden, hidden @ self._w("text_linear.weight").T


class Heads(nn.Module):
    """The 16 linear heads: hidden [1, dim], text [1, dim] (the sampled text token's text_emb row)
    -> audio_logits [dep_q, card]."""

    def __init__(self, cfg: Config, w: dict[str, torch.Tensor]):
        super().__init__()
        self.cfg = cfg
        self.register_buffer("weight", w["depformer.linear.weight"].float())

    def forward(self, hidden, text):
        x, card = hidden + text, self.cfg.card
        # One matmul a head: the Neural Engine takes none as wide as all 16 together.
        return torch.cat([x @ self.weight[j * card : (j + 1) * card].T for j in range(self.cfg.dep_q)])


class DepformerStep(nn.Module):
    """Slices `start` .. `stop` - 1 of a depformer (all of them by default) in one Core ML call,
    with top-k Gumbel-max sampling and inter-slice embedding lookups inside the graph using
    Neural-Engine-native ops only (no `reduce_argmax`, `gather` or `topk`, which would split the graph
    onto the CPU). A weight a slice shares with the chunk's first slice of its weight set (the staging
    copies it to each) is held once.

    hidden [1, dim]; emb [1, d] (slice `start`'s embedding of the token before it: slice 0's of the
    sampled text, which the host reads, or the chunk before's `next_emb`); noise [n, card] (the
    chunk's n codebooks; fp16: temp * Gumbel(0, 1), or zeros for greedy temp = 0); after the first
    chunk, keys and values [layers, heads, start, head_dim] (the chunk before's `new_keys`,
    `new_values`)
    -> tokens [n] (exact integers 0 .. card - 1 in fp16; requires card <= 2048); before the last
    chunk also new_keys, new_values [layers, heads, stop, head_dim] and next_emb [1, d].
    """

    def __init__(self, cfg: Config, w: dict[str, torch.Tensor], top_k: int | None = None,
                 start: int = 0, stop: int | None = None):
        super().__init__()
        if cfg.depformer is None:
            raise ValueError("DepformerStep requires a depformer")
        if cfg.card > 2048:
            raise ValueError(f"fp16 exact token indices require card <= 2048, got {cfg.card}")
        self.cfg = cfg
        self.slices = cfg.depformer.slices(cfg.dep_q)
        self.start, self.stop = start, self.slices if stop is None else stop
        self.last = self.stop == self.slices
        self.top_k = top_k if (top_k is not None and 0 < top_k < cfg.card) else None
        # Exact fp16 integers 1 .. card for tie-free one-hot selection and token readout.
        self.register_buffer("ids", torch.arange(1, cfg.card + 1, dtype=torch.float32).reshape(1, cfg.card))
        # (slice, weight name) -> the buffer holding it
        self.buffers_of: dict[tuple[int, str], str] = {}
        schedule = cfg.depformer.schedule
        for k in range(self.start, self.stop if self.last else self.stop + 1):
            prefix = f"depformer.slices.{k}."
            first = next(j for j in range(self.start, k + 1) if schedule[j] == schedule[k])
            for name, t in w.items():
                if not name.startswith(prefix):
                    continue
                key = name[len(prefix):]
                if key == "emb.weight":
                    if k > self.start:
                        # Generated tokens are in 0 .. card - 1 (never the padding row `card`),
                        # stored as [d, card] so `oh @ W.T` keeps its MIL weight name.
                        self.register_buffer(f"s{k}_emb_weight", t[: cfg.card].T.float().contiguous())
                        self.buffers_of[k, key] = f"s{k}_emb_weight"
                    continue
                if k == self.stop:
                    continue  # the next chunk's first slice: its input table only
                if key == "linear_out.weight":
                    if t.shape[0] != self.codebooks(k) * cfg.card:
                        raise ValueError(f"slice {k}'s linear_out has {t.shape[0]} rows "
                                         f"for {self.codebooks(k)} codebooks of {cfg.card}")
                    # A buffer a codebook: rows sliced from one buffer fold, when palettized, into
                    # constants `coreml.palettize` cannot match to a weight.
                    for j, rows in enumerate(t.split(cfg.card)):
                        self.buffers_of[k, f"linear_out.weight.{j}"] = f"s{k}_linear_out_weight_{j}"
                        self.register_buffer(f"s{k}_linear_out_weight_{j}", rows.float().contiguous())
                    continue
                if first < k and torch.equal(t, w[f"depformer.slices.{first}.{key}"]):
                    self.buffers_of[k, key] = self.buffers_of[first, key]
                    continue
                self.buffers_of[k, key] = f"s{k}_{key.replace('.', '_')}"
                self.register_buffer(self.buffers_of[k, key], t.float())

    def codebooks(self, k: int) -> int:
        """How many codebooks slice k emits."""
        return self.cfg.depformer.parallel if k == self.slices - 1 else 1

    def _w(self, k: int, name: str) -> torch.Tensor:
        return getattr(self, self.buffers_of[k, name])

    def forward(self, hidden, emb, noise, *past):
        d = self.cfg.depformer
        h, hd = d.heads, d.head_dim
        # Each layer's keys and values of the frame's slices so far, [heads, slices, head_dim].
        past_k: list[torch.Tensor | None] = list(past[0]) if past else [None] * d.layers
        past_v: list[torch.Tensor | None] = list(past[1]) if past else [None] * d.layers
        tokens = []
        for k in range(self.start, self.stop):
            x = hidden @ self._w(k, "linear_in.weight").T + emb
            for i in range(d.layers):
                p = f"transformer.layers.{i}."
                qkv = _rms_norm(x, self._w(k, p + "norm1.weight")) @ self._w(k, p + "self_attn.in_proj.weight").T
                q, key, value = (t.reshape(h, 1, hd) for t in qkv.chunk(3, -1))
                if past_k[i] is None:
                    past_k[i], past_v[i] = key, value
                else:
                    past_k[i] = torch.cat([past_k[i], key], dim=1)
                    past_v[i] = torch.cat([past_v[i], value], dim=1)
                attn = (F.softmax(q @ past_k[i].transpose(1, 2) / math.sqrt(hd), dim=-1) @ past_v[i]).reshape(1, d.dim)
                x = x + attn @ self._w(k, p + "self_attn.out_proj.weight").T
                gate, up = (_rms_norm(x, self._w(k, p + "norm2.weight")) @ self._w(k, p + "gating.linear_in.weight").T).chunk(2, -1)
                x = x + (F.silu(gate) * up) @ self._w(k, p + "gating.linear_out.weight").T
            x = F.layer_norm(x, (d.dim,), self._w(k, "norm.weight"), self._w(k, "norm.bias"), 1e-5)
            ncb = self.codebooks(k)
            # One matmul a codebook: the Neural Engine takes none as wide as several together.
            logits = torch.cat([x @ self._w(k, f"linear_out.weight.{j}").T for j in range(ncb)], dim=0)
            # Center at max = 0 for peak fp16 precision around the top logits and safe -1e4 masking.
            logits = logits - logits.max(dim=-1, keepdim=True).values
            nk = noise[k - self.start : k - self.start + ncb]
            if self.top_k is not None:
                thresh = _topk_threshold(logits, self.top_k)
                pert = torch.where(logits >= thresh, logits + nk, torch.full_like(logits, -1e4))
            else:
                pert = logits + nk
            m = pert.max(dim=-1, keepdim=True).values
            tied = (pert >= m).to(x.dtype)
            scored = tied * self.ids
            winner = scored.max(dim=-1, keepdim=True).values
            tokens.append((winner - 1.0).reshape(ncb))
            if k < self.slices - 1:
                oh = (scored >= winner).to(x.dtype)
                emb = oh @ self._w(k + 1, "emb.weight").T
        if self.last:
            return torch.cat(tokens, dim=0)
        return torch.cat(tokens, dim=0), torch.stack(past_k), torch.stack(past_v), emb


@dataclass
class Inputs:
    """The host's per-frame inputs to `Trunk` at frame t (from 0), fp16 as the model takes them and
    rounded as `NeuralLM` rounds them (Double to fp16)."""

    cos: np.ndarray
    sin: np.ndarray
    mask: np.ndarray
    slot: np.ndarray

    @staticmethod
    def at(cfg: Config, t: int) -> Inputs:
        half = cfg.head_dim // 2
        angle = t * np.exp(-np.log(cfg.max_period) * np.arange(half, dtype=np.float64) / half)
        mask = np.zeros((1, cfg.context), np.float16)
        if t < cfg.context - 1:
            mask[0, t + 1 :] = -1e4  # slots not written yet
        return Inputs(
            cos=np.cos(angle)[None].astype(np.float16),
            sin=np.sin(angle)[None].astype(np.float16),
            mask=mask,
            slot=np.array([t % cfg.context], np.int32),
        )
