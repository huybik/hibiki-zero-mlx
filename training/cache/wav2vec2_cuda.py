"""Fast CUDA wav2vec2-base CTC aligner, Blackwell-tuned, for `cuda.CUDAModels`.

Optimizations over stock `transformers.Wav2Vec2ForCTC` in eager fp32/TF32:
- FP16 compute (10-bit mantissa, matching TF32; keeps the `c0` conv, its GroupNorm statistics
  and lm_head in fp32).
- The `c0` conv computed inside its fused Triton masked GroupNorm + GELU, statistics then output, never stored in
  fp32, its fp16 output frame-major for `c1`'s channels-last conv.
- Channels-last cuDNN `conv2d` for `c1..c6`, compiled.
- `weight_norm` folded once at load on `pos_conv_embed.conv`.
- Fused QKV projection (`768 -> 2304`) per encoder layer (36 GEMMs -> 12).
- Additive float key-padding mask, attention memory-efficient (cuDNN's builds a plan for each new shape: in a
  build, nearly every batch, the GPU idle ~13% while it does); the 12 layers compiled.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

# --------------------------------------------------------------------------- Triton kernels


@triton.jit
def _gelu_exact_f32(x):
    return 0.5 * x * (1.0 + tl.extra.cuda.libdevice.erf(x * 0.7071067811865476))


@triton.jit
def _c0_tile(x_row, w_ptr, offs_t, offs_c, load_t, K: tl.constexpr, STRIDE: tl.constexpr, BLOCK_T: tl.constexpr,
             BLOCK_C: tl.constexpr):
    """The c0 conv's [BLOCK_T, BLOCK_C] tile in fp32, from the clip's samples (`x_row`) and the [C, K] weight:
    an FMA a tap, in tap order."""
    acc = tl.zeros((BLOCK_T, BLOCK_C), dtype=tl.float32)
    for k in tl.static_range(K):
        xk = tl.load(x_row + offs_t * STRIDE + k, mask=load_t, other=0.0)
        wk = tl.load(w_ptr + offs_c * K + k)
        acc += xk[:, None] * wk[None, :]
    return acc


@triton.jit
def _c0_stats_kernel(
    x_ptr,      # [B, L] fp32 samples
    valid_ptr,  # [B] int32 c0 frames of each clip
    w_ptr,      # [C, K] fp32
    mean_ptr,   # [B, C] fp32 out
    rstd_ptr,   # [B, C] fp32 out
    L,
    C,
    eps,
    K: tl.constexpr,
    STRIDE: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """GroupNorm(num_groups=C) statistics of the c0 conv over each clip's valid frames, the conv computed on the fly
    (its output never stored): exact two-pass mean, then centered variance, in fp32. Grid (B, C / BLOCK_C)."""
    pid_b = tl.program_id(0)
    offs_c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    valid_len = tl.load(valid_ptr + pid_b)
    x_row = x_ptr + pid_b.to(tl.int64) * L
    count = tl.maximum(valid_len.to(tl.float32), 1.0)
    total = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for t0 in range(0, valid_len, BLOCK_T):
        offs_t = t0 + tl.arange(0, BLOCK_T)
        m = offs_t < valid_len
        y = _c0_tile(x_row, w_ptr, offs_t, offs_c, m, K, STRIDE, BLOCK_T, BLOCK_C)
        total += tl.sum(tl.where(m[:, None], y, 0.0), axis=0)
    mean = total / count
    var_sum = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for t0 in range(0, valid_len, BLOCK_T):
        offs_t = t0 + tl.arange(0, BLOCK_T)
        m = offs_t < valid_len
        y = _c0_tile(x_row, w_ptr, offs_t, offs_c, m, K, STRIDE, BLOCK_T, BLOCK_C)
        diff = tl.where(m[:, None], y - mean[None, :], 0.0)
        var_sum += tl.sum(diff * diff, axis=0)
    tl.store(mean_ptr + pid_b * C + offs_c, mean)
    tl.store(rstd_ptr + pid_b * C + offs_c, tl.rsqrt(var_sum / count + eps))


@triton.jit
def _c0_norm_gelu_kernel(
    x_ptr,      # [B, L] fp32 samples
    valid_ptr,  # [B] int32
    w_ptr,      # [C, K] fp32
    mean_ptr,   # [B, C] fp32
    rstd_ptr,   # [B, C] fp32
    gn_w_ptr,   # [C] fp32
    gn_b_ptr,   # [C] fp32
    out_ptr,    # [B, T, C] fp16 out
    L,
    T,
    C,
    K: tl.constexpr,
    STRIDE: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """The c0 conv again, normalized with its statistics, affine and exact GELU, zero past each clip's valid frames,
    stored fp16 frame-major ([B, T, C], what c1's channels-last conv reads). Grid (B, T / BLOCK_T, C / BLOCK_C)."""
    pid_b = tl.program_id(0)
    offs_t = tl.program_id(1) * BLOCK_T + tl.arange(0, BLOCK_T)
    offs_c = tl.program_id(2) * BLOCK_C + tl.arange(0, BLOCK_C)
    valid_len = tl.load(valid_ptr + pid_b)
    m = offs_t < valid_len
    y = _c0_tile(x_ptr + pid_b.to(tl.int64) * L, w_ptr, offs_t, offs_c, m, K, STRIDE, BLOCK_T, BLOCK_C)
    mean = tl.load(mean_ptr + pid_b * C + offs_c)
    scale = tl.load(rstd_ptr + pid_b * C + offs_c) * tl.load(gn_w_ptr + offs_c)
    y = _gelu_exact_f32((y - mean[None, :]) * scale[None, :] + tl.load(gn_b_ptr + offs_c)[None, :])
    y = tl.where(m[:, None], y, 0.0)
    out = out_ptr + (pid_b.to(tl.int64) * T + offs_t[:, None]) * C + offs_c[None, :]
    tl.store(out, y.to(tl.float16), mask=(offs_t < T)[:, None])


# --------------------------------------------------------------------------- Fast Wav2Vec2 CTC

DTYPE = torch.float16  # everything but the c0 conv, the norms' statistics and lm_head
# The fused c0's tiles: the statistics pass loops over a clip's frames BLOCK_T at a time for BLOCK_C channels; the
# output pass writes [C0_BLOCK_T, C0_BLOCK_C] tiles, 128 B of fp16 a frame.
C0_BLOCK_C = 64
C0_STATS_BLOCK_T = 128
C0_BLOCK_T = 64


def _remove_weight_norm(conv: nn.Module) -> None:
    if hasattr(nn.utils.parametrize, "is_parametrized") and nn.utils.parametrize.is_parametrized(conv, "weight"):
        nn.utils.parametrize.remove_parametrizations(conv, "weight", leave_parametrized=True)
    elif hasattr(conv, "weight_g"):
        nn.utils.remove_weight_norm(conv)


class _FusedW2VLayer(nn.Module):
    """One post-norm Wav2Vec2EncoderLayer in FP16 with a fused QKV projection."""

    def __init__(self, layer: nn.Module, num_heads: int):
        super().__init__()
        attn = layer.attention
        ff = layer.feed_forward
        self.num_heads = num_heads
        self.head_dim = attn.head_dim

        qkv_w = torch.cat([attn.q_proj.weight.detach(), attn.k_proj.weight.detach(), attn.v_proj.weight.detach()], dim=0)
        qkv_b = torch.cat([attn.q_proj.bias.detach(), attn.k_proj.bias.detach(), attn.v_proj.bias.detach()], dim=0)
        out_w, out_b = attn.out_proj.weight.detach(), attn.out_proj.bias.detach()
        fc1_w, fc1_b = ff.intermediate_dense.weight.detach(), ff.intermediate_dense.bias.detach()
        fc2_w, fc2_b = ff.output_dense.weight.detach(), ff.output_dense.bias.detach()

        dev = qkv_w.device
        self.qkv_proj = nn.Linear(qkv_w.shape[1], qkv_w.shape[0], bias=True, device=dev, dtype=DTYPE)
        self.out_proj = nn.Linear(out_w.shape[1], out_w.shape[0], bias=True, device=dev, dtype=DTYPE)
        self.fc1 = nn.Linear(fc1_w.shape[1], fc1_w.shape[0], bias=True, device=dev, dtype=DTYPE)
        self.fc2 = nn.Linear(fc2_w.shape[1], fc2_w.shape[0], bias=True, device=dev, dtype=DTYPE)
        with torch.no_grad():
            self.qkv_proj.weight.copy_(qkv_w.to(DTYPE))
            self.qkv_proj.bias.copy_(qkv_b.to(DTYPE))
            self.out_proj.weight.copy_(out_w.to(DTYPE))
            self.out_proj.bias.copy_(out_b.to(DTYPE))
            self.fc1.weight.copy_(fc1_w.to(DTYPE))
            self.fc1.bias.copy_(fc1_b.to(DTYPE))
            self.fc2.weight.copy_(fc2_w.to(DTYPE))
            self.fc2.bias.copy_(fc2_b.to(DTYPE))

        self.ln1_eps = float(layer.layer_norm.eps)
        self.ln2_eps = float(layer.final_layer_norm.eps)
        self.register_buffer("ln1_w", layer.layer_norm.weight.detach().float())
        self.register_buffer("ln1_b", layer.layer_norm.bias.detach().float())
        self.register_buffer("ln2_w", layer.final_layer_norm.weight.detach().float())
        self.register_buffer("ln2_b", layer.final_layer_norm.bias.detach().float())

    def forward(self, hs: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        """hs: [B, T, D] fp16, attn_mask: [B, 1, 1, T] additive float mask (0 = attend, -inf = mask)."""
        B, T, D = hs.shape
        qkv = self.qkv_proj(hs)
        q, k, v = qkv.view(B, T, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(dim=0)
        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        attn_out = attn_out.transpose(1, 2).reshape(B, T, D)
        attn_out = self.out_proj(attn_out)
        hs = F.layer_norm((hs + attn_out).float(), (D,), self.ln1_w, self.ln1_b, self.ln1_eps).to(DTYPE)
        ff = self.fc2(F.gelu(self.fc1(hs)))
        return F.layer_norm((hs + ff).float(), (D,), self.ln2_w, self.ln2_b, self.ln2_eps).to(DTYPE)


class FastWav2Vec2CTC(nn.Module):
    """Blackwell-optimized wav2vec2-base CTC model for `CUDAModels`, on a CUDA device."""

    def __init__(self, files: Path, columns: list[int], device: torch.device | str = "cuda"):
        super().__init__()
        from transformers import Wav2Vec2ForCTC

        self._device = torch.device(device)
        if self._device.type != "cuda":
            raise ValueError(f"FastWav2Vec2CTC runs on CUDA only, not {self._device}")

        base = Wav2Vec2ForCTC.from_pretrained(files, dtype=torch.float32).to(self._device).eval()
        config = base.config
        if config.do_stable_layer_norm or config.feat_extract_norm != "group":
            raise ValueError(f"{files}: FastWav2Vec2CTC supports only the wav2vec2-base layout")
        if base.wav2vec2.adapter is not None:
            raise ValueError(f"{files} has an adapter, which FastWav2Vec2CTC does not apply")

        self._get_feat_extract_output_lengths = base._get_feat_extract_output_lengths

        # Feature extractor: c0 conv (1 -> 512 channels, no bias) and its GroupNorm statistics in fp32, fused
        convs = base.wav2vec2.feature_extractor.conv_layers
        c0 = convs[0].conv
        if c0.in_channels != 1 or c0.bias is not None or c0.out_channels % C0_BLOCK_C:
            raise ValueError(f"{files}: c0 must be a 1-channel conv without bias, its channels a multiple of {C0_BLOCK_C}")
        self.register_buffer("c0_w", c0.weight.detach()[:, 0, :].to(self._device, dtype=torch.float32).contiguous())
        self.c0_k = int(c0.kernel_size[0])
        self.c0_s = int(c0.stride[0])
        self.c0_eps = float(convs[0].layer_norm.eps)
        self.register_buffer("c0_gn_w", convs[0].layer_norm.weight.detach().to(self._device, dtype=torch.float32))
        self.register_buffer("c0_gn_b", convs[0].layer_norm.bias.detach().to(self._device, dtype=torch.float32))
        # c1..c6 weights as 4D channels-last [C_out, C_in, 1, k] for cuDNN Tensor Core conv2d
        self._rest_strides: list[int] = []
        for idx, layer in enumerate(convs[1:]):
            w = layer.conv.weight.detach().to(self._device, dtype=DTYPE).unsqueeze(2).to(
                memory_format=torch.channels_last
            )
            self.register_buffer(f"rc_w_{idx}", w)
            b = layer.conv.bias.detach().to(self._device, dtype=DTYPE) if layer.conv.bias is not None else None
            self.register_buffer(f"rc_b_{idx}", b)
            self._rest_strides.append(int(layer.conv.stride[0]))

        # Feature projection: fp32 LayerNorm + fp16 Linear
        fp = base.wav2vec2.feature_projection
        self.fp_ln_eps = float(fp.layer_norm.eps)
        self.register_buffer("fp_ln_w", fp.layer_norm.weight.detach().to(self._device, dtype=torch.float32))
        self.register_buffer("fp_ln_b", fp.layer_norm.bias.detach().to(self._device, dtype=torch.float32))
        self.fp_proj = fp.projection.to(self._device, dtype=DTYPE)

        # Positional conv: fold weight_norm ONCE at load time!
        enc = base.wav2vec2.encoder
        _remove_weight_norm(enc.pos_conv_embed.conv)
        self.pos_conv_embed = enc.pos_conv_embed.to(self._device, dtype=DTYPE)
        self.enc_ln_eps = float(enc.layer_norm.eps)
        self.register_buffer("enc_ln_w", enc.layer_norm.weight.detach().to(self._device, dtype=torch.float32))
        self.register_buffer("enc_ln_b", enc.layer_norm.bias.detach().to(self._device, dtype=torch.float32))

        # 12 transformer layers with fused QKV
        self.layers = nn.ModuleList(
            [_FusedW2VLayer(layer, int(config.num_attention_heads)) for layer in enc.layers]
        ).to(self._device)

        # lm_head stays in fp32 for exact log_softmax probabilities
        self.lm_head = base.lm_head.to(self._device, dtype=torch.float32)
        self.register_buffer("columns", torch.tensor(columns, device=self._device, dtype=torch.long))

        self._compiled_rest_convs = torch.compile(self._run_rest_convs, dynamic=True)
        self._compiled_padded_enc = torch.compile(self._run_padded_layers, dynamic=True)

    def _c0(self, batch: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """The c0 conv, its masked GroupNorm and GELU: `[B, 1, L]` fp32 samples -> `[B, T_c0, 512]` fp16, never
        storing the fp32 conv output (`_c0_stats_kernel`, `_c0_norm_gelu_kernel`)."""
        B, L = batch.shape[0], batch.shape[2]
        C = self.c0_w.shape[0]
        T = (L - self.c0_k) // self.c0_s + 1
        valid = ((lengths - self.c0_k) // self.c0_s + 1).to(torch.int32).pin_memory().to(batch.device, non_blocking=True)
        x = batch.reshape(B, L)
        mean = torch.empty((B, C), device=batch.device, dtype=torch.float32)
        rstd = torch.empty_like(mean)
        _c0_stats_kernel[(B, C // C0_BLOCK_C)](
            x, valid, self.c0_w, mean, rstd, L, C, self.c0_eps,
            K=self.c0_k, STRIDE=self.c0_s, BLOCK_T=C0_STATS_BLOCK_T, BLOCK_C=C0_BLOCK_C, num_warps=4,
        )
        out = torch.empty((B, T, C), device=batch.device, dtype=DTYPE)
        _c0_norm_gelu_kernel[(B, triton.cdiv(T, C0_BLOCK_T), C // C0_BLOCK_C)](
            x, valid, self.c0_w, mean, rstd, self.c0_gn_w, self.c0_gn_b, out, L, T, C,
            K=self.c0_k, STRIDE=self.c0_s, BLOCK_T=C0_BLOCK_T, BLOCK_C=C0_BLOCK_C, num_warps=4,
        )
        return out

    def _run_rest_convs(self, hs: torch.Tensor) -> torch.Tensor:
        h4 = hs.transpose(1, 2).unsqueeze(2)  # [B, T, C] read as channels-last [B, C, 1, T], no copy
        for idx, stride in enumerate(self._rest_strides):
            w = getattr(self, f"rc_w_{idx}")
            b = getattr(self, f"rc_b_{idx}")
            h4 = F.gelu(F.conv2d(h4, w, b, stride=(1, stride)))
        return h4.squeeze(2).transpose(1, 2)  # contiguous [B, T_50hz, 512]

    def _run_padded_layers(self, hs: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
            for layer in self.layers:
                hs = layer(hs, attn_mask)
        return hs

    @torch.no_grad()
    def forward(self, batch: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, list[int]]:
        """Run wav2vec2 CTC on right-padded `[B, 1, T]` normalized 16 kHz audio (`lengths`: CPU `[B]`).

        Returns `(log_probs, frame_counts)`: `log_probs` is `[B, max(frame_counts), V_sel]` fp32.
        """
        hs = self._c0(batch, lengths)  # [B, T_c0, 512]
        hs = self._compiled_rest_convs(hs)  # [B, T_50hz, 512]

        # Feature projection
        hs = F.layer_norm(hs.float(), (hs.shape[-1],), self.fp_ln_w, self.fp_ln_b, self.fp_ln_eps).to(DTYPE)
        hs = self.fp_proj(hs)  # [B, T_50hz, 768]

        frames = self._get_feat_extract_output_lengths(lengths)
        frame_list = frames.tolist()
        frames_dev = frames.pin_memory().to(hs.device, non_blocking=True)
        mask = torch.arange(hs.shape[1], device=hs.device)[None, :] < frames_dev[:, None]  # [B, T]
        hs = torch.where(mask[..., None], hs, hs.new_zeros(()))
        hs = hs + self.pos_conv_embed(hs)
        hs = F.layer_norm(hs.float(), (hs.shape[-1],), self.enc_ln_w, self.enc_ln_b, self.enc_ln_eps).to(DTYPE)

        # Additive float key mask [B, 1, 1, T] for memory-efficient attention
        attn_mask = torch.where(mask[:, None, None, :], hs.new_zeros(()), hs.new_full((), float("-inf")))
        hs = self._compiled_padded_enc(hs, attn_mask)
        log_probs = F.log_softmax(self.lm_head(hs.float()), dim=-1).index_select(-1, self.columns)
        return log_probs, frame_list
