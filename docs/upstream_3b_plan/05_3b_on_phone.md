# Part 5: Running the 3B Model Directly on Phone

Back to [README.md](README.md) · Prev: [04_phone_student.md](04_phone_student.md)

A distilled 14-layer student trades away ~2 chrF and voice likeness to fit the iPhone A15's 80 ms
frame budget at 6 bits. This document breaks down the **exact weight-bandwidth and memory physics**
of Hibiki-Zero 3B (`3.13B` parameters) and the optimization path to run the **full 28-layer 3B
directly on iPhone**—both on modern 8+ GB iPhones (A17 Pro / A18 / A19 Pro) and, with aggressive
compression, on 6 GB A15 devices.

---

## 1. Why unmodified 3B misses 80 ms/frame (exact physics)

Single-frame (`B = 1`) streaming inference on mobile NPU/GPU is **memory-bandwidth bound**: the
frame time is set by how many megabytes of weights must be read from DRAM every 80 ms.

From `weights/config.json` (`dim=2048`, `num_layers=28`, `hidden_scale=6` → SwiGLU `hidden=8192`,
`kv_repeat=2`, `depformer_dim=1024`, `depformer_num_layers=6`, schedule
`[0,1,2,3,4,5,6,7, 8,8,8,8,8,8,8,8]`):

| Component | Unique params | Weight-reads / frame | fp16 | 6-bit | 4-bit |
|---|---:|---:|---:|---:|---:|
| Main trunk (28L: 20% attn, **80% FFN**) | 1,761.6M | 1,761.6M | 3,523 MB | 1,321 MB | 881 MB |
| `text_linear` (48k vocab) | 98.3M | 98.3M | 197 MB | 74 MB | 49 MB |
| Depformer (9 unique slices × 6L, **16 seq steps**) | 958.4M | **1,677.7M** | 3,355 MB | **1,258 MB** | **839 MB** |
| Host embeddings (`text` + 32 audio + depformer) | 313.2M | ~0.2 MB (1 row/table) | 626 MB | *(host mmap)* | *(host mmap)* |
| **Total LM streamed / frame (unmodified)** | **3,131.5M** | **3,537.6M** | **7,075 MB** | **2,653 MB** | **1,769 MB** |

Two critical findings fall straight out of this table:

1. **The depformer's 16 sequential steps silently double its bandwidth:** Because slice 8 (`101M`
   params) is shared across codebooks `8..15` and run sequentially 8 times, the unmodified
   depformer reads **1,678M weights per frame**—nearly as much bandwidth as the entire 28-layer
   main transformer (`1,762M`).
2. **Bandwidth ceiling on A15 vs. newer iPhones:**
   - On **iPhone 13 Pro Max (A15, 6 GB)**, the Neural Engine was measured streaming `738 MB` in
     `42.6–44.3 ms` (**~17.5 GB/s effective weight rate**, [lm-npu](../agent-memory/lm-npu.md#speed)).
     After Mimi decode (~7 ms on ANE) + host (~4–5 ms), the LM has at most **~68 ms** (`~1,190 MB`
     absolute ceiling, or **`≤ 1,000 MB/frame`** for safe 10-minute sustained operation).
     Unmodified 3B at 6-bit (`2,653 MB`) needs **~152 ms** for LM alone (~163 ms total); even at
     4-bit (`1,769 MB`) it needs **~101 ms** LM (~112 ms total).
   - On **A17 Pro / A18 / A18 Pro / A19 Pro (8–12 GB)**, higher ANE throughput and unified LPDDR5/5X
     memory give substantially more headroom (~1,300–1,600+ MB/frame estimated — **must be measured
     first on target hardware**).
   - **MLX GPU is out for sustained 3B:** On A15 GPU, 3B q4 ran `135 ms` cold / `193–203 ms` hot
     ([swift-runtime](../agent-memory/swift-runtime.md#device-test)). The LM must stay on the
     **Core ML Neural Engine**, with Mimi's encoder overlapped on the GPU.

---

## 2. Optimization levers that keep the full 28-layer 3B trunk

Ordered by bandwidth/RAM saved per unit of quality risk:

```text
Unmodified 3B (6-bit, 16-step dep):   2,653 MB/frame  (152 ms LM on A15)   ✗
  ├─ 1. Fuse & parallelize cb 8..15   2,114 MB/frame  (−539 MB, zero trunk change)
  ├─ 2. 4-bit QAT palettization       1,409 MB/frame  (−705 MB)
  ├─ 3. Prune vocab 48k → ~12k        1,372 MB/frame  (−37 MB/frame, −221 MB RAM)
  ├─ 4. Trim depformer 6L → 3L        1,146 MB/frame  (−226 MB; fits A17+/A18 easily)
  └─ 5. Mixed 3b-FFN / 4b-attn QAT      970 MB/frame  (−176 MB; ~55 ms LM on A15!)
        (or FFN width 8192 → 5376       904 MB/frame  at clean 4-bit, ~52 ms LM on A15!)
```

### Lever 1 — Eliminate the 8× redundant slice-8 reads in the depformer (free win)
- Convert the 3B's own depformer to `depformer_parallel` (`parallel_codebooks = 8`, 9 steps in a
  single fused `lm-depformer.mlmodelc` with Gumbel-max top-k inside the graph, 0 CPU ops—the exact
  path already built in `lm_step.py` / `export_lm_coreml.py`).
- **Effect:** Slice 8 runs **once** instead of 8 times, dropping depformer reads from `1,678M → 958M`
  (**−43% depformer bandwidth**). Needs only a short frozen-trunk refit of `linears[8..15]` (~2k–4k
  steps) to adapt codebooks 9–15 to reading 0–7 in parallel.
- **Further depformer trim (if needed):** Cutting depformer depth `6L → 3L` (keeping the 3B's
  layers `0, 2, 5` on the **full 28L trunk**, i.e., `9 × 1024 × 3` = `505M` params: `379 MB` at
  6-bit, `253 MB` at 4-bit) cuts depformer reads by **−70%** while keeping all 28 trunk layers
  untouched. Test `6L` vs `3L` voice scores (`speaker_sim`, `HNR`) on the 28L trunk.

### Lever 2 — 4-bit QAT palettization (`--palettize-bits 4`)
- Plain 4-bit PTQ fails (−4.1 chrF on the student, [lm-npu](../agent-memory/lm-npu.md#next)), so
  4-bit **must** use QAT (`train.py --palettize-bits 4 --palettize-refit 100`, self-distilled from
  the bf16 3B on `curation_anneal.parquet`, then snapped with `palettize.py --bits 4`).
- **Effect:** Shrinks 28L trunk + `text_linear` from `1,395 MB → 930 MB` (**−465 MB/frame**), and
  9-step 6L depformer from `719 MB → 479 MB` (or 3L depformer to `253 MB`).
- **Mixed trunk/depformer precision:** If 4-bit degrades audio clarity more than text, keep the
  28L trunk at 4-bit and the smaller 3L depformer at 6-bit (`379 MB`).

### Lever 3 — Mixed 3-bit FFN / 4-bit Attention QAT (the A15 28L unlock)
- Inside each main transformer layer, **SwiGLU FFN (`gating.linear_in` + `linear_out`) is 80.0% of
  the parameters** (`50.33M` vs `12.58M` for attention). Across 28 layers: `1,409M` FFN vs `352M`
  attention.
- Plain 3-bit PTQ failed (`82/78%`, [swift-runtime](../agent-memory/swift-runtime.md#device-test)),
  because attention projections and embeddings are sensitive to 3-bit quantization.
- **Per-tensor Core ML palettization** allows **3-bit QAT on the 28L FFN linears only**, keeping
  attention `QKV/O` and `text_linear` at **4-bit** (and depformer at 4-bit or 6-bit):
  - 28L trunk drops to **`717 MB`** (with 12k vocab)—**smaller than today's 14-layer 6-bit student
    (`738 MB`)**, which already runs in `43 ms` on A15 ANE!
- **Alternative if 3-bit FFN QAT loses too much chrF:** Structured FFN width pruning on the 28L
  trunk (`hidden_scale 6 → 4`, i.e., `8192 → 5376`), recovered by short self-distillation from the
  full 3B, then clean **4-bit QAT**. That keeps all 28 layers of attention depth at **`651 MB`**
  (4-bit, 12k vocab) — **~37 ms on A15 ANE**.

### Lever 4 — EN+VI vocabulary pruning & host embedding compression
- Moshi's 48,000-piece vocab wastes ~75% of its rows on languages outside English and Vietnamese.
  Pruning to ~12,000 active EN + VI + byte pieces:
  - Cuts `text_linear` from `98.3M → 24.6M` params (`49 → 12 MB` at 4-bit, **−37 MB/frame**).
  - Cuts host mmap embeddings (`text_emb` + `depformer_text_emb` + audio tables) from `626 → ~405 MB`
    in fp16 (and dropping `cb 8..14` depformer audio embeddings saves another `29 MB`).
  - Storing host-side lookup tables in **per-row int8** (dequantizing 1 single vector of 2,048 floats
    per table on the CPU in Accelerate) cuts embedding RAM in half again (`~405 → ~200 MB`) at
    negligible CPU cost.

### Lever 5 — Shorten KV ring (`context: 3,000 → 1,500`)
- At 28 layers, a 3,000-frame (240 s) fp16 KV ring uses **`344 MB`** of Core ML `MLState`.
- Hibiki already degrades past ~96 s (1,200 frames) and resets during silence
  ([swift-runtime](../agent-memory/swift-runtime.md#device-test)).
- Reducing `context` to **`1,500` frames (120 s)**—or **`1,000` (80 s)**—cuts KV state from
  `344 → 172 MB` (or `115 MB`), halves KV attention reads and chunk count (`_ATTN_CHUNK = 250`:
  6 chunks instead of 12), and reduces fp16 long-context drift.

### Lever 6 — Heterogeneous ANE + GPU split (test only if ANE alone is tight)
- During each 80 ms frame, Mimi's GPU encode only uses ~10 ms of the GPU; the GPU sits idle for
  ~70 ms while the ANE runs both trunk and depformer.
- In principle, running the **fused depformer** (or a few trunk layers) on Metal GPU while ANE
  runs the trunk could help *only* if ANE does not already saturate unified DRAM bandwidth and if
  A15 GPU stays thermally flat over 10 minutes. Note that on A15, GPU + Speech Live UI rendering
  already contended when hot ([lm-npu](../agent-memory/lm-npu.md#speed)), so keep **all LM compute
  on ANE** unless device profiling proves a clean net win.

---

## 3. Concrete deployment profiles by iPhone tier

RAM estimates include: Core ML LM weights + KV state (`ctx=1500`, 172 MB) + host embeddings (pruned
12k, fp16 ~376 MB or int8 ~190 MB) + Mimi (270 MB) + iOS runtime overhead (~250 MB).

| Target device | 3B Configuration | Streamed / frame | Est. total RAM | Est. frame time (budget 80 ms) |
|---|---|---:|---:|---|
| **iPhone 15 Pro / 16 / 17** (A17 Pro / A18 / A19 Pro, 8–12 GB) | **Full 28L (4-bit QAT) + 9 × 1024 × 6L dep (4-bit)**, 12k vocab, `ctx=1500` | `1,372 MB` | ~2.1–2.3 GB | **~50–65 ms** *(measure ANE GB/s on device first)* |
| **iPhone 15 Pro / 16 / 17** (voice-priority variant) | **Full 28L (4-bit QAT) + 9 × 1024 × 3L dep (6-bit)**, 12k vocab, `ctx=1500` | `1,272 MB` | ~2.0–2.2 GB | **~47–60 ms** |
| **iPhone 13 Pro Max (A15, 6 GB)** — *Option A (mixed-bit)* | **Full 28L (3-bit FFN / 4-bit attn QAT) + 9 × 1024 × 3L dep (4-bit)**, 12k vocab, `ctx=1500` | `970 MB` | ~1.7–1.9 GB | **~66 ms** (~55 ms LM + 11 ms Mimi/host) |
| **iPhone 13 Pro Max (A15, 6 GB)** — *Option B (clean 4-bit)* | **28L FFN-pruned (`hidden=5376`, 4-bit QAT) + 9 × 1024 × 3L dep (4-bit)**, 12k vocab, `ctx=1500` | `904 MB` | ~1.6–1.8 GB | **~63 ms** (~52 ms LM + 11 ms Mimi/host) |

*Every configuration keeps all **28 transformer layers** and fits comfortably inside iOS's memory
limit (even on 6 GB A15 with the increased-memory-limit entitlement, ~3.5–4.0 GB).*

---

## 4. Recommended execution order (measure hardware before training)

Never spend GPU hours on QAT or pruning before measuring real Core ML ANE throughput on your target
phones. An untuned dummy/PTQ export takes ~15 minutes on the Mac and gives exact `ms/frame` and
peak RAM on device:

1. **Step 1 — Hardware timing sweep (zero training):**
   - Export dummy/PTQ Core ML models of the 28L trunk (`ctx=1500`, 4-bit and mixed 3b-FFN/4b-attn)
     and fused 9-step depformer (`1024 × 6` and `1024 × 3` at 4-bit and 6-bit).
   - Verify 0 CPU ops in the Core ML compute plan (`export_lm_coreml.py`), then run 10-minute
     `HibikiBench` wired from cool on both **A15 (6 GB)** and a **current 8+ GB iPhone (A17 Pro /
     A18 / A19 Pro)**.
   - Record exact `lmTrunkMs`, `lmHeadsMs`, `lmHostMs`, peak footprint, and thermal throttling.
     This tells you immediately whether A17+/A18 can run **pure 4-bit full 28L + 6L** with zero
     pruning, and which of Option A (3b-FFN) or Option B (FFN-5376) hits `< 70 ms` p90 on A15.
2. **Step 2 — Convert 3B depformer to fused 9-step (`depformer_parallel`):**
   - Short frozen-trunk refit of `linears[8..15]` (or 3L depformer `0, 2, 5` if targeting A15) on
     `curation_anneal.parquet`. Verify no voice or chrF regression on the 13 test sets.
3. **Step 3 — Prune EN+VI vocabulary & shorten KV ring (`ctx=1500`):**
   - Count active pieces across all EN+VI training/eval corpora + byte fallbacks; build the id map
     and verify exact parity on `convert_mlx.py` + Swift `Vocabulary.swift`.
4. **Step 4 — QAT finish (`--palettize-bits 4`, and mixed 3b-FFN / 4b-attn if targeting A15):**
   - Extend `palettize.py` to support per-module bit widths (`3` on main `gating` linears, `4` on
     attention/`text_linear`, `4` or `6` on depformer) matching `coremltools` per-op palettization.
   - Self-distill from the bf16 3B teacher (`--teacher-weight <3B bf16>`) for 4k–12k updates with
     low LR (`5e-7`–`2e-6`), then snap and export.
5. **Step 5 — Gate against the 14L phone student ([Part 4](04_phone_student.md)):**
   - Compare the on-phone 3B directly against the clean `14L + 9 × 1024 × 3` student on:
     - 13 test sets (chrF, BLEU, LAAL) + `onevoice-en` + `user5/`
     - `speaker_sim`, `HNR`, and Qwen3-ASR output speech WER
     - 10-minute sustained `HibikiBench` p50/p90 frame time, peak RAM, and thermals on A15 and A17+.
   - Ship the 3B directly on every phone tier where it stays `< 80 ms/frame` sustained and beats the
     14L student; keep the 14L student only for older/6 GB devices if 3B cannot hold 10-min thermals
     there.
