# Part 5: Running the 3B Model Directly on Phone (with 4-Bit QAT)

Date: 2026-12-11 (updated from 2026-12-05) · Back to [README.md](README.md) ·
Prev: [04_phone_student.md](04_phone_student.md)

The unmodified 6-bit 3B already runs end to end on the Apple Neural Engine
(`release/twoway_grpo1400_coreml6`, 3.20 GB, [lm-npu](../agent-memory/lm-npu.md#the-3b)) and on
Android Snapdragon NPUs ([android-app](../agent-memory/android-app.md#models)). This document
combines those **real device measurements** with the optimization path—centered on **9-step
depformer fusion + 4-bit QAT**—to run the **full 28-layer 3B at `< 80 ms/frame`** on modern
iPhones (iPhone 15 Pro / 16 / 17 / 18 Pro), modern Snapdragon flagships (8 Gen 3 / 8 Elite), and
even 6 GB A15 devices.

---

## 1. Real device baselines & exact bandwidth physics (measured Dec 2026)

Single-frame (`B = 1`) streaming inference on mobile NPU is **memory-bandwidth bound**. From
`weights/config.json` (`dim=2048`, `num_layers=28`, `hidden_scale=6` → SwiGLU `hidden=8192`,
`kv_repeat=2`, `depformer_dim=1024`, `depformer_num_layers=6`, schedule `[0..7, 8×8]`):

| Component | Unique params | Weight-reads / frame | 6-bit (actual export) | 4-bit |
|---|---:|---:|---:|---:|
| Main trunk (28L: 20% attn, **80% FFN**; 2 chunks ≤14L) | 1,761.6M | 1,761.6M | `1,321 MB` (`664 + 738` w/ head) | `881 MB` |
| `text_linear` (48k vocab) | 98.3M | 98.3M | `74 MB` (in `lm-trunk-1`) | `49 MB` |
| Depformer (9 sets × 6L, **16 seq steps**; 3 chunks ≤24L) | 958.4M | **1,677.7M** | `750 MB` stored (`324+324+102`), **`1,258 MB` read** | `500 MB` stored, **`839 MB` read** |
| Host embeddings (`text` + 32 audio + dep + `lm-direction.bin`) | 313.2M | ~0.2 MB/frame | *(host fp16 mmap)* | *(host mmap)* |
| **Total LM streamed / frame (unmodified)** | **3,131.5M** | **3,537.6M** | **`2,653 MB`** | **`1,769 MB`** |

### What real hardware measured (2026-12-04 to 2026-12-07)
1. **iPhone 13 Pro Max (A15, 6 GB) — `release/twoway_grpo1400_coreml6`:**
   - **`123 ms/frame`** paced in `HibikiBench` (1 min, footprint ~1 GB, thermal 2), 0 CPU ops:
     - `lm-trunk-0` (664 MB): `30.9 ms` cool probe (~21.5 GB/s); `lm-trunk-1` (738 MB): `29.8 ms`
       cool probe (~24.8 GB/s; `43 ms` = ~17.5 GB/s under 10-min sustained thermal load).
     - `lm-depformer-0` (slices 0–3, 324 MB): `12.9 ms`; `lm-depformer-1` (slices 4–7, 324 MB):
       `~12.9 ms`; **`lm-depformer-2` (slices 8–15, 102 MB read 8×): `24.0 ms`!**
     - Mimi decode + host: `~11–12 ms`.
   - **Hard A15 ANE chunk limits (already enforced in `export_lm_coreml.py`):**
     - `TRUNK_CHUNK_LAYERS = 14` (keeps each chunk `< 1 GB`).
     - `DEPFORMER_CHUNK_LAYERS = 24` (layers of distinct weight sets): `8 × 6L` (`618 MB`) fell off
       ANE into 2.9 GB app RAM at `70.7 ms`; the whole depformer OOM'd at iOS's 4 GB limit.
   - **Dropping codebooks 8–15 is NOT a lever (`gate_cb8.py`):** saved `~24 ms` (still ~99 ms on
     A15) while dropping `speaker_sim` by **`−0.06` to `−0.07`** on FLEURS and **`−0.08` to `−0.20`**
     on user mic clips. Parallelize codebooks 8–15 instead of dropping them!
2. **M4 Pro (Swift CLI, 6-bit Core ML):** `22.8 ms` trunk + `13.7 ms` depformer + `3.5–5.8 ms` host
   (`1.6×` real time, 1.17 GB warm footprint), matching MLX 6-bit on the 20×2 FLEURS gate.
3. **Android Snapdragon (QNN Hexagon NPU, `android-app.md`):**
   - **Snapdragon 8 Gen 1 (Xperia 1 IV):** `170 ms` w8 (3 proc), `139 ms` w4 cb8 (2 proc), `155 ms`
     w4 cb16 (2 proc) — 3B kept meaning even at w4 PTQ (unlike the 10L student).
   - **Snapdragon 8 Gen 3 / 8 Elite / 8 Elite Gen 5:** **`48.9–91.7 ms/frame` at w8** in 1 process
     (An's graphs — already near/inside real time without 4-bit!).
4. **MLX GPU is out for sustained 3B on phone:** A15 GPU ran 3B q4 at `135 ms` cold / `193–203 ms`
   hot. Keep all LM compute on the **NPU** (ANE / Hexagon) with Mimi encode overlapped on GPU.

---

## 2. Optimization levers that keep all 28 layers of the 3B

```text
Unmodified 3B (6-bit, 16-step dep):    2,653 MB/frame  (123 ms measured on A15)       ✗
  ├─ 1. Fuse & parallelize cb 8..15    2,114 MB/frame  (−539 MB, −20.5 ms on A15!)
  ├─ 2. 4-bit QAT palettization        1,409 MB/frame  (−705 MB; ~45–60 ms on A17–A20 / iPhone 18 Pro ✓)
  ├─ 3. Prune vocab 48k → ~12k         1,372 MB/frame  (−37 MB/frame, −221 MB RAM)
  ├─ 4. Trim depformer 6L → 3L (0,2,5) 1,109 MB/frame  (−263 MB; ~64 ms cool / ~75 ms sustained A15 ✓)
  └─ 5. Mixed 3b-FFN / 4b-attn QAT       970 MB/frame  (−139 MB; ~63–66 ms sustained A15 w/ headroom ✓)
        (or FFN width 8192 → 5376        904 MB/frame   at clean 4-bit, ~60–63 ms sustained A15 ✓)
```

### Lever 1 — Eliminate the 8× redundant slice-8 reads (biggest free win: −20.5 ms on A15)
- **Measured 2026-12-14: no gain on the A15.** The 4-bit QAT 3B with slice 8 emitting codebooks 8–15 at once (the
  same weights, untrained) ran its depformer in 38.7 ms against the sequential 40.0, and roughened the voice (HNR
  −1.2 to −1.9 dB on the Mac gate and the phone). The 24.0 ms the chunk took alone never showed in a frame, so no
  refit ([qat-3b](../agent-memory/qat-3b.md#on-the-a15)). The estimate below stands as it was written.
- On A15, `lm-depformer-2` (slices 8–15) took **`24.0 ms` alone** because slice 8 ran sequentially
  8 times.
- Convert the 3B's depformer to `depformer_parallel` (`parallel_codebooks = 8`, 9 sequential steps;
  codebooks 8–15 read 0–7 in parallel from slice 8's single output — already built end to end in
  `slices.py`, `inference.core.lm`, `lm_step.py`, and `export_lm_coreml.py`).
- **Effect:** `lm-depformer-2` drops from `24.0 ms → ~3.5 ms` (**−539 MB/frame**, **−20.5 ms** on
  A15) while keeping all **16 codebooks** and touching zero trunk weights. Needs only a short
  frozen-trunk refit of `linears[8..15]` (~2k–4k updates on `curation_anneal.parquet` +
  `REPEAT_40K`).
- **Optional depformer depth trim (`6L → 3L`, layers `0, 2, 5`):** cuts depformer streamed bytes
  by another `−263 MB` at 4-bit (`500 → 253 MB` across 1–2 chunks, keeping `DEPFORMER_CHUNK_LAYERS
  = 24` happy on A15) while keeping all 28 trunk layers intact. Gate `6L` vs `3L` on `speaker_sim`,
  `HNR`, and Qwen3-ASR WER.

### Lever 2 — 4-bit QAT palettization (`--palettize-bits 4`)
Plain 4-bit PTQ fails (`−4.1 chrF` on the student), so 4-bit **must** use QAT
(`training/core/model/palettize.py`, [Part 4 §4](04_phone_student.md#4-stage-4--4-bit-qat-plan-core-ml-ane--android-qnn)):
- **Prerequisite (done):** any model runs `--palettize-bits 4` (#312), with per-part bits
  (`--palettize-audio-bits`, `export_lm_coreml.py --audio-bits`) and late-stage table freeze
  (`--palettize-freeze-after`, #300); the 3B's runs are `box.py`'s `qat4_3b*`
  ([qat-3b](../agent-memory/qat-3b.md)).
- **Recipe for 3B 4-bit QAT:**
  - Start from the shipped **new 40k 3B GRPO** (or its 9-step depformer refit from Lever 1).
  - Self-distill against the frozen bf16 3B (`--teacher-weight <3B bf16> --teacher-config <3B config>`)
    on `curation_anneal.parquet` + `REPEAT_40K`, `--room-share 0.5 --single-row-share 0.3`, `--fp8`
    OFF, **fp32 AdamW** (fits on 80 GB H100/H200 with `--batch-frames 4096` or `--grad-checkpoint`
    if needed).
  - Quick 1,000-step LR probe (`5e-7`, `1e-6`, `2e-6` — the 3B adapts at lower LR than 14L students),
    then `4,000–8,000` cosine updates (`--palettize-refit 100`, freeze tables for final 25%).
  - Test **Uniform 4-bit** (`1,409 MB` w/ 6L dep, `1,146 MB` w/ 3L dep) and **Mixed 4-bit trunk +
    6-bit 3L depformer** (`1,272 MB` w/ 12k vocab) if 4-bit depformer nudges voice HNR.
  - Snap with `training/student/snap.py`, verify bit-for-bit Core ML export + `lm-direction.bin` + `swift_gate.py`.

### Lever 3 — Mixed 3-bit FFN / 4-bit Attention QAT (A15 sustained thermal margin)
- **Dropped (2026-12-16, the user's call):** untrained, 3-bit FFN tables broke the 4-bit QAT build (Mac gate chrF
  16.6 / 6.4); the run was cancelled before training ([qat-3b](../agent-memory/qat-3b.md#not-yet)).
- Inside the 28-layer trunk, SwiGLU FFN (`gating.linear_in` + `linear_out`) is **80.0% of the
  parameters** (`1,409M` FFN vs `352M` attention). Plain 3-bit PTQ broke attention/embeddings.
- Per-op Core ML palettization (`cto.OptimizationConfig(module_name_configs=...)`) + matching
  per-module bits in `palettize.py` puts **3-bit QAT on the 28L FFN linears only** while keeping
  attention `QKV/O` and `text_linear` at **4-bit**:
  - 28L trunk drops to **`717 MB`** (with 12k vocab) — **smaller than a 14-layer 6-bit trunk
    (`738 MB`)**, which already holds `43 ms` sustained for 10 minutes on A15!
- **Alternative if 3-bit FFN loses `> 0.5 chrF`:** structured FFN width pruning (`hidden_scale 6 → 4`,
  `8192 → 5376`), recovered by short self-distillation from full 3B, then clean **4-bit QAT**
  (`651 MB` trunk, `~37 ms` sustained on A15).

### Lever 4 — EN+VI vocabulary pruning (`48k → ~12k`) & host int8 embeddings
- Cuts `text_linear` from `98.3M → 24.6M` (`49 → 12 MB` at 4-bit, `−37 MB/frame`) and host mmap
  embeddings from `626 → ~405 MB` fp16 (`~200 MB` with per-row int8 dequantized on CPU).
- **Counted, not done (2026-12-15):** the training texts use 40,075 of the 48,000 tokens, so a cut that keeps them
  saves an estimated ~0.4 ms a frame on the A15, and ~12k drops 6.3% of the test references' tokens
  ([qat-3b](../agent-memory/qat-3b.md#on-the-a15)).

### Lever 5 — Shorten KV ring (`context: 3,000 → 1,500`)
- **Measured 2026-12-14 at 750 slots:** the 4-bit QAT 3B's trunk 9.5 ms faster on the A15 (frame 100 → 89 ms hot,
  88 rested), its footprint 1.06 GB → 567 MB, its output byte-identical on the Mac gate (Speech Live resets each
  turn) ([qat-3b](../agent-memory/qat-3b.md#on-the-a15)).
- Cuts 28-layer fp16 Core ML `MLState` KV cache from **`344 → 172 MB`**, halves KV attention reads
  and `_ATTN_CHUNK = 250` chunk count (12 → 6 chunks), and reduces long-context fp16 drift
  (Hibiki already resets during silence and degrades past ~96 s / 1,200 frames).

---

## 3. Concrete deployment profiles by phone tier

RAM estimates include Core ML LM weights + KV state (`ctx=1500`, 172 MB) + pruned host embeddings
+ `lm-direction.bin` + Mimi (270 MB) + iOS runtime overhead (~250 MB).

| Target device | 3B Configuration | Streamed / frame | Est. total RAM | Est. frame time (budget 80 ms) |
|---|---|---:|---:|---|
| **iPhone 18 Pro / 17 Pro / 16 Pro / 15 Pro** (A17 Pro–A20, 8–12+ GB) — *Zero-retrain baseline* | **Unmodified 28L (6-bit PTQ) + 16-step 6L dep (6-bit)** (`release/<new_3b>_coreml6`) | `2,653 MB` | ~2.9–3.2 GB | **~65–85 ms** *(measure on target phone; A15 was 123 ms)* |
| **iPhone 15 Pro – 18 Pro** — *Recommended ship* | **Full 28L (4-bit QAT) + 9-step 6L dep (4-bit QAT)**, 12k vocab, `ctx=1500` | `1,372 MB` | ~2.1–2.3 GB | **~35–55 ms** (huge thermal margin!) |
| **iPhone 15 Pro – 18 Pro** — *Voice-priority variant* | **Full 28L (4-bit QAT) + 9-step 3L dep (6-bit QAT)**, 12k vocab, `ctx=1500` | `1,272 MB` | ~2.0–2.2 GB | **~33–50 ms** |
| **iPhone 13 Pro Max (A15, 6 GB)** — *Clean 4-bit* | **Full 28L (4-bit QAT) + 9-step 3L dep (4-bit QAT)**, 12k vocab, `ctx=1500` | `1,109 MB` | ~1.9–2.1 GB | **~64 ms cool / ~75 ms sustained** *(verify 10-min thermals)* |
| **iPhone 13 Pro Max (A15, 6 GB)** — *Thermal-safe A15* | **Full 28L (3b-FFN / 4b-attn QAT) + 9-step 3L dep (4-bit QAT)**, 12k vocab, `ctx=1500` | `970 MB` | ~1.7–1.9 GB | **~63–66 ms sustained** (`717 MB` trunk < 14L 6b!) |
| **Android Snapdragon 8 Gen 3 / 8 Elite / 8 Elite Gen 5** | **Full 28L (w8 QNN) + 16-cb depformer** (+ `direction.weight` host table) | QNN w8 | 1 process | **`48.9–91.7 ms`** (measured on An's graphs) |

---

## 4. Recommended execution order (measure hardware before training)

Never burn GPU hours on QAT or pruning before timing dummy/PTQ Core ML exports (~15 min on Mac) on
your target phones:

1. **Step 1 — Zero-training hardware timing sweep:**
   - Export dummy/PTQ Core ML models (`ctx=1500`) of:
     - 28L trunk at **6-bit** (already built), **4-bit**, and **mixed 3b-FFN / 4b-attn**
     - Fused 9-step depformer (`9 × 1024 × 6` in 3 chunks and `9 × 1024 × 3` in 1–2 chunks) at
       **4-bit** and **6-bit**.
   - Confirm 0 CPU ops (`export_lm_coreml.py`) and run 10-minute `HibikiBench` wired from cool on
     **A15 (6 GB)** and **A17 Pro / A18 / iPhone 18 Pro** when in hand.
   - This immediately tells you: (a) whether unmodified 6-bit 3B already holds `< 80 ms` on iPhone
     18 Pro, (b) whether clean 4-bit `28L + 9×1024×3` holds 10-min sustained `< 75 ms` on A15, or
     if 3b-FFN is needed for A15 thermal margin.
2. **Step 2 — Convert 3B depformer to fused 9-step (`depformer_parallel`):**
   - Short frozen-trunk refit of `linears[8..15]` (2k–4k steps on `curation_anneal.parquet` +
     `REPEAT_40K`, and optionally `3L` layers `0, 2, 5` for A15). Verify zero regression on the 13
     test sets, short turns, repeat sets, `speaker_sim`, `HNR`, and Qwen3-ASR WER.
3. **Step 3 — 4-bit QAT finish (using the [Part 4 §4](04_phone_student.md#4-stage-4--4-bit-qat-plan-core-ml-ane--android-qnn) pipeline):**
   - Self-distill from bf16 3B (`--palettize-bits 4`, or mixed 3b-FFN / 4b-attn for A15): the
     rate probe `qat4_3b_lr{5e-7,1e-6,2e-6}`, then `4k–8k` updates with late-stage table freeze,
     snap, export (its `palettized N weights to 4 bits: N exact` lines, each weight's values against
     the fp16 program, are the weight parity), and verify `lm-direction.bin`
     ([qat-3b](../agent-memory/qat-3b.md)).
   - **Done for 4 bits throughout (2026-12-14):** 1e-6 chosen, then 7,000 more updates frozen from 5,000; its
     best is a FLEURS dev pair of 46.06 against bf16's 47.09, its Core ML build all 369 weights exact (1.33 GiB of
     models) and level with the 6-bit build on the Mac gate ([qat-3b](../agent-memory/qat-3b.md#runs)). On the A15
     it takes 100 ms a frame, 88 with 750 KV slots and 85 with the depformer's top-k counted on the Neural Engine,
     against the 6-bit build's 130 ([qat-3b](../agent-memory/qat-3b.md#on-the-a15)); the test-set gates are open.
4. **Step 4 — Optional vocab prune (`48k → ~12k`) + `ctx=1500`:**
   - Apply once 4-bit QAT proves clean to shave another ~37 MB/frame and ~390 MB RAM (KV + host
     embeddings) across both 3B and phone students.
   - Measured on the 3B (2026-12-15): `ctx=750` gave 9.5 ms, the vocabulary cut under 1 ms for the tokens the data
     uses (lever 4), so it is not done.
5. **Step 5 — Head-to-head gate against the clean-start phone student ([Part 4](04_phone_student.md)):**
   - Compare on-phone 3B vs. `14L–18L + 9 × 1024 × 3` student across:
     - 13 test sets + `giga-heldout/short` + `yodas-en/short` + `onevoice-en` + `user5/` + repeats
     - `speaker_sim`, `HNR`, and Qwen3-ASR output WER
     - 10-minute sustained `HibikiBench` p50/p90 frame time, peak RAM, and thermals on A15 and
       A17+/18 Pro.
   - Ship the 4-bit QAT 3B on every phone tier where it holds `< 80 ms/frame` sustained and beats
     the student; ship the 4-bit QAT student on A15 / Snapdragon 8 Gen 1 if it gives cooler 10-min
     thermals or lower memory pressure.
