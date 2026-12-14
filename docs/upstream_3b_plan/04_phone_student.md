# Part 4: Phone Student Plan & 4-Bit QAT Recipe

Date: 2026-12-11 (updated from 2026-12-05) · Back to [README.md](README.md) ·
Prev: [03_grpo_and_eval.md](03_grpo_and_eval.md) · Next: [05_3b_on_phone.md](05_3b_on_phone.md)

Once the new 40k 3B teacher passes the ship gates in [Part 3](03_grpo_and_eval.md), build the next
phone student **cleanly from that teacher** (inheriting its `vi6k` tokenizer and explicit
`direction` toggle). Do **not** patch the legacy students (`student_grpo2000_coreml6`,
`archive/student_slices_coreml6`, or `archive/student_heads_coreml6`).

This document lays out the updated **clean-start student architecture**, the **4-stage
distillation recipe**, and a complete **4-bit QAT plan** targeting both Apple Neural Engine (Core ML
4-bit k-means palettization) and Android Snapdragon NPU (QNN `w4a16`).

---

## 1. Lessons from the legacy phone students (as of 2026-12-11)

| Legacy student | Architecture | 11-set chrF | Voice (mic HNR / sim) | Phone speed | Status |
|---|---|---:|---|---|---|
| `student_grpo2000` (`dep10`) | 10L trunk + `8 × 1024 × 3` depformer (8 cb) | `39.48` | **`5.97 dB` / `0.285`** | A15 `< 65 ms` (6b); **8 Gen 1 `73 ms` (w8) / `64 ms` (w4)** | **Currently shipping** (best voice; lowest chrF) |
| `student_slices14` | 14L **frozen heads trunk** + `9 × 512 × 2` slices (16 cb) | `43.32` | `3.91 dB` / `0.226` (`4.62` cb8) | A15 `~58–60 ms` LM (6b) | Archived (hoarse voice) |
| `student_slices14_wide` | 14L **frozen heads trunk** + `9 × 1024 × 3` slices (16 cb) | `~43+` | `5.66 dB` (cb8) / `0.204` | A15 `~69 ms` (6b fused) | Trial only (clarity fixed, likeness still weak) |
| `student_heads14` | 14L trunk + 16 parallel linear heads | `42.48` | `1.6–4.7 dB` / `0.16` | A15 `53 ms` (6b) | Archived (lost speaker voice) |

Four hard lessons set the next student's design:
1. **Never graft slices onto a parallel-heads trunk.** Wide `1024 × 3` slices fixed HNR (`4.62 →
   5.66 dB`), but `speaker_sim` stayed stuck at `0.204` vs. `student_dep10`'s `0.285`, and
   unfreezing the heads trunk for just 500 joint steps collapsed FLEURS EN→VI (`35.7 → 31.0`,
   [slices-runs](../agent-memory/slices-runs.md#wide-slices)). The trunk and depformer slices must
   start from the teacher and train **jointly with teacher delays `[0, 0, 2, …, 2]` from step 0**.
2. **Keep all 16 codebooks.** Dropping codebooks 8–15 on the 3B teacher (`gate_cb8.py`,
   [lm-npu](../agent-memory/lm-npu.md#the-3b)) cut `speaker_sim` by `−0.06` to `−0.07` on FLEURS
   and `−0.08` to `−0.20` on the user's mic clips. Codebooks 8–15 only added noise on the legacy
   slices student because the frozen heads trunk was misaligned; a clean joint student should keep
   16 codebooks (re-checking `cb16` vs `cb8` after Stage 1).
3. **Inherit the explicit direction toggle & short-turn coverage.** Both `cut.py` and `cut_slices.py`
   preserve `conditioners`/`fuser` (`direction` LUT) and `vi6k` metadata automatically. Student
   distillation, OPD+GRPO, refit, and QAT must all include `REPEAT_40K` (~5% repeats) and
   `--single-row-share 0.3` (in decay/GRPO/QAT), validated on `box.EVALS` (FLEURS + short turns +
   119-row repeats).
4. **4-bit PTQ fails on both iOS and Android—4-bit MUST use QAT.**
   - Core ML 4-bit PTQ lost **`−4.1 chrF`** and dropped All-16 NPU agreement from `93.8% → 77.9%`
     (`84.2%` with 4-bit trunk + 6-bit heads;
     [student-heads](../agent-memory/student-heads.md#neural-engine-agreement)).
   - Android Snapdragon QNN `w4a16` PTQ (`student_grpo2000_qnn_w4`) ran in **`64 ms/frame`** on
     8 Gen 1, and activation-weighted ranges (`w4_ranges.py`) lifted `temporal_p0` cosine `0.879 →
     0.969` and `depformer_s0_4` parity `67% → 88%`, **but still dropped words and names**
     ([android-app](../agent-memory/android-app.md#models)).

---

## 2. Target student architectures & phone latency budgets

Every phone student must hold **`< 80 ms/frame` sustained for 10 minutes** without throttling on
iPhone 13 Pro Max (A15, 6 GB; ~17.5 GB/s sustained ANE weight rate; Mimi decode ~7 ms + host
~4–5 ms = ~11–12 ms) and on Snapdragon 8 Gen 1 (Android 14, 1 process ≤ 1.8 GB NPU map).

```text
Clean-start student pipeline (from new 40k 3B GRPO teacher with direction toggle):
  new 3B ─► direct cut: 14L trunk + 9 wide slices (1024×3, 16 cb, teacher layers 0,2,5)
              │   (teacher delays [0, 0, 2, ..., 2] + direction LUT from step 0)
              ▼
         Stage 1: Joint off-policy distillation (trunk + slices, WSD constant → Tier 2 decay + avg)
              ▼
         Stage 2: On-policy distillation + Anchored GRPO (both terms, z-scored, suffix-mean adv, 30% short turns)
              ▼
         Stage 3: Frozen-trunk slice refit (~2k updates on Tier 2 — recovers HNR lost in GRPO)
              ▼
         Stage 4: 4-Bit QAT (Core ML k-means palettization; + optional uniform INT4 QAT for Android QNN)
              │   └─ if 4-bit QAT passes gates on 14L ──► cut & train 16L–18L trunk for A15!
              ▼
         Snap ─► Core ML export (iOS ANE) + ONNX/QNN export (Android Snapdragon)
```

### Architecture & precision matrix (A15 sustained estimates; budget 80 ms)

| Candidate | Trunk (layers / bits) | Audio head (bits) | LM streamed / frame | Est. A15 sustained | Role |
|---|---|---|---:|---:|---|
| **1A. Clean Baseline (6-bit)** | `14L` (`6b`, 738 MB) | `9 × 1024 × 3` (`6b`, 377 MB) | `1,115 MB` | **`~73–75 ms`** | Clean-start baseline; must pass the Stage 1 voice gate |
| **1B. Mixed 4b/6b QAT (Primary)** | `14L` (`4b QAT`, 491 MB) | `9 × 1024 × 3` (`6b`, 377 MB) | `868 MB` | **`~59–61 ms`** | **Best risk/reward on A15:** −14 ms trunk speedup, full 6b acoustic precision |
| **1C. Uniform 4b QAT** | `14L` (`4b QAT`, 491 MB) | `9 × 1024 × 3` (`4b QAT`, 252 MB) | `743 MB` | **`~53–55 ms`** | Maximum A15 thermal headroom; smallest bundle |
| **2. Deep 16L–18L Student (4b QAT unlock)** | **`16L–18L`** (`4b QAT`, 561–631 MB) | `9 × 1024 × 3` (`4b` or `6b`, 252–377 MB) | `813–1,008 MB` | **`~57–69 ms`** | **Quality upgrade once 4-bit QAT proves lossless on 14L** (closes chrF gap to 3B on A15!) |
| **3. Clean Depformer Fallback (Android / 8-cb)** | `12L–14L` (`4b`/`w8`) | `8 × 1024 × 3` (8 cb, pure AR depformer) | `~740–1,080 MB` | **`~55–73 ms`** | Fallback only if 1A fails the Stage 1 voice gate, or for 1-process Snapdragon 8 Gen 1 w8 |

### Secondary upgrades (only after 1A–1C and 2)
- **EN+VI text vocab pruning (48k → ~12k pieces):** cuts `text_linear` from `98.3M → 24.6M`
  (`74 → 18 MB` at 6-bit, `49 → 12 MB` at 4-bit; `−3` to `−4 ms/frame`, `−150+ MB` host RAM).
  Medium engineering work (id map across student cut, teacher→student vocab projection in KL,
  `convert_mlx`, Swift `Vocabulary.swift`, Android `engine.h`).
- **Grouped depformer slices (`6` steps `[0],[1],[2],[3,4],[5,6,7],[8..15]`):** backup lever if
  audio-head latency needs trimming without dropping codebooks 8–15.

---

## 3. Clean-start training recipe (Stages 1–3)

### Cut from the new 3B teacher (with direction toggle)
Until a single direct-cut subcommand is added, run `cut.py` immediately followed by `cut_slices.py`
**before any training** (zero heads training, zero delay mismatch):

```bash
python -m training.student.cut \
  --weight weights/<new_3b_grpo_best>.safetensors \
  --config-path weights/upstream_3b_vi6k_direction/config.json \
  --num-layers 14 --codebooks 16 \
  --out-dir weights/student_tmp_heads14

python -m training.student.cut_slices \
  --weight weights/student_tmp_heads14/model.safetensors \
  --config-path weights/student_tmp_heads14/config.json \
  --dim 1024 --num-heads 16 --layers 3 --parallel 8 \
  --audio-from weights/<new_3b_grpo_best>.safetensors --audio-layers 0,2,5 \
  --out-dir weights/student_slices14_clean
```

Run a 1-step CPU/GPU sanity check before Stage 1 confirming `direction.toggled` is true, every
tensor matches shape and dtype, and `student_tmp_heads14` can be deleted immediately after.

### Stage 1 — Joint off-policy distillation (trunk + slices together, WSD)
Because both trunk (14 spread layers) and wide slices (`1024 × 3`, layers `0, 2, 5`) come directly
from the same 3B teacher with identical delays `[0, 0, 2, …, 2]`, train the **entire student
jointly** from step 0:

- **Objective:** `train.py --teacher-weight weights/<new_3b_grpo_best>.safetensors --teacher-config
  weights/upstream_3b_vi6k_direction/config.json` (chunked forward `KL(teacher ‖ student)` via
  `distill.compute_distill_losses_chunked`, auto-enabled for slices).
- **Loss weights:** `--first-codebook-weight 10 --acoustic-ar-weight 3` (gives acoustic codebooks
  1–7 54% of audio loss instead of 6.1%), `--text-loss-weight 1.0 --audio-loss-weight 1.0`.
- **Data:** `DATA_40K + REPEAT_40K` (`curation-40k.parquet`, `--room-share 0.5`), validated on
  `box.EVALS` (4 essentials + 119-row repeats) with batched voice scores every 8,000 updates.
- **Precision & profiling:** profile 50 steps first on the target GPU (`--bf16-adamw`, batch
  `8,192–12,288` frames). On RTX 5090, `--fp8 --fp8-teacher all` gave `+41%` joint speed at
  `+0.0001` loss diff (`17,604` frames/s, 25.5 GiB); on H100, verify whether bf16 beats `--fp8`
  as it did for 3B SFT.
- **LR & WSD schedule:**
  1. Quick 1,500-step LR probe (`1e-5`, `3e-5`, `5e-5` — pick the highest rate with cleanly falling
     text & acoustic KL and rising FLEURS chrF; avoid overshooting the warm-started trunk).
  2. `--schedule constant` on Tier 1 (`curation-40k.parquet` + `REPEAT_40K`) until FLEURS dev chrF,
     `speaker_sim`, and `HNR` plateau (~50k–100k updates).
  3. `--schedule decay` (~10–15% tail, fresh `--seed`, continuing `--optimizer-state`) on **Tier 2**
     (`curation_anneal.parquet` + `REPEAT_40K`, `--single-row-share 0.3`, `--keep-checkpoints 5`),
     then `average.py` on the final 5 checkpoints.
- **Stage 1 voice gate:** evaluate `cb16` vs `cb8` on FLEURS dev (`speaker_sim`
  `≥ 0.30`) and on the user's 9 mic recordings × seeds 1–5 as Speech Live runs them, at the
  shipped sampling, in MLX 6 bits on the Mac (`voice_enroll.py`'s `t0.8`,
  [speech-live](../agent-memory/speech-live.md#voice-in-a-live-turn)): mean `speaker_sim` **`≥ 0.36`**
  and at most 1 of the 45 runs under `0.2` (user, 2026-12-12: "raise it to 0.36"). There
  `student_dep10` scored `0.279` with 6 runs under `0.2`, the 3B teacher `0.401` with none: the
  user hears the low runs as another voice, and an enrollment does not fix them. Pass it before
  Stage 2, and the shipped student again after Stage 3.

### Stage 2 — On-policy distillation + Anchored GRPO (both terms, z-scored)
Closes exposure bias, latency, and short-turn End Offset while staying anchored to the 3B teacher:

- `grpo.py --config-path weights/student_slices14_clean/config.json --model-weight <Stage 1 winner>
  --teacher-weight <new 3B> --teacher-config weights/upstream_3b_vi6k_direction/config.json
  --lr 1e-6 --room-share 0.5 --single-row-share 0.3` on `DATA_40K + REPEAT_40K` (Tier 1).
- **Both terms active, z-scored:** plain GRPO collapses students (`dep10` collapsed at 2,400, heads
  at 200); OPD alone (`--reward-coef 0`) hurt slices clarity and latency.
- **PR #294 wins automatically active:** suffix-mean scaled advantages keep 30% short single-row
  turns balanced with 30–75 s streams; `window_sentences` pre-extraction keeps GPU busy;
  `teacher_leak` is zero (matching delays).
- Profile on the box first (`grpo_profile.py --teacher-weight ...`; use `--park-states` on 32 GB
  5090). Evaluate every 200 updates on `box.EVALS`; stop after 2 validations without a new best on
  selecting chrF or overall mean.

### Stage 3 — Frozen-trunk slice refit (~2,000 updates)
GRPO's BLEU rewards drop acoustic HNR by ~0.8–1.0 dB (`both_slices_z`: `4.59 → 3.60 dB`). Recover
voice clarity without touching the trunk's text, timing, or direction toggle:

- `train.py --freeze-trunk --teacher-weight <new 3B> --teacher-config
  weights/upstream_3b_vi6k_direction/config.json --curation data/curation/curation_anneal.parquet`
  + `REPEAT_40K` + `--room-share 0.5 --single-row-share 0.3`.
- `--lr 5e-5`, cosine over `2,000` updates (5% warmup), fresh AdamW, `--first-codebook-weight 10
  --acoustic-ar-weight 3`.

---

## 4. Stage 4 — 4-Bit QAT Plan (Core ML ANE & Android QNN)

### 4.1 Two distinct 4-bit quantizers (do not conflate them)

| Target runtime | Quantizer format | Current repo support | What QAT must match |
|---|---|---|---|
| **Apple Core ML ANE (iOS / macOS)** | **Non-uniform k-means LUT palettization:** `2^4 = 16` fp16 entries per **16 output channels** (`GROUP_ROWS = 16`, `weight_threshold = 65,536`) | **Already implemented** in `training/core/model/palettize.py`, `train.py --palettize-bits 4`, and `export_lm_coreml.py --bits 4` | STE on Panter-Dite cube-root + 10-iter Lloyd tables, then deterministic `palettize.py --bits 4` snap → **bit-for-bit lossless** Core ML export |
| **Android Snapdragon NPU (QNN `w4a16`)** | **Per-output-channel symmetric uniform INT4** (`[-8, 7]`, fp16 scale per channel) | PTQ only (`w4_ranges.py` activation-weighted scale search in `onevoice-ai-challenge`) | Needs a separate uniform per-channel INT4 STE mode (e.g. clipped LSQ / activation-weighted init); k-means palettization does **not** match QNN's uniform grid |

Execute **Core ML 4-bit palettization QAT first** (already wired end to end), then add uniform INT4
QAT only if Android 8 Gen 1 needs w4 quality past what `w8` (`73 ms/frame` on 10L) delivers.

### 4.2 Small code changes needed before launching 4-bit QAT

Items 1–3 are done (#300, #312): the per-part bits landed as `--palettize-audio-bits` (training) and
`palettize.py` / `export_lm_coreml.py --audio-bits` (the trunk at `--bits`), any model palettizes, and
`--palettize-freeze-after`. Item 4 is open.

1. **Per-part bit widths (`palettize.py`, `train.py`, `export_lm_coreml.py`):**
   - `export_lm_coreml.py` already compiles trunk (`lm-trunk*.mlmodelc`) and depformer
     (`lm-depformer*.mlmodelc`) as separate models, so adding `--trunk-bits` and `--depformer-bits`
     (defaulting to `--bits`) is trivial.
   - Mirror this in `palettize.Palettizer` and `train.py` (`--palettize-trunk-bits`,
     `--palettize-audio-bits`) so we can train **Arm 1: 4-bit trunk + 6-bit slices** cleanly.
2. **Allow standard depformer models in `train.py:485`:**
   - Remove the `checkpoint_info.audio_heads not in (heads.KIND, slices.KIND)` restriction so both
     `dep10`-style students and the full 3B ([Part 5](05_3b_on_phone.md)) can use `--palettize-bits 4`
     (`palettize.PALETTIZED` already matches all main and depformer linear weights).
3. **Late-stage table freeze (`--palettize-freeze-after`):**
   - At 4 bits (only 16 centroids per group), refitting k-means tables in the final steps causes
     discrete centroid jumps right before snap. Add a step threshold after which `Palettizer.refit()`
     freezes the tables (saved into the trainer checkpoint / deterministically frozen from the last
     refit step) while weights settle onto fixed centroids for the final ~25% of training.
4. **Port `npu_agree.py` to `inference.core.lm`:**
   - Needed to measure exact Core ML Neural Engine argmax agreement (Text, Codebook 0, 1–7, 8–15,
     All-16) on 4-bit QAT vs. 6-bit QAT and bf16.

### 4.3 Core ML 4-bit QAT training recipe

- **Start checkpoint:** Stage 3's **unquantized** checkpoint (post frozen-trunk slice refit; never
  chain from a snapped 6-bit model).
- **Teacher (self-distillation):** Stage 3's own frozen bf16 weights (`--teacher-weight <Stage 3>
  --teacher-config weights/student_slices14_clean/config.json`). Self-distillation preserves Stage
  2's timing/EOS and Stage 3's voice instead of re-introducing teacher-forced lag.
- **Data & weights:** `curation_anneal.parquet` (Tier 2, 5,000 h balanced 50/50) + `REPEAT_40K` +
  `--room-share 0.5 --single-row-share 0.3`, keeping `--first-codebook-weight 10
  --acoustic-ar-weight 3`.
- **Precision:** **disable `--fp8`** during QAT (do not stack FP8 quantization error on top of
  4-bit STE). Prefer **fp32 AdamW** (`--park-states` on 32 GB 5090; fits easily on 80 GB H100/H200)
  because 4-bit QAT runs at low LR (`1e-6`–`3e-6`) where fp32 master weights avoid stochastic
  rounding jitter near quantization boundaries.
- **Step 1 — Cheap LR probe (1,500 steps constant, ~30–45 min per arm):**
  - At 6-bit, initial self-distill KL is ~0.003 so `5e-7` was optimal (`2e-6` rose). At **4-bit**,
    initial quantization KL is much larger (~0.05–0.15), so `5e-7` is usually too slow.
  - Probe **`1e-6`**, **`2e-6`**, and **`5e-6`** at `--batch-frames 4096` (or `8192` on H100) with
    `--palettize-refit 100`. Pick the highest LR whose palettized validation KL and FLEURS dev chrF
    improve smoothly without oscillating.
- **Step 2 — Full QAT run (cosine schedule, 5% warmup):**
  - **Budget:** `8,000–12,000` updates (~2–4 h on H100 / 5090), validating every `2,000` updates
    (remember `--palettize-refit 100` must divide `--save-every`).
  - **Refit cadence:** `--palettize-refit 100` for the first 75% of updates, then freeze tables for
    the final 25% (`2,000–3,000` updates) as LR decays toward 0.
- **Step 3 — Ablation order (run Arm 1 first, then Arm 2 against 6-bit control):**
  1. **Control (6-bit QAT):** proven recipe (`--palettize-bits 6 --palettize-refit 100 --lr 5e-7
     --max-steps 4000`).
  2. **Arm 1 — Mixed `4-bit trunk + 6-bit slices`** (`~868 MB`, `~59–61 ms` on A15): highest
     chance of zero voice loss while capturing the full `−14 ms` trunk speedup.
  3. **Arm 2 — Uniform `4-bit trunk + 4-bit slices`** (`~743 MB`, `~53–55 ms` on A15): ship if
     voice scores and ASR WER hold within tolerance of Arm 1.
- **Step 4 — Snap & export:**
  ```bash
  python -m training.student.snap --weight runs/<qat_run>/best_stepNNNNNN.safetensors \
    --bits 4 --audio-bits 6 --tables runs/<qat_run>/trainer_stepNNNNNN.pt --out weights/<name>_pal4_6.safetensors
  python -m inference.convert.convert_mlx --checkpoint weights/<name>_pal4_6.safetensors --config <config> \
    --mimi <mimi> --out-dir <bf16_dir>
  python -m inference.coreml.export_lm_coreml <bf16_dir> <out_dir> --bits 4 --audio-bits 6
  python -m inference.coreml.export_mimi_coreml --decoder-codebooks 16 ...
  ```

### 4.4 Acceptance gates for 4-bit QAT (vs. 6-bit QAT control)

Adopt 4-bit QAT over 6-bit **only if** it passes every gate below:

| Gate | Criterion vs. 6-bit QAT control |
|---|---|
| **GPU 13-set + short-turn chrF** | Within **`≤ 0.3 chrF`** (paired bootstrap, seed 43), neither direction regressing, repeat sets `≥ 60` chrF |
| **Voice match & clarity** | `mean_speaker_sim` within `0.01`, `mean_hnr_db` within `0.3 dB` on FLEURS + user mic clips |
| **Speech intelligibility (new)** | **Qwen3-ASR WER** on decoded EN→VI and VI→EN speech within `+0.5%` abs of 6-bit (missing in prior student releases) |
| **Core ML Neural Engine agreement** | `npu_agree.py` on M4 Pro ANE: Text `≥ 98.5%`, Codebook 0 `≥ 95%`, All-16 **`≥ 88–90%`** (vs. 77.9% 4-bit PTQ) |
| **Exact export parity** | Snapped weights recovered bit-for-bit from compiled `.mlmodelc`; **0 CPU ops** in compute plan; chunked online-softmax (`_ATTN_CHUNK = 250`) active; `lm-direction.bin` verified in `swift_gate.py` |
| **iPhone A15 10-min sustained** | `HibikiBench` wired from cool: **`< 80 ms/frame`** (p90 `< 80 ms`), lag `~0 s`, flat thermals, clean Speech Live listening |

### 4.5 The 16L–18L Student Unlock (if 4-bit QAT passes on 14L)
If Arm 1 (`4b trunk + 6b slices`) or Arm 2 (`4b + 4b`) passes all gates on the 14-layer trunk:
- A **16-layer 4-bit trunk (`561 MB`, `~32 ms` A15)** or **18-layer 4-bit trunk (`631 MB`, `~36 ms`
  A15)** is still smaller and faster than today's 14-layer 6-bit trunk (`738 MB`, `43 ms`).
- Run a quick 15-minute dummy Core ML `HibikiBench` check on A15 for `16L` and `18L` at 4-bit +
  `9 × 1024 × 3`, then train the deepest trunk that holds `< 68 ms` p90 sustained on A15 using the
  exact Stages 1–4 recipe above.

---

## 5. Android Snapdragon deployment path

- **Port `direction.weight` first** into `onevoice-ai-challenge`'s ONNX export & `app/android/`'s
  C++ `engine.h` (1 host vector addition per frame, identical to Swift `NeuralLM+Host.swift`).
- **Snapdragon 8 Gen 3 / 8 Elite / 8 Elite Gen 5:** ship the new **3B** directly in `w8`
  ([Part 5](05_3b_on_phone.md); already measured `48.9–91.7 ms/frame` in 1 process).
- **Snapdragon 8 Gen 1 (Xperia 1 IV, 1.8–2.2 GB/process NPU limit):**
  - Export the clean-start student in `w8` first (1 process if it fits `≤ 1.8 GB` NPU map, e.g.
    10L–12L, or 2 processes if 14L).
  - If `14L + wide slices` in `w8` exceeds 80 ms on 8 Gen 1, implement **uniform per-channel INT4
    QAT (`w4a16`)** alongside `w4_ranges.py` activation-weighted initialization so the 64 ms `w4`
    path stops dropping words and names.
