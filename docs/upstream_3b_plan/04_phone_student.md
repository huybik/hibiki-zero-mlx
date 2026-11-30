# Part 4: Phone Student Re-Architecture & Clean-Start Distillation

Back to [README.md](README.md) · Prev: [03_grpo_and_eval.md](03_grpo_and_eval.md) ·
Next: [05_3b_on_phone.md](05_3b_on_phone.md)

Once the new 3B teacher passes the ship gates in [Part 3](03_grpo_and_eval.md), do **not** keep
patching the legacy phone student (`release/student_slices_coreml6/`). Build the next phone student
cleanly from the new 3B teacher so it fixes the voice-likeness and architectural compromises left
over from the parallel-heads era.

---

## 1. Why re-architect the phone student from scratch

The shipping phone student (`student_slices_coreml6`) has a split history:
1. Its 14-layer trunk was originally cut and trained as a **parallel-heads student** (`both_heads_z`,
   delays `[0, 0, 1, 2, …, 8]`, no depformer).
2. Later, 9 depformer slices (`512 × 2`, teacher delays `[0, 0, 2, …, 2]`) were grafted onto that
   **frozen** trunk because unfreezing the heads trunk off-policy wrecked text chrF
   ([slices-runs](../agent-memory/slices-runs.md#off-policy-stages)).
3. Widening the slices to `1024 × 3` fixed audio clarity (`HNR 4.62 → 5.66 dB` on codebooks 0–7),
   **but did not fix speaker likeness** (`speaker_sim 0.204` vs. `0.285` on the depformer student),
   and unfreezing the trunk for 500 joint steps again collapsed FLEURS EN→VI (`35.7 → 31.0`)
   ([slices-runs](../agent-memory/slices-runs.md#wide-slices)).

Root cause: **the trunk was never trained with depformer slices and teacher delays from the start.**

```text
Legacy path (compromised):
  old 3B ─► cut heads (delays 0..8) ─► train + GRPO ─► freeze trunk ─► graft slices (delays 0,2)
                                                                       └─ weak speaker_sim;
                                                                          unfreezing hurts text

Clean path (from new 3B teacher):
  new 3B ─► direct cut: 14L trunk + 9 wide slices (1024×3, warm-started from teacher layers 0,2,5)
              │   (teacher delays [0, 0, 2, ..., 2] from step 0 — zero delay mismatch)
              ▼
         Stage 1: Joint off-policy distillation (trunk + slices together, WSD)
              ▼
         Stage 2: On-policy distillation + GRPO (both terms, z-scored, zero teacher_leak)
              ▼
         Stage 3: Frozen-trunk slice refit (~2k updates — recovers HNR lost during GRPO)
              ▼
         Stage 4: QAT palettization finish (6-bit, or 4-bit QAT) ─► snap ─► fused Core ML export
```

---

## 2. Target architecture & A15 / NPU budget

Every phone architecture must stay comfortably inside the iPhone A15's **80 ms frame budget**
(sustained for 10 min without throttling; Mimi encode runs on GPU off the critical path;
[lm-npu](../agent-memory/lm-npu.md#speed)):

| Component (A15 ANE, 6-bit) | Current `512 × 2` slices | Direct-cut `1024 × 3` wide slices | With 4-bit QAT trunk + vocab trim (target upgrade) |
|---|---:|---:|---:|
| 14-layer trunk | ~43 ms (738 MB) | ~43 ms (738 MB) | **~25–29 ms** (~440 MB) |
| Fused `lm-depformer.mlmodelc` (9 slices) | ~11.5 ms (80 MB) | ~19–21 ms (377 MB) | ~19–21 ms (or ~14 ms at 4-bit/grouped) |
| Mimi decode (ANE) + Host | ~11 ms | ~11 ms | ~11 ms |
| **Total frame (budget: 80 ms)** | **~60–65 ms** | **~69–73 ms** | **~55–61 ms** (room for 16–18L trunk!) |

### Candidate 1 (Default — build first): Direct-cut Wide Slices (`14L + 9 × 1024 × 3`)
- **Trunk:** 14 layers spread across the new 3B teacher's 28 layers (`0, 2, 4, …` via `cut.py` or a
  direct `slices.py` cut that skips creating a heads model).
- **Audio head:** 9 depformer slices of `1024 × 3` (16 heads), warm-started directly from the new
  3B teacher's depformer layers `0, 2, 5` and all 16 output linears (`--audio-from` / `--audio-layers
  0,2,5`), step schedule `0, 1, 2, 3, 4, 5, 6, 7, 8, 8, …, 8` (`parallel_codebooks = 8`).
- **Delays:** Teacher's `[0, 0, 2, …, 2]` from step 0.
- **Why first:** Already supported end to end by `training/student/slices.py`, `hibiki_mlx.lm`,
  `export_lm_coreml.py` (single fused `lm-depformer.mlmodelc`), and Swift `NeuralLM`—zero runtime
  rewrite needed, ~69 ms/frame on A15, and directly tests whether a jointly-trained trunk closes the
  `speaker_sim` gap (`0.204 → ~0.30+`).
- **Codebook 8–15 check:** On the frozen-trunk wide student, decoding 8 codebooks still beat 16 on
  HNR (`5.66 vs 5.21 dB`). Re-test `cb8` vs `cb16` on the clean jointly-trained student; if cb 8–15
  still add noise, either ship `--decoder-codebooks 8` (free, already supported in
  `export_mimi_coreml.py`) or move to a grouped schedule below.

### Re-architecture upgrades to unlock more quality or speed

Prioritized by impact per unit of engineering risk:

| Upgrade | What changes | Expected win | Risk / work needed |
|---|---|---|---|
| **1. 4-bit QAT trunk (`--palettize-bits 4`)** | Train Stage 4 with 4-bit palettization on the trunk (keep slices at 6-bit if needed); plain 4-bit PTQ lost −4.1 chrF, QAT has not been tried yet | Shrinks 14L trunk `738 → 491 MB`, **−14 ms/frame on A15** — frees budget for a **16–18 layer trunk** (higher chrF) or cooler sustained thermals | Low: `--palettize-bits 4` already exists in `train.py` / `palettize.py`; verify NPU agreement & chrF vs 6-bit |
| **2. EN+VI text vocab pruning** | Prune the 48k multi-language vocab (`text_linear` is 98.3M params / 74 MB at 6-bit; 3 text tables = ~245M params) to only EN + VI + byte pieces | **−4 ms/frame** on A15, **−150+ MB** memory/bundle size, faster softmax on host | Medium: needs an id map across student cut, distillation loss (teacher→student vocab projection), `convert_mlx`, and Swift |
| **3. Grouped depformer slices** | Replace `[0]..[7], [8..15]` with 6 steps `[0], [1], [2], [3,4], [5,6,7], [8..15]` (or 8 sequential steps `dep_q=8` if 8 codebooks suffice) | Cuts depformer steps 9 → 6 (~61–63 ms/frame at `512 × 3`) or removes noisy cb 8–15 completely if `dep_q=8` | Low–medium: small change in `slices.py` + `DepformerStep` export |
| **4. Device-tiered trunks (A17 Pro / A18+)** | Measure 16–20L trunk + `1024 × 3` on an 8 GB A17 Pro / A18 before locking one size for all phones | Near-3B text & voice quality on current iPhones while keeping 14L for A15 | Low: same code, just a second cut + bench |
| **5. Continuous latent / flow-matching audio head** | Predict Mimi's continuous latent directly in 1–2 NPU steps instead of 16 discrete RVQ codebooks | Eliminates discrete residual codebook error accumulation and multi-step sampling | High (R&D): new loss, new Core ML Mimi latent decoder, breaks direct token-KL distillation from the 3B's depformer |

**Recommendation:** Build **Direct-cut Wide Slices (`14L + 9 × 1024 × 3`)** first as the clean
baseline from the new 3B teacher, then immediately test **4-bit QAT** (highest ROI: already wired
in `train.py`) and **cb8 vs cb16** before investing in vocab pruning or grouped slices.

---

## 3. Clean-start training recipe (4 stages)

Cut directly from the new 3B teacher (`weights/grpo_upstream3b_best.safetensors`). Add a direct
cut path (or cut via `cut.py --num-layers 14 --codebooks 16` followed immediately by `slices.py
--dim 1024 --num-heads 16 --layers 3 --parallel 8 --audio-from <new 3B> --audio-layers 0,2,5`
before any training).

### Stage 1 — Joint off-policy distillation (trunk + slices together)
Unlike the legacy frozen-trunk workaround, **train the whole student jointly** because both trunk
and slices start cleanly from the new 3B teacher:
- **Objective:** `train.py --teacher-weight <new 3B>` (forward `KL(teacher ‖ student)` on every
  token, chunked KL, `--fp8 --fp8-teacher all` on Blackwell / bf16 on H100).
- **Loss weights:** `--first-codebook-weight 10 --acoustic-ar-weight 3` (gives acoustic codebooks
  1–7 54% of audio loss instead of 6.1%, matching [student-slices](../agent-memory/student-slices.md#training));
  keep `--text-loss-weight 1.0`, `--audio-loss-weight 1.0`.
- **Data:** Curated new caches (`--curation curation_broad.parquet`, `--room-share 0.5`,
  `--pair-cache-dir` active).
- **Schedule (WSD):**
  - Profile batch size first (`8,192` vs `12,288` frames on H100 / 5090 with `--bf16-adamw`).
  - Run a quick 1,500-step LR check (`3e-5`, `5e-5`, `1e-4` — students warm-started from a 3B
    teacher peak around `3e-5`–`5e-5`, [phone-student](../agent-memory/phone-student.md#training-a-student)).
  - `--schedule constant` until validation KL and free-running chrF / `speaker_sim` / `HNR`
    plateau (~50k–100k updates; monitor both text and voice every 8,000 updates).
  - `--schedule decay` (~10% tail) on `curation_anneal.parquet` (Tier 2), fresh `--seed`,
    continuing `--optimizer-state`, then `average.py` on the final 3–5 checkpoints.

### Stage 2 — On-policy distillation + GRPO (both terms, z-scored)
Fixes exposure bias, length ratio, and latency while anchoring to the new 3B teacher:
- `grpo.py --teacher-weight <new 3B> --lr 1e-6 --room-share 0.5` with z-scored advantages (both
  terms on; plain GRPO collapses students, and `--reward-coef 0` alone hurt slices clarity and
  latency in `opd_slices`).
- **Advantage over the legacy heads student:** Because delays match the teacher's `[0, 0, 2, …, 2]`,
  `teacher_leak` is zero (no misaligned lookahead).
- Use the new curated real-speech caches (same as the 3B's GRPO), `--park-states` on 32 GB cards,
  and stop after two validations without a new best on selecting chrF or mean of all sets.

### Stage 3 — Frozen-trunk slice refit (~2,000 updates)
GRPO's BLEU rewards move audio tokens and drop HNR by ~0.8–1.0 dB (`both_slices_z`: `4.59 → 3.60 dB`).
Follow Stage 2 with a short **frozen-trunk** off-policy distillation of the slices alone:
- `train.py --freeze-trunk --teacher-weight <new 3B> --curation curation_anneal.parquet`
- `--lr 5e-5`, cosine over `2,000` updates, fresh AdamW, `--first-codebook-weight 10 --acoustic-ar-weight 3`.
- Recovers full HNR and improves `speaker_sim` while keeping Stage 2's text trunk bit-for-bit intact.

### Stage 4 — Palettization QAT finish, snap, and Core ML export
- **6-bit baseline finish** (proven recipe): from Stage 3's final weight, self-distill against its
  own bf16 weights (`--teacher-weight` and `--teacher-config` = Stage 3's) with `--palettize-bits 6
  --palettize-refit 100 --lr 5e-7 --max-steps 4000` (cosine, 5% warmup), then snap via
  `python -m training.student.palettize --weight CKPT --bits 6 --out SNAPPED`.
- **4-bit QAT trial** (optional upgrade): repeat Stage 4 with `--palettize-bits 4` (longer budget,
  e.g., 8k–16k updates, probe LR `1e-6`–`5e-6`), and adopt only if test chrF stays within ~0.3 of
  6-bit and voice scores hold.
- **Export & verify on Mac + iPhone:**
  1. `convert_mlx.py` (bf16) → `export_lm_coreml.py --bits 6` (or `4`) → fused `lm-depformer.mlmodelc`
     + `export_mimi_coreml.py --decoder-codebooks 16` (and test `--decoder-codebooks 8`).
  2. Verify 0 CPU ops in the Core ML compute plan and chunked online-softmax attention active
     (`_ATTN_CHUNK = 250` for long-context stability).
  3. Run `swift_gate.py` on Mac (20 FLEURS rows each way) + `test_sets.sh` on GPU (13 sets + LAAL +
     voice scores) + `arch_ab` listen check on the user's mic clips.
  4. **Phone gate:** 10 minutes sustained in `HibikiBench` on iPhone 13 Pro Max (A15), wired, from
     cool — must hold **< 80 ms/frame** (p90 < 80 ms), lag ~0 s, and clean voice in Speech Live.
  5. **Add speech intelligibility check:** run Qwen3-ASR WER on decoded EN→VI and VI→EN output
     speech (missing from prior student evaluations) alongside `speaker_sim` and `HNR`.
