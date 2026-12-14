# Training From Upstream 3B on the 40k-Hour Dataset

Date: 2026-12-11 (updated from 2026-12-05; reflects repo state through `5d1afa47` / PR #294)

Plan for training the two-way Vietnamese ↔ English 3B teacher **cleanly from upstream
`kyutai/hibiki-zero-3b-pytorch-bf16`** on the curated ~40k-hour real-speech dataset
([01_data_and_curation.md](01_data_and_curation.md),
[data-40k](../agent-memory/data-40k.md), [curation](../agent-memory/curation.md)), and deploying
it to phones via a **clean-start student with 4-bit QAT** ([04_phone_student.md](04_phone_student.md))
and **direct 3B on-device compression** ([05_3b_on_phone.md](05_3b_on_phone.md)).

## Documents in this plan

| Doc | Scope |
|---|---|
| [01_data_and_curation.md](01_data_and_curation.md) | Unified data plan: real-in→TTS-out & ~5% repeat-row routing, completed 40k caches (`curation-40k.parquet`), length-aware Tier 2 (`curation_anneal.parquet`), early-decay cut (`curation_decay.parquet`), short-turn data & eval sets |
| [02_sft_recipe.md](02_sft_recipe.md) | Clean `vi6k` + direction-toggle init, proven H100/H200 `--bf16-adamw` recipe (20,962 frames/s), completed Phase 1 & 40k stable runs (`upstream_40k_rep` stopped at 171,000), ready-to-launch `upstream_40k_decay` + preemption-safe 5-checkpoint averaging |
| [03_grpo_and_eval.md](03_grpo_and_eval.md) | Anchored GRPO (`β = 0.02`) with suffix-mean advantage scaling, 30% short turns & repeat rows on 40k caches, essentials validation, full ship gates (including short turns & direction toggle) |
| [04_phone_student.md](04_phone_student.md) | Clean-start phone student plan (direct-cut wide slices vs. depformer, direction-toggle inheritance, 4-stage distillation, **full 4-bit QAT recipe** for Core ML ANE & Android QNN, 16–18L unlock) |
| [05_3b_on_phone.md](05_3b_on_phone.md) | Running the full 28-layer 3B directly on phone (real A15 `123 ms` & Snapdragon timings, 9-step depformer fusion, **4-bit QAT** & mixed 3b-FFN QAT, vocab pruning, `ctx=1500`, iPhone 18 Pro / A17+ / A15 / Android profiles) |

---

## Architecture decision: keep upstream 3B, do not train a new architecture from scratch

We keep **Hibiki-Zero 3B** as the teacher architecture and start from its upstream weights (with the
`vi6k` tokenizer swap and explicit `direction` LUT conditioner), rather than designing or training
a new architecture from random initialization.

```text
                       ┌────────────────────────────────────────────────────┐
  ~35k h real-in data  │  Teacher: upstream Hibiki-Zero 3B (+ vi6k + dir)   │
  + ~5% repeat rows  ──┼─► WSD SFT (constant → decay + avg) ─► Anchored GRPO│
  + 30% short turns    └───────────────────────┬────────────────────────────┘
                                               │
                 ┌─────────────────────────────┴──────────────────────────────┐
                 │ Path A: Phone Student                                      │ Path B: Direct 3B on Phone
                 │ (04_phone_student.md)                                      │ (05_3b_on_phone.md)
                 ▼                                                            ▼
  ┌────────────────────────────────────────────┐   ┌────────────────────────────────────────────┐
  │ Direct-cut 14L (+ 16–18L w/ 4b QAT)        │   │ Full 28L + fused 9-step depformer          │
  │ + 9×1024×3 wide slices (16 cb, dir toggle) │   │ + 4-bit QAT (or 3b-FFN/4b-attn for A15)    │
  │ ─► Joint distill ─► OPD+GRPO ─► Refit      │   │ + 12k vocab prune + ctx=1500               │
  │ ─► 4-bit / 6-bit QAT ─► Core ML / QNN      │   │ ─► Core ML (iPhone 15–18 Pro, A15) / QNN   │
  └────────────────────────────────────────────┘   └────────────────────────────────────────────┘
```

### Why not a new architecture from scratch

1. **Pretraining gap:** Upstream 3B inherits Moshi's ~7M hours of audio pretraining (Mimi's
   16-codebook residual acoustics, voice continuity, full-duplex timing) plus a pretrained text LM.
   ~35–40k hours of paired translation data is ~175× smaller. Cutting the 3B down to a 10–14 layer
   student—which *still kept* pretrained layers—fell ~14 chrF short on plain SFT before distillation
   ([phone-student](../agent-memory/phone-student.md)); a random-init model keeps none of them.
2. **None of the current bottlenecks are 3B architectural limits:**
   - *On-device latency:* On Apple Neural Engine, the full 6-bit 3B already runs at `123 ms/frame`
     on an A15 (`release/twoway_grpo1400_coreml6`, [lm-npu](../agent-memory/lm-npu.md#the-3b)) and
     on Snapdragon 8 Gen 3 / 8 Elite at `48.9–91.7 ms/frame` w8
     ([android-app](../agent-memory/android-app.md#models)). Fusing the 3B's depformer to 9 steps +
     **4-bit QAT** brings the full 3B under `80 ms/frame` on modern phones and even approaches A15
     real time, while a clean-start **14–18L student + 4-bit QAT** gives comfortable `< 65 ms`
     sustained thermals on 6 GB A15 and Snapdragon 8 Gen 1.
   - *Mimi codec quality on Vietnamese:* Mimi 16 codebooks sits between Opus 12 and 6 kbps in both
     languages ([teacher-next](../agent-memory/teacher-next.md#mimi)); plain EN→VI generated speech
     has 4.0% WER. Dropping codebooks 8–15 on the 3B hurt `speaker_sim` by `−0.06` to `−0.07`
     (`−0.08` to `−0.20` on mic clips), confirming 16 codebooks matter for speaker likeness.
   - *Wrong-language outputs:* Fixed structurally by real-speech-only inputs + the explicit
     `direction` LUT toggle trained with ~5% repeat rows in both directions (`fleurs-vi/dev/repeat`
     67.69, `fleurs-en/dev/repeat` 64.58 at `upstream_40k_rep` 171,000).
   - *Short 1–5 s turns:* Addressed via `yodas_en` / `vietspeech` short clips, a length-aware
     Tier 2 voice bar, `--single-row-share 0.3` in decay & GRPO, and dedicated 400-row short eval
     sets (`giga-heldout/short`, `yodas-en/short`; +10 chrF on `yodas-en/short` from 40k data).
3. **Where architectural changes *do* belong:**
   - **Phone students** distilled cleanly from the new 3B teacher (direct-cut wide slices with
     **4-bit QAT**, unlocking 16–18L trunks on A15, and optional grouped depformer / EN+VI vocab
     pruning).
   - **Direct 3B compression** (9-step fused depformer + **4-bit QAT** + vocab pruning + `ctx=1500`).

---

## What changed vs. the legacy 5-stage chain

| Dimension | Legacy chain (`twoway_final` → `grpo1400`) | Clean upstream 3B run (2026-12-11) |
|---|---|---|
| **Start checkpoint** | 5-stage VI→EN chain, then `vi6k` swap | `upstream 3B` → `vi6k` swap → `direction` toggle directly |
| **Direction control** | Auto-detect from voice (18–22/100 OneVoice wrong-language) | Explicit `direction` LUT conditioner + ~5% real-target repeat rows both ways (`REPEAT_40K`) |
| **Source realism** | ~80% of EN→VI heard voice-cloned English; 91% real EN was audiobooks | 100% real human speech in → voiced speech out (~12.9k h VI + ~22.1k h EN in Tier 1; 0% TTS sources) |
| **Synthetic YouTube TTS** | Unmeasured (`viVoice` ~21% synthetic) | Scored with Spectra-AASIST3 across all new pools & `viVoice`; dropped pre-MT on 40k & in Tier 2 / decay |
| **Causal timing** | Trained without `start_floor` (20–30% early EN→VI anticipation) | `--pair-cache-dir` `start_floor` active from update 0 |
| **Room noise in SFT** | Digital silence (`--room-share 0`); only GRPO saw rooms | `--room-share 0.5` from step 0 across SFT and GRPO |
| **Short 1–5 s turns** | Starved by 5–22.4 s ingest floor; 10% single-row streams | 2–5 s YODAS/VietSpeech turns, length-aware Tier 2 voice bar, `--single-row-share 0.3` in decay & GRPO, short eval gates |
| **Optimizer & speed** | fp32 AdamW, 4,608 frames (`~15.9k` frames/s) | `--bf16-adamw`, 8,192 frames, zero host syncs, delayed-timeline loss (`20,962` frames/s on H100) |
| **LR & schedule** | Fixed cosine per stage | WSD `--schedule constant` (`3e-6`) → quality-annealed `--schedule decay` (`curation_decay.parquet`) + 5-checkpoint `average.py` |
| **GRPO** | Unanchored (EOS fell `0.83 → 0.68`), raw suffix sum advantages | Anchored (`--kl-coef 0.02`), suffix-mean scaled advantages (PR #294), 30% short turns + repeat rows |
| **Phone deployment** | Grafted 6-bit slices (hoarse) or 10L 8-cb depformer (`39.48` chrF) | Clean-start direct-cut student + **4-bit QAT** (iOS ANE & Android QNN), and 4-bit QAT direct 3B for modern phones |

---

## Execution status & remaining budget (as of 2026-12-11)

Compute runs on **Modal (`H100!`, 20,962 frames/s / 0.36 s per 8,192-frame update)** and **HF Jobs
(`h200`, 700 W)** via `training/launch/cloud/box.py` + `modal_app.py` / `hf_job.sh`
([cloud-sft](../agent-memory/cloud-sft.md)). Phone student distillation & QAT also run cleanly on
an **RTX 5090** (`--bf16-adamw --park-states`, ~40% cheaper per frame).

| Stage | Status (2026-12-11) | What ran / runs next | Remaining GPU time | Gate to proceed |
|---|---|---|---:|---|
| **0. Data, 40k caches & curations** | **DONE** | All 40k caches built & manifest-pushed (1,936 shards both ways); `curation-40k.parquet` (Tier 1), `curation_anneal.parquet` (Tier 2), Modal 4×L40S audio scan (1.98M rows), `curation_decay.parquet` (13,057 source h) on Hub | 0 h | Complete |
| **1. Phase 1 SFT + GRPO check** | **DONE** | `upstream_stable` (108k steps, 13.1k h) + `grpo_upstream` (1k steps, β=0.02): validated direction toggle, anchored GRPO, EN→VI lift (+1.51 / +10.16 noisy) | 0 h | Complete |
| **2. 40k WSD stable SFT** | **DONE** | H100 speed loop (+10.9%); `upstream_40k` (45k) → `upstream_40k_rep` (171,000 steps with 5% VI repeats; 11-set mean plateaued at 41.2–41.6, FLEURS dev 42.09/43.45, repeat 67.69/64.58) | 0 h | Stopped cleanly at 171,000 |
| **3. WSD decay + averaging** | **RUNNING (`c609c987`, HF Jobs `h200`, from 2026-12-11 10:48 +07)** | `upstream_40k_decay` from 171k pair on `curation_decay.parquet` (103,198 updates at 0.353 s), `--single-row-share 0.3`, essentials 4-set val every 5k ([cloud-sft](../agent-memory/cloud-sft.md#runs)), keep 5 & `average.py` | ~11.5 h H200 | Final vs. 5-ckpt average beats 171k on FLEURS dev, short turns & voice |
| **4. Anchored GRPO** | **NEXT** | `box.py grpo-profile` on H200 (`--single-row-share 0.3`), then anchored GRPO (`β = 0.02`, suffix-mean advantages, `GRPO_DATA`) ~1,400–2,000 updates | ~8–12 h H200 | Beats `grpo1400` on test sets, cuts short-turn EO & passes all health/latency gates |
| **5. Full eval & teacher release** | **NEXT** | 11 test sets + `en-vi-val-en-noisy` + `giga-heldout/short` + `yodas-en/short` + `onevoice-en` + `user5` + voice/ASR WER + held-out rooms + LAAL | ~1.5 h | Passes all [Part 3](03_grpo_and_eval.md#3-full-evaluation--ship-gates) ship gates |
| **6A. Clean-start phone student + 4-bit QAT** | **NEXT** | Direct-cut `14L + 9×1024×3` (with direction toggle) → Joint distill → OPD+GRPO → Slice refit → **4-bit / 6-bit QAT** (then `16–18L` trunk if 4-bit passes) → Core ML + Android QNN ([Part 4](04_phone_student.md)) | ~20–35 h (5090 / H100) | `< 80 ms/frame` 10 min on A15 & 8 Gen 1, beats `student_grpo2000_coreml6` on chrF & voice |
| **6B. Direct 3B on phone + 4-bit QAT** | **NEXT** | Measure A17+/A18/A15 timing sweep → 9-step depformer refit → **4-bit QAT** (and mixed 3b-FFN if targeting A15) + vocab prune + `ctx=1500` → Core ML / QNN ([Part 5](05_3b_on_phone.md)) | ~4–10 h (H100 / 5090) | `< 80 ms/frame` 10 min on target phone (iPhone 18 Pro / A17+ / A15 / 8 Elite), beats student |
| **Remaining (3B teacher)** | | | **~21–27 h H100/H200** | |
