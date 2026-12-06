# Training From Upstream 3B on the 40k-Hour Dataset

Date: 2026-12-05

Plan for training the next two-way Vietnamese ↔ English 3B teacher **cleanly from upstream
`kyutai/hibiki-zero-3b-pytorch-bf16`** on the curated existing caches (Phase 1) and the ~40k-hour
dataset ([01_data_and_curation.md](01_data_and_curation.md),
[data-40k](../agent-memory/data-40k.md), [curation](../agent-memory/curation.md)).

## Documents in this plan

| Doc | Scope |
|---|---|
| [01_data_and_curation.md](01_data_and_curation.md) | Unified data plan: real-in→TTS-out & repeat-row routing, finished existing curation (`curation.parquet`), 40k pipeline status (ingest/cleanup/MT done; voicing/cache/augmentation next), two-tier curation, open decisions |
| [02_sft_recipe.md](02_sft_recipe.md) | Clean `vi6k` init from upstream 3B, cold-start LR & quiet-clip probe, WSD stable phase, quality-annealed decay branches, checkpoint averaging |
| [03_grpo_and_eval.md](03_grpo_and_eval.md) | Anchored GRPO on the new caches, full ship gates (quiet clips, wrong language, voice, rooms, LAAL), the explicit direction toggle |
| [04_phone_student.md](04_phone_student.md) | Clean phone student re-architecture (direct-cut wide slices, 4-bit QAT, vocab pruning, grouped slices) and 4-stage distillation → Core ML ANE recipe |
| [05_3b_on_phone.md](05_3b_on_phone.md) | Running the full 28-layer 3B directly on iPhone (depformer 9-step fusion, 4-bit / mixed 3b-FFN QAT, vocab pruning, `ctx=1500`, A15 vs. A17+/A18 budgets) |

---

## Architecture decision: keep upstream 3B, do not train a new architecture from scratch

We keep **Hibiki-Zero 3B** as the teacher architecture and start from its upstream weights, rather
than designing or training a new architecture from random initialization.

```text
                       ┌───────────────────────────────────────────────┐
  ~40k h curated data  │  Teacher: upstream Hibiki-Zero 3B (+ vi6k)    │
  (real EN + real VI) ─┼─► SFT (WSD + anneal) ─► Anchored GRPO         │
                       └──────────────────────┬────────────────────────┘
                                              │ distill (off-policy + on-policy)
                                              ▼
                       ┌───────────────────────────────────────────────┐
                       │  Phone student: 14-layer trunk + 9 slices     │
                       │  (6-bit Core ML, ~69 ms/frame on iPhone A15)  │
                       └───────────────────────────────────────────────┘
```

### Why not a new architecture from scratch

1. **Pretraining gap:** Upstream 3B inherits Moshi's ~7M hours of audio pretraining (Mimi's
   16-codebook residual acoustics, voice continuity, full-duplex timing) plus a pretrained text LM.
   ~40k hours of paired translation data is ~175× smaller. Cutting the 3B down to a 14-layer
   student—which *still kept* 14 pretrained layers—fell ~14 chrF short on SFT before distillation
   ([phone-student](../agent-memory/phone-student.md)); a random-init model keeps none of them.
2. **None of the current bottlenecks are 3B architectural limits:**
   - *On-device latency (16-step sequential depformer too slow for A15 ANE):* already solved by
     distilling the 3B teacher into the `slices` phone student
     ([student-slices](../agent-memory/student-slices.md)).
   - *Mimi codec quality on Vietnamese:* measured against Opus 12/6 kbps on FLEURS and
     `giga-heldout` ([teacher-next](../agent-memory/teacher-next.md#mimi)). Mimi 16 codebooks sits
     between Opus 12 and 6 kbps in both languages; Vietnamese WER loss is ASR fragility, not Mimi,
     and plain EN→VI generated speech has 4.0% WER.
   - *Wrong-language outputs (OneVoice 18/100 EN→VI, user's VI mic clips):* caused by ~80%
     voice-cloned English sources, 91% audiobook real English, and no noisy English in training—not
     3B capacity ([two-way](../agent-memory/two-way.md#wrong-language)).
3. **Where a new architecture *does* belong:**
   - **Phone students** distilled from the new 3B teacher (e.g., grouped depformer or a
     flow-matching audio head if on-device quality/latency needs more headroom).
   - Only if you later switch product paradigms away from frame-synchronous Mimi LM altogether
     (e.g., streaming ASR/encoder + pretrained multilingual LLM + streaming voice-cloning TTS),
     which is a separate multi-month R&D track.

---

## What changes vs. the legacy 5-stage chain

The shipped teacher (`release/twoway_grpo1400/`) was built through a 5-stage chain:
`upstream 3B → run 1 (clean TTS VI→EN) → run 2 (noisy TTS) → round 3 (1.7k h tranche) → round 4
(6.7k h tranche) → vi6k swap → twoway_sft (2 epochs) → GRPO`.

Starting fresh from upstream 3B on the curated 40k-hour dataset fixes the accumulated issues from
step 0:

| Dimension | Legacy chain (`twoway_final` → `grpo1400`) | Clean upstream 3B run |
|---|---|---|
| **Start checkpoint** | 5-stage VI→EN chain, then `vi6k` swap | `upstream 3B` → `vi6k` swap directly (no legacy drift) |
| **Source realism** | ~80% of EN→VI heard voice-cloned English; 91% of real EN was Libriheavy | Strictly real human speech in → voiced speech out (~22.6k real EN, ~14.1k real VI across Phases 1–2; 0% TTS sources) |
| **Direction symmetry** | Symmetric flip (noisy VI became EN→VI targets; TTS became sources) | Real-in→TTS-out + asymmetric `--curation`; opposite caches supply `--pair-cache-dir` (`start_floor`) and ~5% `--repeat-cache-dir` repeat rows |
| **Synthetic YouTube TTS** | Unmeasured (viVoice ~18–34% synthetic) | Scored with Spectra-AASIST3 across all new pools & viVoice; dropped before translation on new pools |
| **Causal timing** | Trained without `start_floor` (20–30% EN→VI anticipated English >1 s) | `--pair-cache-dir` `start_floor` active from update 0 |
| **Room noise in SFT** | Digital silence (`--room-share 0`); only GRPO saw rooms | `--room-share 0.5` from step 0 |
| **Short turns & late starts** | Added mid-chain; 5–22.4 s ingest floor starved short turns | 10–15% 2–5 s turns, `SINGLE_ROW_STREAMS`, `LATE_START` from step 0 |
| **Noise & level aug** | 6.7 h OpenSLR 28 bank; level-stage mismatch broke quiet VI clips | Expanded noise bank + level-aligned gain range; gated on quiet quartile |
| **LR & schedule** | Fixed cosine per stage (`3e-6` / `2.25e-6`) | Cold-start LR probe → WSD `--schedule constant` → quality-annealed `--schedule decay` + `average.py` |
| **GRPO** | Unanchored (EOS fell 0.83 → 0.68), old 500-shard `en_speech` mix | Anchored GRPO (`--kl-coef 0.02`) on new diverse caches + rooms |

---

## Execution order and rough budget

Estimates assume a 700 W H100 SXM (~$2/h; SFT rule of thumb is ~1.21 H100-h per 1,000 directional
source hours at 4,608-frame updates, [sft-speed](../agent-memory/sft-speed.md)). An RTX 5090 with
`--bf16-adamw` runs ~2.2× slower at ~40% lower cost per frame
([sft-speed-5090](../agent-memory/sft-speed-5090.md)).

| Stage | What runs | Rough H100 time | Gate to proceed |
|---|---|---:|---|
| 0. Data & caches | Existing curation (`curation.parquet`) + 40k ingest, Spectra cleanup & MT (10.07M rows) **done**; finish voicing, cache build, expanded noisy encode & Tier 2 cut | separate (data prep) | Phase 1 (13.1k h) already training; Phase 2 caches + Tier 1 & Tier 2 parquets verified |
| 1. Cold-start probes | 3-arm LR probe (5k–10k steps each from `upstream_vi6k`) + quiet-clip level check | ~3–5 h | Stable loss, Vietnamese pieces adapting cleanly, quiet FLEURS-vi quartile healthy |
| 2. WSD stable SFT | 1 full pass (`--schedule constant`) on ~35–40k directional hours (extend past 1 pass if 50%→100% still climbs) | ~45–55 h | Val loss & free-running chrF climbing cleanly, voice scores holding |
| 3. WSD decay branches | Branch A (~50% pair) and Branch B (~100% pair), ~10% decay each on Tier 2 clean subset + `average.py` (deferred, user 2026-12-05: the stable phase runs epochs until no clear gain and continues on new data; GRPO starts on its best: [upstream-sft](../agent-memory/upstream-sft.md#decision)) | ~8–10 h | B beats A (or shows saturation); beats `twoway_final` on both directions and quiet clips |
| 4. Anchored GRPO | 200-step β=0 vs 0.02 probe, then ~1,400–2,000 updates from winning SFT branch | ~10–14 h | Beats `grpo1400` on 11 test sets, cuts OneVoice wrong-language & passes all gates |
| 5. Full test & release | 11 test sets + `en-vi-val-en-noisy` + `onevoice-en` + `user5` + voice/ASR + held-out rooms + LAAL | ~1.5 h | Ship as new teacher; proceed to [Part 4](04_phone_student.md) |
| 6. Phone deployment | **Path A (student):** direct-cut `14L + 9 × 1024 × 3` slices → distill → Core ML ([Part 4](04_phone_student.md))<br>**Path B (direct 3B):** fused 9-step dep + 4-bit / 3b-FFN QAT + vocab prune → Core ML ([Part 5](05_3b_on_phone.md)) | ~25–40 h (5090) for student; ~4–10 h for 3B QAT | Holds `< 80 ms/frame` 10 min on target iPhone, beats `student_slices_coreml6` on chrF & voice |
| **Total (3B teacher)** | | **~68–85 h H100 (~$135–170)** | |
