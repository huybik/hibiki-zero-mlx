# Part 2: SFT Recipe From Upstream 3B

Back to [README.md](README.md) · Prev: [01_data_and_curation.md](01_data_and_curation.md) ·
Next: [03_grpo_and_eval.md](03_grpo_and_eval.md)

This document covers full-model SFT starting cleanly from `kyutai/hibiki-zero-3b-pytorch-bf16`
using `training/finetune/train.py` through `training/h100.sh run`.

---

## 1. Clean initialization (upstream 3B → `vi6k` swap)

Do **not** initialize from `twoway_final` or `grpo_twoway_best1400`. Initialize directly from the
upstream base checkpoint onto the 6k Vietnamese tokenizer swap
([vi-tokenizer](../agent-memory/vi-tokenizer.md)):

```bash
python -m training.vi_tokenizer.init_weights \
  --model-weight weights/hibiki_zero_3b_upstream.safetensors \
  --init-map weights/tokenizer_spm_48k_multi6_2_vi6k_init.json \
  --out weights/upstream_3b_vi6k.safetensors
```

What this does and implies:
- Replaces 6,000 unused slots in `text_emb`, `depformer_text_emb`, and `text_linear` with the mean
  of each new Vietnamese piece's base-tokenizer subword/byte split; records
  `text_tokenizer = tokenizer_spm_48k_multi6_2_vi6k.model` in metadata.
- Every English row in `en_speech` tokenizes identically to upstream; base-tokenizer `vi-en` shards
  load cleanly with the ~0.025% reassigned-slot rows dropped automatically.
- **Cold-start difference vs. prior runs:** Unlike `twoway_sft` (which started from Round 4 with
  ~38.5 FLEURS-vi chrF), `upstream_3b_vi6k.safetensors` starts with **near-zero Vietnamese**
  comprehension and generation, and 6,000 freshly averaged text embeddings. Both the learning rate
  and total pass count must be calibrated for a cold language start, not a gentle continuation.

---

## 2. Step 1 — Cold-start LR & quiet-clip probe (mandatory gate)

The project's old LR ceiling (`2.25e-6` at 4,608 frames; `3e-6` at 8,192 frames) was measured by
continuing *already fine-tuned* checkpoints (`run2`, `twoway_final`), where higher rates knocked
back existing Vietnamese weights. Upstream Hibiki's language stage used `3e-5` at ~15× larger
batch.

Before committing ~45–55 H100 hours, run a cheap **3-arm probe** from `upstream_3b_vi6k.safetensors`
(~5,000–10,000 updates each, ~1–1.5 h per arm on H100, or on RTX 5090 with `--bf16-adamw`):

| Arm | Peak LR (at 4,608 frames) | Schedule | Purpose |
|---|---:|---|---|
| A (conservative) | `2.25e-6` | 5% warmup → cosine to 0 | Current continuation default |
| B (mid) | `5.0e-6` | 5% warmup → cosine to 0 | Faster adaptation of cold VI + 6k embeddings |
| C (aggressive) | `1.0e-5` | 5% warmup → cosine to 0 | Check if upstream 3B tolerates higher LR without silence collapse |

*(If training on an H200 at `--batch-frames 8192`, scale candidate LRs by `sqrt(8192 / 4608) ≈ 1.33×`.)*

**What to check on the probe before launching full SFT:**
1. **Stability:** finite `grad_norm`, no silence collapse (previous runs collapsed at `3e-5`–`5e-5`
   at small batch).
2. **Adaptation speed:** teacher-forced validation loss (both `vi-en` and `en-vi`), content word
   accuracy, and free-running FLEURS dev chrF in both directions at the end of the probe.
3. **Vietnamese piece leakage check:** confirm English outputs no longer emit the swapped Vietnamese
   pieces (expected right after `init_weights`, should clear quickly during early SFT).
4. **Quiet-clip sanity check:** split FLEURS-vi dev by raw RMS quartiles (especially `< −32.5 dBFS`)
   to confirm the new noisy cache's level distribution does **not** reproduce the Nov 23 quiet-clip
   gap ([exposure-bias-runs](../agent-memory/exposure-bias-runs.md#the-quiet-clips)).

---

## 3. Step 2 — WSD stable phase (`--schedule constant`)

Use **Warmup-Stable-Decay (WSD)** instead of a single fixed cosine so you do not have to guess the
exact epoch count before seeing the scaling curve
([sft-training](../agent-memory/sft-training.md#schedules-and-averaging)).

### Required flags and invariants (all active from step 0)

| Flag / mechanism | Setting | Why (lesson from prior runs) |
|---|---|---|
| `--model-weight` | `weights/upstream_3b_vi6k.safetensors` | Clean upstream start |
| `--curation` | `curation_broad.parquet` (Tier 1) | Asymmetric quality gates ([Part 1](01_data_and_curation.md#6-two-tier-curation-tables-for-wsd-training)) |
| `--pair-cache-dir` | Paired opposite-direction caches for every train/val cache | Enforces causal `start_floor` from update 0 (fixes 20–30% early EN→VI anticipation) |
| `--room-share` | `0.5` (with `--bank-dir` fetched first) | Teaches quiet in real room noise during SFT, not only GRPO |
| `--schedule` | `constant` | Stable phase of WSD; decay happens in separate branches |
| `--warmup-fraction` | `0.05` (over 1 pass; ~20k–30k steps) | Linear warmup to the probe's winning peak LR |
| `--batch-frames` | `4608` on 80 GB H100 (`8192` fits whole on H200) | Matches profiled sweet spot; no gradient accumulation |
| `--stream-seconds` | `30 120` (default) | Matches long-input stability; `SINGLE_ROW_STREAMS` (10%) & `LATE_START` (5%) are built in |
| `--first-codebook-weight` | `100.0` (default; watch voice scores, see §4) | Standard Moshi weighting; `audio-loss-weight 1.0`, `text-loss-weight 1.0`, `text-pad-weight 0.5` |
| `--val-every` / `--save-every` | `20000` / `4000`, `--keep-checkpoints 1` | Keeps disk under ~500 GB; `--val-every` must be a multiple of `--save-every` |
| Precision / card | H100: default fp32 master + bf16 autocast; RTX 5090: `--bf16-adamw --grad-checkpoint --grad-checkpoint-layers 14 --park-states` | Profile 50 steps (`torch.profiler` + `nvidia-smi`) before the full run |

### Checkpoint branching and deciding pass length

At ~35–40k curated directional hours and 4,608-frame batches, 1 full pass is roughly **500k–580k
updates** (~45–55 h on a 700 W H100 SXM).

- Because `--keep-checkpoints 1` prunes old pairs, **hard-link checkpoint pairs** (both
  `model_stepNNNNNN.safetensors` and `trainer_stepNNNNNN.pt`, keeping their original filenames) into
  standalone directories at planned milestones:
  - `weights/<run>_step25pct/` (~25% of pass — sanity check)
  - `weights/<run>_step50pct/` (~50% of pass — **Branch A**)
  - `weights/<run>_step100pct/` (end of pass 1 — **Branch B**)
- **Run on 2026-12-05 instead** (user: "dont need decay test. the plan is to continue with second epoch, until no
  clear improvement on the validations"): the constant run goes into epoch 2 and ends by `--patience 3`, no decay
  branches yet ([upstream-sft](../agent-memory/upstream-sft.md#decision)). The original rule:
- **Do not stop blindly at 1 epoch if cold Vietnamese is still under-trained:** compare decayed
  Branch A (50%) vs. decayed Branch B (100%). Because constant-rate checkpoints always read lower
  than decayed ones, judge progress by the decay branches, not raw constant-phase chrF. If Branch B
  still improves meaningfully over Branch A (+1 chrF or more on FLEURS dev), keep the constant run
  going into pass 2 (fresh stream seed / epoch 2) and branch again at 150%.

---

## 4. Monitoring voice quality & acoustic loss weight during SFT

Previously, 3B SFT validation only gated on text chrF, while the phone student's voice fidelity
later depended heavily on acoustic codebook quality:
- Log `mean_speaker_sim` and `mean_hnr_db` on validation sets alongside text chrF/BLEU/End Offset.
- With `--first-codebook-weight 100`, codebook 0 takes 87% of the audio loss and acoustic codebooks
  1–15 get 0.87% each. Upstream 3B already has strong Mimi priors, so start with `100`—but if
  validation shows `mean_speaker_sim` or `mean_hnr_db` drifting down relative to `grpo1400` (e.g.,
  from mixing more VieNeu targets), test lowering `--first-codebook-weight` (e.g., to `25` or `10`)
  during the decay branch.

---

## 5. Step 3 — Quality-annealed WSD decay branches & checkpoint averaging

For each milestone pair (Branch A at ~50%, Branch B at ~100%), launch a `--schedule decay` run
continuing the AdamW moments (`--optimizer-state`) over **~10% of the updates before it** (e.g.,
~25k updates for Branch A, ~50k updates for Branch B):

```bash
./training/h100.sh run upstream3b_decay_b \
  --model-weight weights/<run>_step100pct/model_stepNNNNNN.safetensors \
  --optimizer-state weights/<run>_step100pct/trainer_stepNNNNNN.pt \
  --curation data/curation_anneal.parquet \
  --schedule decay \
  --warmup-fraction 0 \
  --lr <same peak LR as constant phase> \
  --max-steps 50000 \
  --room-share 0.5 \
  --seed <new seed> \
  --keep-checkpoints 5 \
  --save-every 5000 \
  --val-every 10000 \
  ...
```

Key differences in the decay branch:
1. **Quality annealing via `--curation curation_anneal.parquet` (Tier 2):** Shifting the final ~10%
   `1 − sqrt(progress)` LR decay onto the cleanest ~4–6k h slice (highest `mt_qe`, highest
   `speaker_sim` & `HNR`, strictest CER, zero synthetic voices, balanced domains + noisy sources +
   short turns) sharpens both translation and voice quality without losing the broad coverage
   learned in the stable phase.
2. **Fresh `--seed`:** Ensures fresh stream joins during annealing.
3. **Checkpoint averaging:** Keep the last 3–5 checkpoints of the winning decay branch and average
   them in fp32:

```bash
python -m training.finetune.average \
  --out weights/upstream3b_sft_avg.safetensors \
  runs/upstream3b_decay_b/model_step030000.safetensors \
  runs/upstream3b_decay_b/model_step035000.safetensors \
  runs/upstream3b_decay_b/model_step040000.safetensors \
  runs/upstream3b_decay_b/model_step045000.safetensors \
  runs/upstream3b_decay_b/model_step050000.safetensors
```

Score the averaged checkpoint beside the individual final checkpoint on the same validation sets
and seed; take the winner into [Part 3: GRPO and Evaluation](03_grpo_and_eval.md).
