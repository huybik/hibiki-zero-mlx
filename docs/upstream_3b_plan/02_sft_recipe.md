# Part 2: SFT Recipe From Upstream 3B

Date: 2026-12-11 (updated from 2026-12-05) · Back to [README.md](README.md) ·
Prev: [01_data_and_curation.md](01_data_and_curation.md) · Next: [03_grpo_and_eval.md](03_grpo_and_eval.md)

This document covers full-model SFT starting cleanly from `kyutai/hibiki-zero-3b-pytorch-bf16`
using `training/sft/train.py` orchestrated by `training/launch/cloud/box.py` (`modal_app.py` on
Modal H100, `hf_job.sh` on HF Jobs H200, or `training/launch/h100.sh` on a standalone box).

---

## 1. Clean initialization (`upstream 3B` → `vi6k` → `direction` toggle)

Initialize directly from upstream 3B, apply the 6k Vietnamese tokenizer swap, and attach the
explicit `direction` LUT conditioner before update 0 (`box.py prepare` runs this automatically):

```bash
python -m training.vi_tokenizer.init_weights \
  --model-weight weights/hibiki-pytorch-77f82164@110.safetensors \
  --init-map weights/tokenizer_spm_48k_multi6_2_vi6k_init.json \
  --out weights/upstream_3b_vi6k.safetensors

python -m training.core.model.direction \
  --weight weights/upstream_3b_vi6k.safetensors \
  --out-dir weights/upstream_3b_vi6k_direction
```

- `init_weights` averages base subword/byte embeddings into 6,000 unused slots of `text_emb`,
  `depformer_text_emb`, and `text_linear`, and records `text_tokenizer` in metadata.
- `direction` adds `condition_provider.conditioners.direction` (zero-initialized output projection,
  random 16-wide entries) summed into every frame's input; requires `--repeat-cache-dir` (~5%
  real-target repeats per direction) so the model cannot ignore the table.

---

## 2. Proven H100 / H200 SFT configuration (no cold-start LR probe needed)

The original plan proposed a 3-arm cold-start LR probe (`2.25e-6`, `5e-6`, `1e-5`). That probe was
skipped in favor of H100 throughput optimization and has now been superseded by 324,000+ updates of
clean, stable training from upstream at **`3e-6` with `--batch-frames 8192` and `--bf16-adamw`**:

| Flag / mechanism | Setting | Verified reason |
|---|---|---|
| `--config-path` | `weights/upstream_3b_vi6k_direction/config.json` | Explicit direction toggle from step 0 |
| `--bf16-adamw` | **On** (Triton stochastic rounding, single `tl.randint4x` draw) | 19 GB less VRAM than fp32 AdamW, matches fp32 loss, fits 8,192 frames on 80 GB H100 |
| `--fp8` | **Off** for 3B SFT | Slower on 3B (quantize kernels ~50 ms; small depformer GEMMs) and FP8 rounding ties distort early upstream loss |
| `--batch-frames` | `8192` (H100 80 GB & H200) | **20,962 frames/s** (0.36 s/step, 75.2 GiB peak on H100 after PR #288 zero-host-sync, delayed-timeline loss & compiled embeddings) |
| `--lr` / `--schedule` | `3e-6` / `constant` (WSD stable) → `decay` (`1 − sqrt`) | Scales smoothly from cold VI init through 40k hours without silence collapse |
| `--pair-cache-dir` | Paired opposite-direction caches (manifest-only) | Causal `start_floor` from update 0 |
| `--repeat-cache-dir` | `REPEAT_40K` (~5% real targets both ways) | Keeps `fleurs-vi/dev/repeat` & `fleurs-en/dev/repeat` at 65–70 chrF |
| `--room-share` | `0.5` (`rirs_noises`) | Teaches silence in real room noise during SFT |
| `--single-row-share` | `0.1` in stable; **`0.3` in decay** (`box.SHORT_TURNS`) | Strengthens 1–5 s single-turn endings during decay without shifting stable loss comparability |
| `--first-codebook-weight` | `100.0` (3B SFT default) | Upstream 3B already holds strong acoustic priors (`mean_hnr_db` 7.1–8.1 dB, `speaker_sim` 0.49 VI→EN / 0.30 EN→VI at 171k) |
| Validation (`box.EVALS`) | 4 essentials (`fleurs-vi/dev`, `fleurs-en/dev`, `giga-heldout/short`, `yodas-en/short`) + 119-row repeats, `--eval-batch-size 256`, `--val-batches 64` | ~2.4× faster (~69 s generation for 1,791 rows) with batched GPU `voice_scores.score` (PR #292) |

---

## 3. Completed WSD stable phase (Phase 1 → 40k, stopped at step 171,000)

The WSD stable phase ran continuously from upstream across three chained segments (all at constant
`3e-6`, batch `8,192`, `--bf16-adamw`, `--room-share 0.5`), confirming clean scaling and validating
two operational lessons:

| Run | Data & updates | Key validation results (chrF) | Takeaway |
|---|---|---|---|
| `upstream_stable` | Phase 1 curated (13,134 h, `curation.parquet`), 108,000 updates (1.07 ep) | 11-set mean `37.78`; FLEURS dev `40.36 / 37.57`; repeats `51.25 / 67.89`; EO `5.5 / 2.7 s` | Clean cold-start convergence; direction toggle learned (`9.1 → 51.25`) |
| `upstream_40k` | 40k Tier 1 (`curation-40k.parquet`), `REPEAT_FIRST` (`vivoice`-only VI repeats = 1.5%), 45,000 updates | 11-set mean `39.95` peak (27k), FLEURS dev `41.77` pair; **`fleurs-vi/dev/repeat` fell to `34–43`** | **Lesson:** VI repeat share must scale with EN→VI hours (~5%) |
| `upstream_40k_rep` | 40k Tier 1 + `REPEAT_40K` (5% VI & EN repeats), seed 54, **stopped at 171,000 of 271,749 updates** (2026-12-11) | 11-set mean peaked **`41.62`** (144k), `41.20` at 171k; FLEURS dev **`42.09 / 43.45`** (peaked `42.20 / 45.12`); repeats **`67.69 / 64.58`**; TF EN→VI `2.227 → 2.146`; `yodas-en/short` **`+10 chrF`** over Phase 1 (`41.02` vs `30.71`) | Plateaued within `41.2–41.6` from 144k–171k; ready for immediate WSD decay |

### Decay start baseline (`upstream_40k_rep` step 171,000, essentials eval, seed 55)
Scored by `modal_app.py::score` in the exact format `upstream_40k_decay` validates
([decay-data](../agent-memory/decay-data.md#state)):

| Eval set | chrF | BLEU | End offset | Empty | Speaker sim / HNR |
|---|---:|---:|---:|---:|---|
| `fleurs-vi/dev` | 41.96 | 12.11 | 4.2 s | 0 / 361 | 0.49 / 7.7 dB |
| `fleurs-en/dev` | 43.94 | 24.41 | 3.3 s | 0 / 392 | 0.30 / 8.1 dB |
| `giga-heldout/short` | 62.59 | 38.55 | 3.1 s | 1 / 400 | 0.46 / 7.1 dB |
| `yodas-en/short` | 40.00 | 23.30 | 4.2 s | 7 / 400 | 0.25 / 8.0 dB |
| `fleurs-vi/dev/repeat` (119 rows) | 65.21 | 51.28 | 6.8 s | 0 / 119 | 0.62 / 7.2 dB |
| `fleurs-en/dev/repeat` (119 rows) | 65.22 | 41.30 | 4.7 s | 0 / 119 | 0.51 / 6.5 dB |

---

## 4. Next step — WSD Decay & 5-Checkpoint Averaging (`upstream_40k_decay`)

Because `upstream_40k_rep` plateaued at 171,000 (with ~100k batches of the epoch still unseen), the
decay launches **now** from the 171,000 pair on `curation_decay.parquet` (Tier 2 + unseen rows +
all `< 5 s` turns, all filtered by Tier 2 quality gates; 6,682,451 rows, 13,057 source h,
**~100,000–117,000 updates**, ~11–12 h on H100/H200).

Configured in `training/launch/cloud/box.py` (`RUNS["upstream_40k_decay"]`, commit `5d1afa47`):
- **Start:** `from_pair("upstream_40k_rep", 171000)` (continues AdamW moments, fresh `seed 55`).
- **Data:** `CACHES_40K` + `REPEAT_40K` + `--curation data/curation/curation_decay.parquet` +
  `--room-share 0.5` + `--single-row-share 0.3`.
- **Schedule:** `--schedule decay --warmup-fraction 0 --lr 3e-6 --epochs 1` (`1 − sqrt(progress)`
  to 0).
- **Checkpointing & averaging:** `--save-every 5000 --val-every 5000 --keep-checkpoints 5`. When
  the run ends inside `box.py segment`, `box.py average()` automatically:
  1. Fetches any of the last 5 completed models missing locally from the Hub (preemption-safe since
     PR #294: `hf_sync` retains `max(2, keep_checkpoints)` completed models on the Hub while still
     keeping only 2 trainer states).
  2. Averages them in fp32 (`training.sft.average`).
  3. Scores both the average and the final checkpoint on `EVALS` (with repeats, batch 256, seed 55)
     and uploads `average_step*.safetensors`, `metrics.json`, and `predictions.csv` to
     `upstream_40k_decay/average/`.
- **Critical branched-run fixes landed before launch (PR #288 & PR #294):**
  - `model.load_policy()` preserves fp32 1D norms/scales under `--bf16-adamw` and does **not**
    overwrite trained EOS weights (`text_emb[2]`) on branched continuations.
  - `checkpoints.load_optimizer_state()` applies the new run's LR/betas/WD rather than restoring
    the parent's peak rates.

### Launch & handoff rule
- Launch `upstream_40k_decay` at commit `5d1afa47` (or newer) once approved, on Modal or HF Jobs.
- Take the winner between the **final checkpoint** and the **5-checkpoint average** (by FLEURS dev
  pair chrF, confirming healthy short-turn empty/length gates and voice scores) into
  [Part 3: Anchored GRPO](03_grpo_and_eval.md).

---

## 5. Deferred SFT cleanups (for a future fresh SFT from scratch)

Intentionally **not** changed mid-branch to preserve optimizer-state compatibility with
`upstream_40k_rep`'s 171,000 checkpoint and `plan_digest` stability:
1. **Exclude 1D norms/biases/embeddings from AdamW weight decay** (separate `param_groups` — would
   break `load_state_dict` against 2-group checkpoints).
2. **Cap `start_floor` on anomalous long pauses** in `rows.py` (would shift row counts and plan
   digest relative to the measured decay table).
