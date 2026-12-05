# Part 3: Anchored GRPO, Evaluation Gates, and Student Handoff

Back to [README.md](README.md) · Prev: [02_sft_recipe.md](02_sft_recipe.md) ·
Next: [04_phone_student.md](04_phone_student.md)

SFT alone leaves an exposure-bias gap and higher latency (in the previous round, GRPO moved mean
chrF across the 11 test sets from `41.12 → 45.48` and cut FLEURS End Offset from `2.7 → 0.9 s`
VI→EN and `3.5 → 1.4 s` EN→VI, [grpo](../agent-memory/grpo.md#running)). Never ship an SFT
checkpoint without running GRPO on top of it, and never run SFT again after GRPO (SFT overwrites
GRPO's timing gains).

---

## 1. Updating GRPO's rollout data

`training/tranche/box/grpo_launch.sh` currently rolls out on the old tranche + 500 `en_speech`
shards. Update the rollout caches for the new 3B run so on-policy training covers the same real
speech domains as SFT:

- **VI→EN rollouts:** curated real Vietnamese (`pho`, `vivoice`, `giga`, `yodas`, `yodas2`,
  `vietspeech`), non-synthetic, with `--curation`.
- **EN→VI rollouts:** curated real English (`en_speech` + spontaneous `yodas_en`), noisy copies
  included, with `--curation` and paired `--pair-cache-dir` for source timing.
- **Short turns & rooms:** include the 2–5 s conversational slices and keep `--room-share 0.5`
  using the expanded noise bank (with the held-out room split kept strictly out of training).
- **Drop stale TTS-heavy rollout caches** (such as voice-cloned English sources for EN→VI) so GRPO
  does not optimize latency and language-ID on synthetic input distributions.

Done 2026-12-05 with the caches the box holds: `grpo_launch.sh` rolls out on the SFT's real-speech folders under
the curation (no `yodas`, `yodas2`, `vietspeech`, `yodas_en` or short turns there yet), and the toggle's repeat rows;
`restart.sh upstream-grpo` lines the run up after the SFT, anchored at 0.02 without the β probe or a profile
([upstream-sft](../agent-memory/upstream-sft.md#grpo)).

---

## 2. Profiling and Anchored GRPO recipe

### Profile first (before the full run)
On the target pod, run `training.finetune.grpo_profile` with the exact flags and anchor below, plus
a short `torch.profiler` kernel trace on a few generation steps and update micro-batches
([CONTEXT.md](../../CONTEXT.md#essential-invariants)). Verify peak VRAM (`--gen-frames 614400` on
80 GB H100 leaves ~6 GiB headroom; pass `--park-states` if VRAM is tight) and confirm the anchor's
starting `kl_text` / `kl_audio` floor is small (~0.01–0.06, zero `teacher_leak`).

### Anchor to the SFT start checkpoint
Unanchored GRPO improved chrF and latency through update 1,400, but its validation EOS share fell
from `0.83 → 0.68` because BLEU rewards do not score EOS or audio fidelity
([exposure-bias](../agent-memory/exposure-bias.md#anchored-grpo)). Anchor GRPO to its own SFT
start:

```bash
./training/h100.sh grpo grpo_upstream3b \
  --model-weight weights/upstream3b_sft_winner.safetensors \
  --teacher-weight weights/upstream3b_sft_winner.safetensors \
  --kl-coef 0.02 \
  --curation data/curation_broad.parquet \
  --room-share 0.5 \
  --lr 2e-7 \
  --streams 32 --group 4 --tau 20 \
  --gen-frames 614400 --micro-batch 2 \
  --eval-every 200 --save-every 20 --keep-checkpoints 1 \
  --updates 2000 \
  ...
```

### Quick β check, then full run
1. **200-update probe:** compare `--kl-coef 0.02` against unanchored (`no --teacher-weight`) over
   the first 200 updates (~70 min each on H100). Keep `0.02` unless unanchored clearly outperforms
   it on selecting chrF without EOS or voice degradation.
2. **Stopping rule:** evaluate every 200 updates on all 10 validation sets (selecting on the mean
   of FLEURS-vi dev and FLEURS-en dev, passing health gates and `LATENCY_LIMIT_S = 3.0 s`). Stop
   after **two consecutive evaluations without a new best** while the mean across all sets also
   stops rising (expect ~1,400–2,000 updates, ~10–14 h on H100).

---

## 3. Full evaluation & ship gates

Score the winning GRPO checkpoint alongside the current shipping baseline (`release/twoway_grpo1400/`)
**in one evaluation protocol and one input-level stage** (PyTorch `eval.py`, seed 43, paired
bootstrap with 1,000 resamples), and copy all raw outputs off the box to
`/Volumes/data/hibiki-zero-evals/` before terminating the pod.

| Gate | Benchmark / set | Ship baseline (`grpo1400`) | Pass criterion |
|---|---|---:|---|
| **Core translation** | 11 two-way test sets (7,015 rows) | 45.34 mean chrF (current level stage; 45.48 old) | Statistically higher mean chrF (paired bootstrap 95% CI > 0) with neither direction regressing |
| **Noisy EN→VI** | `en-vi-val-en-noisy` (cv27 / Libriheavy) | 24.79 / 37.35 chrF | Clear lift on both |
| **Quiet VI clips** | FLEURS-vi dev & test lowest RMS quartiles (`< −32.5 dBFS`) | baseline reference | No regression vs. `grpo1400` (guards against Nov 23 failure mode) |
| **Wrong language (EN→VI)** | `data/eval/onevoice-en/test.jsonl` (100 clips) | 18/100 (MLX 6-bit) / 22/100 (PyTorch) written in English | Substantially fewer English outputs (target `< 5/100`) |
| **Wrong language (VI→EN)** | `data/eval/user/test.jsonl` & `user5/` (user's MacBook mic clips) | 5/5 Vietnamese (wrong language) | Translates cleanly into English across seeds |
| **Latency** | FLEURS test End Offset & `--laal` | End Offset 0.9 s VI→EN, 1.4 s EN→VI; LAAL 2.18 / 2.52 s | Within latency budget (`≤ 3.0 s` End Offset; competitive LAAL) |
| **Voice & speech quality** | `mean_speaker_sim`, `mean_hnr_db`, ASR WER of decoded speech (both ways) | `grpo1400` reference (4.0% plain EN→VI WER) | Matches or beats `grpo1400` on voice match, clarity, and intelligibility (no VieNeu timbre degradation) |
| **Silence / room hallucination** | Held-out noise bank rooms (30 s quiet after primer / sentence, no source EOS) | `grpo1400`: 0/20 on noise alone | Stays silent on held-out rooms both directions |

Ship the new 3B as the replacement teacher **only if** it passes these gates.

---

## 4. Explicit direction toggle

Taken into the SFT run itself (user, 2026-12-05: "also we should train for explicit en-vi or vi-en toggle not auto
detect anymore"), in place of hoping balanced real speech removes wrong-language outputs: a `direction` table summed
into every frame, taught by ~5% repeat rows (speech in the toggled target language said back), so the toggle and not
the voice decides the output language. Design, data and checks: [upstream-sft](../agent-memory/upstream-sft.md#direction).
Moshi's `lut` table alone failed in closed PRs #125/#126 because every row's audio already revealed the direction
([two-way](../agent-memory/two-way.md#wrong-language)). The wrong-language gate above still applies, with each
clip under its toggle; the runtimes and apps need the direction (PR #126's port) before the model ships.

---

## 5. Handoff to phone students

Once the new 3B teacher beats `grpo1400`:
1. Publish the checkpoint under `huybik/hibiki-zero-vi-full-sft` (`release/<name>/`) with its full
   eval card, `tokenizer_spm_48k_multi6_2_vi6k.model`, and MLX 6-bit conversion.
2. Build and distil the new phone student cleanly from this teacher following
   [Part 4: Phone Student Re-Architecture & Clean-Start Distillation](04_phone_student.md).
