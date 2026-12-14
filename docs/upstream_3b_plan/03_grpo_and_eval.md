# Part 3: Anchored GRPO, Evaluation Gates, and Student Handoff

Date: 2026-12-11 (updated from 2026-12-05) · Back to [README.md](README.md) ·
Prev: [02_sft_recipe.md](02_sft_recipe.md) · Next: [04_phone_student.md](04_phone_student.md)

SFT alone leaves an exposure-bias gap and high end offsets (at `upstream_40k_rep` 171,000, FLEURS
dev end offsets are `4.2 s` VI→EN and `3.3 s` EN→VI, and short turns sit at `3.1 / 4.2 s`).
Anchored GRPO closes both: on Phase 1 (`grpo_upstream`, 1,000 updates), anchored GRPO cut FLEURS
end offset from `5.2 / 3.0 s → 1.5 / 0.8 s`, cut short-turn end offset (`giga-heldout/short`
`2.1 s`, `yodas-en/short` `2.0 s`), and raised 11-set test mean by `+1.22 chrF` while preserving
EOS rates (`851/857` VI→EN, `562/641` EN→VI vs. `708/458` on unanchored `grpo1400`).

Never ship an SFT checkpoint without GRPO on top of it, and never run SFT again after GRPO (SFT
overwrites GRPO's timing gains).

---

## 1. 40k GRPO rollout data (`box.py` `GRPO_DATA`)

`training/launch/cloud/box.py` already wires the full 40k GRPO rollout config (`GRPO_DATA`):

- **Translation rollouts (`DATA_40K`, Tier 1 `curation-40k.parquet`):** all real Vietnamese
  (`giga`, `pho`, `vivoice`, `yodas`, `yodas_more`, `yodas2`, `vietspeech`) for VI→EN and all real
  English (`en_speech`, `yodas_en`) for EN→VI, with paired `--pair-cache-dir` for `start_floor`.
  Zero TTS sources.
- **Repeat rollouts (`REPEAT_40K`, ~5% both ways):** English from `en_speech` and Vietnamese from
  `vivoice` + `yodas` + `yodas_more` + `yodas2` (reference is the clip's own text, keeping the
  explicit `direction` toggle sharp under RL).
- **Short turns & rooms:** `--single-row-share 0.3` (`box.SHORT_TURNS`) puts 30% single-sentence
  turns into rollouts alongside 30–75 s streams; `--room-share 0.5` keeps silence under room noise.
- **Validation (`box.EVALS`):** 4 essential sets (`fleurs-vi/dev`, `fleurs-en/dev`,
  `giga-heldout/short`, `yodas-en/short`) + 119-row repeat sets, batch 256. Short-turn health gates
  block promotion of any checkpoint with `> 10%` empty turns or `> 2×` length ratio.

---

## 2. Anchored GRPO recipe & PR #294 fixes

### Skip the `β = 0` probe; anchor directly at `β = 0.02`
Phase 1 (`grpo_upstream`, 1,000 updates) confirmed `β = 0.02` (`box.anchored(start)`) prevents
unanchored GRPO's EOS collapse while still cutting latency under `1.5 s` and lifting chrF.

### Algorithmic & throughput fixes active since `5d1afa47` (PR #294)
1. **Suffix-mean advantage scaling (`rewards.advantages`):** divides each frame's suffix sum of
   normalized boundary rewards by the remaining boundary count instead of using raw suffix sums.
   This keeps advantages `O(1)` and gives uniform `--kl-coef 0.02` balance across **1–5 s
   single-row turns** and **30–75 s multi-sentence streams** (and between early and late sentences
   within a stream).
2. **No shard I/O during GPU generation (`grpo.py`):** pre-extracts `window_sentences` alongside
   `stream_source` before `sample_window`, eliminating `.bin` shard reads from the main thread
   during rollouts.
3. **Direction-safe policy loading (`model.load_policy`):** preserves fp32 norms/scales and trained
   EOS embeddings when starting GRPO from the decay winner.

### Step 1 — Profile on the target H200 / H100 first
Before launching the full run, run `box.py grpo-profile <decay_winner>` on the target GPU with
`GRPO_DATA` (`--single-row-share 0.3`). The prior H200 sizing (`GRPO_SIZES`: `--gen-frames 921600
--micro-batch 4`; H100: `--gen-frames 614400 --micro-batch 2`) was profiled at `0.1` single-row
share; verify peak VRAM, `kl_text`/`kl_audio` starting floor (~0.0002–0.06, zero `teacher_leak`),
and `s/update` (~8–10 s on H100/H200) at `0.3` share.

### Step 2 — Full anchored GRPO run
Add the winning decay checkpoint (final or 5-checkpoint average) into `GRPO_RUNS` in
`training/launch/cloud/box.py` and run through `box.py segment`:

```text
GRPO_DATA (40k Tier 1 + REPEAT_40K + --room-share 0.5 + --single-row-share 0.3 + EVALS)
+ anchored(decay_winner)       # --model-weight, --teacher-weight, --teacher-config TOGGLE_CONFIG, --kl-coef 0.02
+ profiled GRPO_SIZES          # e.g. --gen-frames 921600 --micro-batch 4 on H200
+ --lr 2e-7 --streams 32 --group 4 --tau 20 --eval-every 200 --save-every 20 --keep-checkpoints 1 --updates 2000
```

- **Stopping rule:** evaluate every 200 updates on `EVALS` (selecting on the mean of `fleurs-vi/dev`
  and `fleurs-en/dev`, requiring every set healthy and FLEURS end offset `≤ 3.0 s`). Stop after
  **two consecutive evaluations without a new best** while the mean across all 4 sets also stops
  rising (expect ~1,200–2,000 updates, ~8–12 h on H200).
- **Watch voice & repeat scores:** monitor `mean_speaker_sim`, `mean_hnr_db`, and repeat chrF at
  every validation; if `β = 0.02` allows any voice HNR drift or length-ratio creep (`> 1.30`), test
  `β = 0.05` on a 400-update branch.

---

## 3. Full evaluation & ship gates

Score the winning GRPO checkpoint alongside the current shipping baseline (`release/twoway_grpo1400/`)
**in one evaluation protocol and one input-level stage** (`eval.py`, seed 43, paired bootstrap with
1,000 resamples; each clip evaluated under its explicit direction toggle), and archive raw outputs
to `/Volumes/data/hibiki-zero-evals/` before releasing the machine: `box.py test <GRPO best>
grpo_twoway/best/best_step001400.safetensors --name NAME` on an HF Jobs H200 (each under its run's config; `grpo1400` as
its run saved it), then `python -m training.eval.bootstrap <grpo1400's> <the GRPO best's>`
on their `tests/NAME/<model>/predictions.csv` on the Mac (on the restricted repo, a dataset: GigaSpeech 2's rows).

| Gate | Benchmark / set | Reference (`grpo1400` / `40k_rep` 171k) | Pass criterion |
|---|---|---:|---|
| **Core translation** | 11 two-way test sets (7,015 rows) | `grpo1400`: **45.48** mean chrF (note: `en-vi-val` uses VieNeu VI sources, which the new run never trains on) | Paired bootstrap 95% CI > 0 on **real-speech sets** (FLEURS, MultiMed, GigaSpeech 2, `en-vi-val-en`) in both directions |
| **Noisy EN→VI** | `en-vi-val-en-noisy` (`cv27` / `libriheavy`) | `grpo1400`: `25.60 / 37.69`; `grpo_upstream`: `35.76 / 43.70` | Clear lift over `grpo1400` on both (`≥ grpo_upstream`) |
| **Short 1–5 s turns** | `giga-heldout/short` (400) & `yodas-en/short` (400) | `40k_rep` 171k: `62.59 / 40.00` chrF, EO `3.1 / 4.2 s` | Higher or equal chrF, EO `≤ 2.0 s`, `< 5%` empty turns |
| **Direction toggle (repeats)** | `fleurs-vi/dev/repeat` & `fleurs-en/dev/repeat` | `40k_rep` 171k: `65.21 / 65.22` chrF, sim `0.62 / 0.51` | Holds `≥ 60` chrF both ways (proves toggle controls output language) |
| **Quiet VI clips** | FLEURS-vi dev & test lowest RMS quartile (`< −32.5 dBFS`) | `grpo1400` reference | No regression vs. `grpo1400` |
| **Wrong language (EN→VI & VI→EN)** | `onevoice-en/test` (100 clips) & `user5/` (MacBook mic clips), under toggle | `grpo1400`: 18–22/100 EN→VI, 5/5 VI→EN wrong language | Near-zero wrong-language outputs (`< 2/100` OneVoice, `0/5` `user5/`) |
| **Latency** | FLEURS test End Offset & `--laal` | `grpo1400`: EO `0.9 / 1.4 s`, LAAL `2.18 / 2.52 s` | EO `≤ 2.0 s` (hard gate `3.0 s`), competitive LAAL |
| **Voice & speech intelligibility** | `mean_speaker_sim`, `mean_hnr_db`, **Qwen3-ASR WER** on decoded output speech (both ways) | `grpo1400`: 4.0% plain EN→VI WER; `40k_rep` 171k: HNR `7.7 / 8.1 dB` | Matches or beats `grpo1400` on voice match, HNR, and ASR WER |
| **Room hallucination** | Held-out noise bank rooms (30 s quiet, no source EOS) | `grpo1400`: 0/20 on noise alone | 0/20 hallucinations on held-out rooms both directions |

*Note on `en-vi-val` (VieNeu-source VI→EN):* Because the clean 3B trains VI→EN strictly on real
Vietnamese (never VieNeu TTS Vietnamese), `en-vi-val` and `en-vi-val-noisy` read lower than
`grpo1400` (which trained on VieNeu VI). Judge VI→EN on **real Vietnamese test sets** (`fleurs-vi`,
`multimed-vi`, `giga-heldout/test`, `giga-heldout/short`, `user5/`).

---

## 4. Explicit direction toggle & runtime status

The explicit `direction` LUT conditioner is now implemented end to end across training and Apple
runtimes:
- **Training & GRPO:** `training/core/model/direction.py` (`direction.conditions` pinned non-blocking
  on CUDA), `--repeat-cache-dir` (`REPEAT_40K`), and repeat eval sets (`eval_rows.repeat_sets`).
- **Core ML & Apple apps (done):** `export_lm_coreml.py` writes `lm-direction.bin` and
  `lm_coreml.direction`; Swift `NeuralLM`, `Translator.direction`, `hibiki --direction`, and Speech
  Live iOS/macOS all wire the user toggle ([lm-npu](../agent-memory/lm-npu.md#export),
  [upstream-sft](../agent-memory/upstream-sft.md#direction)). Note: MLX inference currently refuses
  the direction table (`convert_mlx.py` stages `direction.weight` for Core ML export).
- **Android app (port before Android release):** `app/android/`'s C++ engine (`engine.h`) and
  `onevoice-ai-challenge`'s ONNX export need the `direction.weight` host table added to every frame's
  input embedding sum (identical 1-vector addition as Swift `NeuralLM+Host.swift`).

---

## 5. Handoff to phone deployment

Once the new 3B teacher passes the ship gates:
1. Publish the checkpoint under `huybik/hibiki-zero-vi-full-sft` (`release/<name>/`) with its full
   eval card, `config.json` (with `direction`), and `tokenizer_spm_48k_multi6_2_vi6k.model`.
2. Export its 6-bit Core ML build (`release/<name>_coreml6/`, for iPhone 18 Pro / modern phones)
   immediately as a baseline.
3. Execute both phone tracks in parallel priority:
   - **Track A ([Part 4](04_phone_student.md)):** Clean-start phone student (`14L + 9×1024×3` wide
     slices, inheriting the direction toggle) with **4-bit QAT** (and `16–18L` upgrade if 4-bit
     holds) for A15 and Snapdragon 8 Gen 1.
   - **Track B ([Part 5](05_3b_on_phone.md)):** Direct 3B on phone via 9-step depformer fusion +
     **4-bit QAT** + vocab pruning + `ctx=1500` for iPhone 15–18 Pro, A15, and Snapdragon 8 Gen 3+.
