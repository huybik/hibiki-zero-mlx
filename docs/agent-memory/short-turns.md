# Short turns

Read when touching how training and evaluation treat 1–5 s sentences: `--single-row-share` (`train.py`, `grpo.py`,
`grpo_profile.py`, `box.SHORT_TURNS`), Tier 2's voice bar (`curate.anneal_voice_bar`) and short quota
(`curate.SHORT_QUOTA_H`), `curate_audio.py --under-s`, or the short sets (`eval_sets.py --sets giga-heldout-short yodas-en-short`).
Back to [CONTEXT.md](../../CONTEXT.md) · [Why](#why) · [Training](#training) · [Evaluation](#evaluation) ·
[State](#state)

## Why

The user (2026-12-10): "how do we train so that it works with sort sentence 1-5s?", then "yep go ahead" on the plan
below. An app's turn is one sentence, then the source ends: what the trainer calls a single-row stream, a tenth of its
streams, while the rest run 30–120 s with another sentence 0.3–1.5 s after each one.

- The 40k data's sources by length (rows, and share of hours; the curations' kept rows, 2026-12-10):

  | | under 2 s | 2–5 s | hours under 5 s |
  |---|---:|---:|---:|
  | VI→EN, Tier 1 (12,861 h) | 4% | 39% | 22% |
  | EN→VI, Tier 1 (22,104 h) | 0% | 17% | 7% |
  | VI→EN, Tier 2 (2,500 h) | 2% | 38% | 20% |
  | EN→VI, Tier 2 (2,500 h) | 0% | 8% | 3% |
  | VI→EN, Tier 2 now | 2% | 39% | 21% |
  | EN→VI, Tier 2 now | 0% | 23% | 10% |

  Short English is YouTube's alone: Common Voice and Libriheavy enter at 5 s or more (the en_speech ingest's floor;
  their validation splits too), and the YODAS cutter keeps turns from `yodas.SHORT_S`, 2 s.
- The upstream run's FLEURS rows of 3–5 s (`upstream_stable` 108,000 → `grpo_upstream` 1,000; 5 VI→EN rows, 23
  EN→VI): end offset 3.7 → 0.8 s and 3.1 → 1.6 s, chrF 40.9 → 40.3 and 36.2 → 36.8 (EN→VI 41 on 5–8 s), every row
  ended, none empty. Short sentences wait on the end offset, which GRPO cuts; silence (the two-way run's empty short
  rows, [sft-training](sft-training.md#streams)) is gone.
- No validation set had short clips: FLEURS-vi dev 5 of 361 under 5 s, FLEURS-en dev 24 of 392, MultiMed 2 of 1,718,
  `en-vi-val` none. `giga-heldout/test` holds 731 of its 1,000 (median 3.4 s) but no run validates on it.

## Training

- `--single-row-share S` (default `streams.SINGLE_ROW_STREAMS`, 0.1): the share of the training streams that hold
  one row, lead to both EOS; validation's stay at 0.1, so its losses compare across runs. `box.SHORT_TURNS` sets 0.3
  for `upstream_40k_decay` and GRPO's rollouts (`GRPO_DATA`, the profile's too). Planned on 20,000 synthetic rows of
  1–16 s (half in docs): 29% of the streams and 4.9% of the rows single, against 10.3% and 1.5% at 0.1, whose plans
  match main's before the option (three seeds).
- Tier 2's voice gate (`curate.anneal_voice_bar`): `speaker_sim` must reach 0.45 from 8 s
  (`ANNEAL_VOICE_FULL_S`), 0.02 less each second shorter (`ANNEAL_VOICE_SLOPE`). WeSpeaker scores short clips lower
  (yodas_en's p50 0.39 at 2–3 s, 0.53 over 12 s), so 0.45 alone was a length filter; the falling bar leaves out
  about the share 0.45 does at 8 s or more, at every length (the 40k sample's measured rows):

  | Left out, 0.45 → the bar | 2–3 s | 3–4 s | 4–5 s | 5–6 s | 6–8 s | 8 s+ |
  |---|---|---|---|---|---|---|
  | yodas_en | 69 → 34% | 58 → 28% | 47 → 24% | 41 → 26% | 33 → 27% | 24–26% |
  | yodas2 | 38 → 13% | 21 → 7% | 13 → 5% | 11 → 5% | 7 → 5% | 3–4% |
  | vietspeech | 29 → 9% | 15 → 5% | 9 → 4% | 7 → 4% | 6 → 5% | 6% |

- `curate_audio.py --under-s 5` measures only the rows whose recording is under 5 s: on the Mac, yodas_en's other
  269 shards' short rows (1,188,380 wanted; 2026-12-10 22:36 to 12-11 02:22, ~76 rows/s, downloads most of it), so
  Tier 2's yodas_en quota (1,250 h, drawn by id hash) can hold more short turns. The pass now measures only the rows
  the curation keeps (`wanted`), and reads no shard without one: rows of a shard the curation lacks made every rerun
  download the shard again.
- `SHORT_QUOTA_H` caps yodas_en's recordings under 5 s at 250 h of its 1,250 (10% of `en-vi`, the plan's ~10%):
  with every shard's short rows measured and only 66 shards' long ones, the hash order alone filled the quota with
  434 h of them (17% of `en-vi`, 3.4 times yodas_en's 10% of Tier 1 hours), set by which rows were measured.
- Not done: English under 2 s (a recut of YODAS with a lower `SHORT_S`).

## Evaluation

Both sets validate after FLEURS dev (`box.EVALS`, the only others since 2026-12-11), so FLEURS dev still selects. Their
health gates count as every set's do (`train.py`, `grpo.py`): a model that leaves more than a
tenth of short turns empty, or writes twice their length, is promoted nowhere, on purpose. The decay keeps its last 5
pairs whatever their health and averages them, so its validations show the gates' verdict before GRPO, where a
blocked checkpoint is not kept; `--patience`'s mean holds them too (no run here sets it).

Each has 400 turns of 1–5 s and at least 3 words (`SHORT_MIN_WORDS`: a backchannel tests no translation), at most
2 a recording.

- `giga-heldout/short.jsonl` (VI→EN): from GigaSpeech 2's held-out
  archives 86 and 98, none of `giga-heldout/test`'s recordings, by its rules at `GIGA_SHORT_REVISION` (the tranche
  repo with every 40k source's text), and none whose transcript a training row says word for word (`words`): those
  rows' machine English (the reference) was trained. GigaSpeech 2's terms keep it in the private
  `huybik/hibiki-zero-vi-real-restricted`, under `eval/giga-heldout/`; `box.py prepare` fetches it. Built
  2026-12-10: 400 of 3,025 candidates, 261 recordings, 8,256 gated texts left out as said in training; median
  3.8 s (31 under 2 s, 75 of 2–3, 118 of 3–4, 176 of 4–5).
- `yodas-en/short.jsonl` (EN→VI): whole caption runs (a turn: words starting at most 1 s apart, the words around
  it more, with no tag between; the silence is shorter by the last word's length; cut as the ingest cuts a run; the
  ingest's 2 s gave 65 turns in 79 videos), from YODAS3
  `data/en/audio/1000.tar` and on into `1001.tar` (the ingest took 0000–0334), in their order; Qwen3-ASR (`mlx-community/Qwen3-ASR-1.7B-8bit`, the ingest's model in MLX) must hear English within
  0.15 CER of the caption, its transcript is `text_en`, none shares a run with FLEURS en. `text_vi` is Opus 5.5's
  translation through the Mac's local API: a reference no training row was made with. In the public `eval/`. Built
  2026-12-10, 378 from 1000.tar and 22 from 1001.tar: 400 of 707 turns heard in 604 videos, 266 videos, none in any 40k source's row ids;
  median 3.1 s (64 under 2 s, 119 of 2–3, 118 of 3–4, 99 of 4–5), 7 words at the median.

`box.py prepare` fails when a set `EVALS` names is not there after its downloads.

## State

- 2026-12-10: both sets built on the Mac at `e1a64056` and on the Hub (logs, `run.sh`, the code at build:
  `/Volumes/data/hibiki-zero-evals/mac/short-sets-2026-12-10/`).
- 2026-12-11: Tier 2 rebuilt with the voice bar and the short quota, on the Hub ([curation](curation.md#tier-2)). The
  decay then started early on Tier 2, the rows the epoch had not reached and every short turn ([decay-data](decay-data.md)).
- Before the decay (2026-12-11, `modal_app.py::score`'s first form, the 11 sets and the short two, seed 55, raw:
  `/Volumes/data/hibiki-zero-evals/modal-short-check-2026-12-11/`): chrF, empty of 400, median end offset.

  | Model | `giga-heldout/short` (VI→EN) | `yodas-en/short` (EN→VI) | FLEURS dev vi / en |
  |---|---|---|---|
  | `upstream_40k_rep` 162,000 | 65.69, 1, 2.7 s | 41.02, 2, 3.5 s | 41.86 / 43.96, 3.7 / 1.9 s |
  | `grpo_upstream` 1,000 (GRPO of `upstream_stable` 108,000) | 66.67, 0, 2.1 s | 30.71, 5, 2.0 s | 40.47 / 39.50, 1.6 / 0.9 s |

  Short turns end and translate: VI→EN's GigaSpeech 2 is in-domain (other recordings trained), so its chrF tops
  FLEURS'; EN→VI's YouTube English gained 10 chrF with the 40k data. What GRPO cut is the end offset, as on FLEURS.
