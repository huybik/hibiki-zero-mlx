# GRPO

Read when touching `training/finetune/grpo.py`, `grpo_rollout.py`, `grpo_objective.py`,
`grpo_profile.py`, `rewards.py` or `h100.sh grpo`.
Back to [CONTEXT.md](../../CONTEXT.md) · [The paper](#the-paper) · [Design](#design) ·
[Checks](#checks) · [Running](#running)

The paper's GRPO with BLEU process rewards, on streams of the `--cache-dir` caches, both directions
on the two-way model (user, 2026-11-10). It comes after every SFT stage (user, 2026-11-04: SFT on
new data retrains the timing its data teaches and undoes what RL tuned, as
[teacher-next](teacher-next.md#decision) found; the paper's order is base, fine-tune, then RL) and
before distillation, whose students inherit its timing. Checkpoints, resume and logs are the SFT
run's ([sft-recovery](sft-recovery.md)), evaluation SFT validation's free-running pass
([sft-evaluation](sft-evaluation.md#checkpoint-selection)).

## The paper

Its RL stage ([arXiv 2602.11072v2](https://arxiv.org/abs/2602.11072), §3.3 and §4.2.5, checked
2026-11-04) sets the defaults: no KL term; 30–75 s inputs (`--stream-seconds`); G = 4 rollouts at
temperature 0.8 and top-k 250 on every token, never stopping at EOS; Eq. 3's reward
r = (1 − α)·BLEU(ŷ_t, y_t) + α·BLEU(ŷ_T, y_T) at α = 0.4 (`rewards.ALPHA`); the clipped ratio at
ε = 0.2, text weighted c_0 = 100 against 1 a codebook; τ = 20; lr 2e-7; 32 inputs (128 rollouts)
an update; 2,000 updates, evaluated every 10·τ. It names no optimizer: here SFT's fused AdamW
(0.9, 0.95), weight decay 0.1, clip 1.0. Its rollouts are a fixed 1,500 frames (120 s) and its
reward frames close every n_w = 8 input words; here they follow the stream ([Design](#design)).
Its findings, for tuning:

- y_t includes the sentence being spoken, which is what pushes latency down; the full reference
  improves quality but costs latency; a higher α gives better quality and more lag.
- A regular reward pattern along the input beat other placements and n_w < 8 gained nothing, so
  source time stands in fairly for words.
- RL only sharpens what SFT left room for: it cannot teach a model supervised at full-sentence
  delay to start early. The caches delay each target by U[0, 0.5 × its source] (its δ = 0.5).
- Its train BLEU ran ~60 against ~30 in evaluation: rewards fit the training references' style,
  so select on real speech (FLEURS dev), never on rollout BLEU.
- Not built: an α sweep, a penalty on speech while the source is silent (rooms make such text
  cost BLEU, [noisy-source](noisy-source.md#rooms)); add one only if the rollouts show a need.

## Design

- **A window** is `--tau` (20) updates. Each window:
  1. a bf16 copy of the policy samples `--group` (4) rollouts for each of the window's
     `--streams` (32) × 20 streams, taken in a seeded order: planning keeps a document's rows
     together, so in plan order one long recording (~75 streams) would fill 2–3 updates. The plan
     is SFT's (a tenth single rows), late starts included: a late target, which GRPO never uses,
     still pushes the next source later (median gap after a late row 4.8 s against 2.2 s, `vi-en`);
  2. CPU workers compute the rewards as each generation batch lands;
  3. the policy scores every rollout, giving π_old's logprobs.
- **A direction-toggle model** ([upstream-sft](upstream-sft.md#direction)) is told each stream's direction in its
  rollouts, π_old's pass, the update and the teacher's forward (`direction.conditions`, which gives a model without
  the table what moshi gives it), takes `--repeat-cache-dir` as its SFT did (the repeat rows' reference is the
  clip's own text, so the rewards keep the toggle trained) and is evaluated on the repeat sets too, which gate
  nothing; a model without the table refuses repeat caches.
- **A phone student** (`--config-path` its cut's config) gets streams cut to its codebooks, as the
  SFT trainer's are: built at the cache's 16, its rollouts heard at its own `dep_q`.
- **Rooms** (`--room-share` 0.5, `--bank-dir`, which `grpo_launch.sh` fills): half the streams
  hold a room's noise in their source wherever nobody speaks, the rest digital silence. Text
  written there costs BLEU like any extra word, up to the rollout's own EOS: [noisy-source](noisy-source.md#rooms).
- **A rollout's length** is its stream's plus `--tail-seconds` (20 s, the tail evaluation
  generates past a source), up to a whole 16-frame bucket and at most `--frames` (1,200, the
  longest stream plus that tail): `grpo_rollout.rollout_frames`. Its last reward sits there, so text a
  rollout emits later scores nothing, as evaluation would not hear it.
  - A window's streams are generated longest first (`sample_window`), each batch to its own
    longest rollout; a row's frames past its own length are -1.
  - The loss keeps what a forward of the rollout's own length scores (`kept_tokens`): a
    codebook delayed d frames stops d frames early. So a rollout's kept tokens do not depend on
    the rollouts it shares a batch or a micro-batch with.
- **After a rollout's first text EOS**, its text tokens and its audio from the EOS frame on stay
  out of the loss (`kept_tokens`), as SFT streams end: no reward reads them, and in a single-row
  stream they are most of the frames. They stay in place as inputs: set to -1, they would change
  the delayed codebooks' context in the two frames before the EOS (shown on a tiny CPU model).
  `eos_rate` in the train log is the share of rollouts that ended.
- **An update** takes its own 128 rollouts in `--micro-batch` forwards, cut within its own rows,
  each as long as its rows' last kept token needs, in 16-frame buckets (`forward_frames`,
  `micro_frames`): the model is causal. π_old's pass cuts them the same way (another batch shape
  picks other kernels). Every rollout serves exactly one update. The train log's `rollout_frames`
  and `forward_frames` are an update's mean lengths.
- **Rollout layout:** rollouts replay the stream's cached Vietnamese through `LMGen` with
  `stop_on_eos` off, and are stored in the cache's training layout (`grpo_rollout.rollout`).
  - `LMGen` reads the input given at step s as source frame s − 1 (step 0's input is never read).
    It samples text frame s at step s, and audio codebook k's frame s − delay_k, at the config's
    delays: 0 for text and codebook 0, 2 for the rest in the 3B; j for a heads student's codebook j.
  - The text and audio hooks capture every sampled token, including those `step()` never returns.
    The hooks copy each token, because CUDA graphs reuse their output buffers.
- **π_old's logprobs** come from the update's own forward: training mode, gradients enabled, the
  result detached and never backpropagated. A no-grad forward picks other bf16 kernels, so the
  first update's ratio would not be 1.
  - Logprobs are taken at the sampling temperature 0.8; top-k is ignored. They are SFT's loss
    kernel negated (`losses.token_ce`, dense over the full logits), so the two trainers share
    one kernel ([sft-training](sft-training.md#objective)).
  - Text is weighted `--text-weight` 100 against 1 for each audio codebook. A k-codebook student
    so weighs text 100:k; an 8-codebook one passes 50 to keep the 3B's 100:16 (the paper's c_0),
    which the shipped run trained with. Masked positions are the training forward's own.
- **Rewards** (`rewards.py`, the paper's Eq. 3–6):
  - Rewards sit at frame boundaries. A reward at b scores the text of the frames before b, and
    R_t sums the boundaries after t, so a reward credits exactly the tokens it counted.
  - y_b joins the references of the rows whose Vietnamese started before b, the row being spoken
    included. A row's reference is its cache text stream.
  - Texts are decoded as evaluation decodes (`generation.decode_text_batch`): tokens above PAD, and a
    rollout's text ends at its first EOS, so an early EOS loses the rest of the translation.
  - A boundary follows every 31 frames (2.5 s, about 8 syllables at the TTS's pace) of source
    speech, plus one at T, which the paper lacks, so the tail is trained by the final BLEU: the
    cache has no source words.
  - Normalization z-scores over the group with its unbiased std plus 1e-4, so a frame where every
    rollout scores the same gets 0. Centered advantages (r − mean, Dr. GRPO) lost to it on the
    heads student and are not in the code ([student-heads](student-heads.md#on-policy-runs)).
- **A teacher** (`--teacher-weight`) adds the reverse KL to it on the rollouts, or alone with
  `--reward-coef 0`: [on-policy-distillation](on-policy-distillation.md); the 3B's own start as
  a KL anchor: [exposure-bias](exposure-bias.md#anchored-grpo).
- **Evaluation** runs at update 0 and every `--eval-every` (200) updates, SFT validation's
  free-running pass on `EVAL_PAIRS`' ten sets, both directions (user, 2026-11-10): FLEURS dev both
  ways, `en-vi-val` and `en-vi-val-en`, each clean and noisy (the last since 2026-11-23), with
  AdamW's states and a teacher parked on the host (2026-11-24). The
  first set of each direction selects (`eval_rows.selecting_sets`, by the audio a set is heard in):
  promotion goes to the best mean chrF over them among checkpoints that pass every set's gates
  and whose median end offset on each is at most `LATENCY_LIMIT_S` (3 s).
  The rewards need nothing per direction: a row's reference is its own text track decoded with
  the run's tokenizer (the start weight's, the Vietnamese swap), Vietnamese for an `en-vi` row.
  - The limit: quality first (user, 2026-11-22: "latency can be bit more relax"). The start's
    offset (update 0's) plus 0.5 s blocked every `both_heads_z2` checkpoint, so since 2026-11-25 it
    is 3 s fixed, both ways and every run (the user asked whether it should be; the agent
    implemented it and the user has not objected). 3B starts are 2.7–4.1 s (VI→EN) and 3.4–3.7
    (EN→VI), so update 0 can be late. A silent start no longer stops the run. Blocked is not kept.
  - `val_log.jsonl` records each evaluation's `healthy`, `on_time` and `promoted` (now the best).
- **Length:** `--updates` defaults to the paper's 2,000; a run that stops improving is stopped
  (every evaluation promotes); extending one is by hand ([sft-recovery](sft-recovery.md#checkpoints-and-recovery)).
- **Losing work:** `hf_sync` uploads only evaluation-step pairs, so a lost pod costs up to
  `--eval-every` (200) updates. A preemption on the same disk costs at most a window.
- **Saves** land on window boundaries (`--save-every` 20 updates, and `--updates` a multiple of
  τ). A resume starts its window again with the same seeds, unique to each window and batch
  (32-bit, from `SeedSequence((seed, step, batch))`).
- **Reward workers** are forked when the pool starts, before CUDA and any thread (a fork pool
  starts all its workers at the first submit only from Python 3.11, which GRPO requires). They
  hold the launcher's run lock and a pool never notices its parent dying, so each sets
  `PR_SET_PDEATHSIG` and dies with the trainer; else every relaunch would exit "already running".

## Checks

On the Mac (MPS, bf16 upstream model, 2026-11-04; the CUDA ones are under [Running](#running)):

- **Reward math:** on a hand-built stream, an on-time correct rollout beats the same words late,
  which beats one wrong word, which beats silence. Advantages are suffix sums of the normalized
  rewards.
- **Rollout alignment:** `LMGen`'s text logits against the training forward agree on argmax 100%
  at the same frame (max difference 0.20) and 55% at ±1 frame (29); 99.87% of sampled audio
  tokens sit inside the teacher-forced top 250, the rest bf16 near-ties.
- **A direction-toggle model** on the H100 (2026-12-05, [upstream-sft](upstream-sft.md#state)): the first ratio is 1
  only when the update builds the conditions as π_old's pass does, under autocast (outside it, 1.0009 and 0.16%
  clipped: the table's projection ran in fp32).
- **The loss** against its own grad-enabled old logprobs: ratio 1.000000, nothing clipped, the
  loss −Σ c·A, and a step along the gradient raised Σ c·A·logp (a no-grad old pass: ratio
  1.0012, 6 tokens clipped).

## Running

- **Optimize it heavily before its full run, on the box it runs on** (user, 2026-11-10: "remember
  to heavy optimize grpo when it phase start after sft"). On the 80 GB H100 two levers nearly
  halve an update (measured below):
  - the fp32 policy and AdamW's states wait in pinned host memory while a window generates
    (`HostOffload`: 35 → 5.8 GiB resident, so generation batches of 512 rows fit, not 256; a 32 GB
    card needs [`--park-states`](phone-student.md#parking) too);
  - rollouts are as long as their stream plus evaluation's tail, and forwards are cut to their
    last kept token ([A rollout's length](#design)). The user approved moving the last reward
    there (2026-11-10, again 2026-11-13).

  Left: micro-batches by a frame budget (forwards average ~635 of 1,200 frames; ~4% of an update). Compare on the same streams by updates per GPU-hour.
  8-bit AdamW states were measured and rejected ([sft-speed](sft-speed.md#measurements)).
- **The GPU's idle between stages** (2026-11-14, 40 updates from the two-way model, each host step
  timed; `/Volumes/data/hibiki-zero-evals/box-60447659/idle_prof/`): a steady window (20 updates,
  406 s) idled ~14 s: ~8 s of `gc.collect()` after each generation batch (1.9 s each), ~1 s the
  one after the window's generator is dropped, 1.9 s moving the states, ~2 s each batch's warm-up
  and graph capture, 0.4 s `empty_cache`. Without the per-batch collection generation's gaps fell
  8.4 → 0.7 s a window, but the window's end collection rose 1.1 → 5.2 s (~2.6M objects) and
  updates spiked to 8–12 s against 6.5–7.1: at best ~1%, inside one run's noise, so it stays.
- **Profile first, on the pod**, with `nvidia-smi` sampled beside it: `python -m
  training.finetune.grpo_profile --cache-dir … --pair-cache-dir … --model-weight START --out-dir …`
  times generation at each `--gen-batch` (after compilation, graph captures in), the rewards
  serially and in workers, and the old-logprob pass and update at each `--micro-batch`, holding the
  states as a run does; an out-of-memory size is recorded and skipped, `profile.json` rewritten
  after each stage. Those times only choose sizes: before a long run, also profile the GPU kernels
  of a few generation steps and micro-batches (`torch.profiler`; user, 2026-11-25): attention over
  the whole KV cache, 37.7 of a step's 46 ms, hid that way for 1,600 updates ([sft-speed](sft-speed.md)).
- **Profiled on the box** (2026-11-13, the 700 W H100 SXM, the two-way run's final model, the
  caches `grpo_launch.sh` passes, T 1,200; Python 3.14t 29.0 against 3.12's 30.9 ms at 192 rows).

  | Stage | Measured |
  |---|---|
  | Generation with the states on the GPU, 192 / 256 rows | 29.0 / 32.9 ms a step; 5.52 / 6.47 rollouts/s; peak 66 / 74 GiB; 320 runs out of memory |
  | Generation with them on the host, 256 / 384 / 512 rows | 35.6 / 44.0 / 53.6 ms a step; 5.98 / 7.26 / 7.95 rollouts/s; peak 39 / 56 / 72 GiB |
  | Rewards, 128 groups | 2.3 s serial, 0.47 s in 8 workers |
  | π_old's logprobs, micro-batch 2 | 49,300 frames/s |
  | Update, micro-batch 2 | 15,400 frames/s, peak 68 GiB |
  | First update's ratio | exactly 1 |

  The profiler's estimate for the first window at its own lengths (640 streams; rollouts average
  819 frames and forwards 635 after the EOS cut; 90% end) at `--gen-frames 614400` (512 rows of
  1,200): ~11.7 s of generation, ~1.6 s of old logprobs, ~5.3 s of update, ~18.6 s an update. It
  overstates the short forwards' speed: in the end-to-end check below an update took ~20.5 s
  (~11.0 / 2.4 / 7.0 s), against 34.4 s with full-length rollouts on the same streams. So 800
  updates take ~4.9 h and 2,000 ~12 h with the evaluations (~3.7 min each); final BLEU 33.5.
- **The cut changes almost no reward** (2026-11-13): the same full-length rollouts scored over
  1,200 frames and over their cut length (the final model, GRPO's first 128 streams, 4 each).

  | Direction | Groups | Final BLEU, full / cut | Words past the cut | Same best rollout | Rank correlation |
  |---|---|---|---|---|---|
  | EN→VI | 75 | 26.92 / 26.98 | 0.34% | 100% | 0.989 |
  | VI→EN | 53 | 37.55 / 37.56 | 0.07% | 98% | 0.989 |

  The cut drops the rare late babble, and the groups' order, which the advantages follow, holds.
- **End-to-end check** (2026-11-13, on 60447659, no Hub): a 40-update run at the launcher's sizes,
  stopped after its step-20 pair and resumed, beside main's 20 updates on the same streams.
  - The first ratio was exactly 1 at the start and after the resume. No recompile landed
    between π_old's pass and an update.
  - The resumed state equalled the saved pair bit for bit, and every `HostOffload` round trip
    restored all 2,016 tensors exactly.
  - Generation peaked at 72.6 of 79.2 GiB, in a batch of 724 rows of 848 frames. Its peak
    follows ~6.3 + 1.07e-4 × rows × frames GiB, so `--gen-frames 614400` holds ~6 GiB in
    reserve in any window.
  - Host memory: 77 GiB pinned (blocks rounded to powers of two; `ALLOC_CONF` now pins 70.0 GiB on
    the 3B) and ~17 GiB more that can't be given back: `h100.sh sizes` asks 92 GiB.
  - Against main over the same 20 updates: final BLEU 32.45 against 32.50 and `eos_rate`
    0.922 against 0.920, with no systematic difference in loss or clipping.
  - Each process pays once: ~63–80 s of compilation in its first π_old pass, and 10–19 s each
    to pin the writer's and the offload's buffers.
  - A resumed window draws statistically equivalent rollouts, not identical ones (generation
    isn't bit-reproducible across processes), and evaluation moves ~±0.7 chrF between runs of the
    same weights, so judge a trend over several evaluations, not one.
- **On the H200 box** (2026-11-10, alone on the GPU, round 4's final model, every rollout 1,202
  steps and every forward 1,200 frames, before the cut): generation at 192 / 512 / 640 rows 25.1 /
  44.4 / 52.3 ms a step (6.36 / 9.60 / 10.17 rollouts/s, peak 66 / 107 / 124 GiB); π_old's
  logprobs 53,100–62,300 and the update 16,200–20,400 frames/s at micro-batch 2–6.
- **The start policy** loads as SFT's does (`model.load_policy`): its text EOS input row is reset
  to PAD's ([sft-training](sft-training.md#trainer)); rollouts and scoring share it, ratio still 1.
- **A failed evaluation promotes nothing**, though its pair still reaches the Hub (the non-empty
  gate: [sft-evaluation](sft-evaluation.md#checkpoint-selection)).
- **The gradient norm's scale** (0.42–0.95 million before clipping in a 2026-11-06 dry run,
  against SFT's ~8–15): the loss sums over every kept token of the update's 128 rollouts
  (Σ_q c_q Σ_t, as the paper writes it). Clip 1.0 rescales it, AdamW's step ignores scale, and a
  clipped parameter gradient (~2e-5) stays far above eps 1e-8, so it changes nothing.
- **The two-way run** (user, 2026-11-13): `grpo_launch.sh grpo_twoway
  weights/twoway_final.safetensors`, the two-way SFT's final model
  (`runs/twoway_sft/model_step287558.safetensors`, hard-linked into `weights/`), `--updates
  2000` (the rate is constant), judged at 800 against update 0 too and continued while the
  selecting chrF still rose beyond noise. Its caches: the tranche's real Vietnamese speech to
  English, English to Vietnamese from its voice-cloned English and `en_speech`'s recordings.
  - **Its evaluations** (`runs/grpo_twoway/val_log.jsonl`; "selecting" is the mean chrF of FLEURS
    dev both ways, "of 8" the mean over all eight sets, "EOS" the share of the eight sets' 1,833
    rows that emit the text EOS; every set passes its gates at every update):

    | Update | Selecting | Of 8 | End offset VI→EN / EN→VI | EOS |
    |---|---|---|---|---|
    | 0 | 37.45 | 39.97 | 2.9 / 3.5 s | 0.83 |
    | 200 | 38.00 | 41.04 | 1.6 / 2.1 s | 0.82 |
    | 400 | 38.89 | 41.80 | 1.3 / 1.8 s | 0.82 |
    | 600 | 39.52 | 42.68 | 1.1 / 1.6 s | 0.79 |
    | 800 | 38.88 | 42.68 | 1.1 / 1.5 s | 0.78 |
    | 1,000 | 39.86 | 43.17 | 1.0 / 1.3 s | 0.75 |
    | 1,200 | 39.97 | 43.25 | 1.0 / 1.3 s | 0.72 |
    | 1,400 | 40.76 | 43.77 | 1.1 / 1.5 s | 0.68 |
    | 1,600 | 40.24 | 44.17 | 0.9 / 1.3 s | 0.70 |
    | 1,800 | 40.14 | 43.80 | 0.8 / 1.2 s | 0.71 |

    800 looked like a plateau; the user had it go on to 1,000 ("maybe try one more 1k before we
    stop it", 2026-11-13), which set a new best. It went on toward 2,000, to stop after two
    evaluations in a row without a new best while the mean of 8 stopped rising too (a set's chrF
    moves ~±0.7 between evaluations: 1,200's +0.1 was noise, 1,400's +0.8, both directions up, is
    not). 200 updates take ~70 min with their evaluation. 1,800 met the rule, so the run was
    stopped there (TERM to the launcher, 2026-11-14 06:51 UTC+7); its best is update 1,400.
  - **Its EOS share falls** while the train log's `eos_rate` rises (0.93 at update 1 to 0.96):
    no reward pays for an EOS, and one before a stream's last row loses the rest of its text, so
    on validation's single rows the policy holds it back more often, while the last word comes
    sooner. The live runtimes never stop at an EOS, so for them a missing one costs nothing.
  - **Its test sets** (2026-11-14, `eval.py` seed 43 on the 11 two-way test sets, 7,015 rows):
    the mean chrF goes 41.12 (update 0) → 45.48 (1,400) → 45.68 (1,800). 1,400 beats update 0
    on every set (+2.6 FLEURS-vi test, +4.9 FLEURS-en test, up to +5.9), ends sooner (FLEURS
    end offset 2.7 → 0.9 s VI→EN, 3.5 → 1.4 s EN→VI) and leaves 2 rows empty against 18. 1,800
    against 1,400, paired bootstrap: +0.20 on the mean (95% CI −0.09 to +0.53), VI→EN +0.30
    (−0.06 to +0.68), EN→VI −0.06, FLEURS test −0.15 both ways. **Update 1,400 ships** (and
    is the students' teacher): validation chose it before the test sets were read, and they
    cannot tell the two apart. Outputs in `/workspace/evals/test_{start,grpo1400,grpo1800}/`.
  - **Its LAAL** (2026-11-15, `eval.py --laal`, FLEURS test, seed 43, batch 16): text LAAL 4.06 → 2.18 s VI→EN and
    5.04 → 2.52 s EN→VI from update 0 to 1,400 (medians 3.80 → 2.11, 4.80 → 2.38). The paper's
    short-form Table 1, on spoken words (later than text): LAAL 2.8–3.1 s, End Offset 1.9–2.4 s.
- **The run:** `training/tranche/box/grpo_launch.sh RUN START [ARGS…]` runs `./training/h100.sh
  grpo RUN` on its caches at the 3B's sizes, ARGS after them winning (a phone student adds its
  `--config-path`, `--text-weight 50` and its profile's sizes). `h100.sh` claims, locks,
  preflights and syncs as `run` does ([sft-recovery](sft-recovery.md#launcher)); its boot-hook
  line and a restore use `grpo` where an SFT run's use `run`, and fail on the other's run.
  - **Its caches** (from 2026-11-23): the tranche's VI→EN rows; EN→VI, the tranche's noisy copies
    and round 4e's 500 `en_speech` shards clean and noisy, timed by their `vi-en` copy
    (`--pair-cache-dir`): [envi-data](envi-data.md#the-runs-on-it).
  - **Start weight:** `--model-weight` loads on every resume, before the pair replaces it: keep it
    in `weights/`, not in an SFT run directory that gets cleared.
  - **Sizes** ([sft-recovery](sft-recovery.md#launcher)): disk 131 GiB on the 3B (94 at
    `--keep-checkpoints 1`; an SFT run's pairs, ~81 GiB, go first once on the Hub), GPU states
    46.7, RAM 92; the heads student under the 3B 42 at 1, 24.9 and 54.
  - **Stopping:** `kill -TERM` the launcher's pid alone and wait for its final sync, which uploads
    the newest pair, the best and the logs (~53 min at update 800: Xet sent ~4.8 GB of the model
    and ~4.5 GB of the trainer state as new data at ~12 MB/s). A group kill (`kill -- -PGID`,
    `restart.sh`) kills `hf_sync` too. Nothing restarts a crashed run. Relaunching a finished run
    loads the model and exits 0 (`train.py` exits before loading).
  - No commits or edits to tracked files in the run's worktree while it runs: a resume needs
    `run_id.json`'s commit at HEAD, and the preflight no tracked changes.

  `train_log.jsonl` holds, per update, the loss, the ratio mean and its maximum deviation, the
  clip fraction, the gradient norm, the final BLEU, and the window's generation, reward-wait and
  old-logprob seconds.
