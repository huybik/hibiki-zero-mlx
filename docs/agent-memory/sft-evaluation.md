# SFT evaluation

Read when touching `training/finetune/eval.py`, `training/finetune/validate.py`,
`training/finetune/eval_sets.py`, the free-running evaluation every trainer shares
(`training/finetune/eval_rows.py`, `generation.py`, `metrics.py`), `data/eval/`, the validation and promotion in
`training/finetune/train.py`, or the input level stage (`inference/hibiki_mlx/level.py`).
Back to [CONTEXT.md](../../CONTEXT.md) · [Checkpoint selection](#checkpoint-selection) ·
[Side tools](#side-tools) · [Recording results](#recording-results) ·
[Evaluation sets](#evaluation-sets) · [Input level](#input-level)

Every decoded translation's voice is scored as [voice-scores](voice-scores.md) says. The trainer is in
[sft-training](sft-training.md); checkpoint files, resume and sync in [sft-recovery](sft-recovery.md#checkpoints-and-recovery).

## Checkpoint selection

- Checkpoints are chosen on free-running translation of real Vietnamese (decided 2026-11-02): the
  PhoMT run's teacher-forced loss kept improving while its translations got worse
  ([exposure-bias](exposure-bias.md#why)), and its FLEURS validation loss rose 5.8426 → 7.2782 from
  step 18,000 to 135,000 while unseen PhoMT's fell: its 5% FLEURS share replayed 1,392 rows 25.8
  times an epoch, so validating on the training domain alone would have promoted step 135,000 and
  hidden the regression. Each validation logs the teacher-forced losses of each validation cache's
  streams, then translates `--eval-pairs` (default FLEURS dev, `en-vi-val/cv27` and
  `en-vi-val/libriheavy`, so build the [evaluation sets](#evaluation-sets) before training; rows
  need `duration_s`) with `eval.py`'s sampling, reseeded per batch from `--seed`.
- Each pairs file is scored as its own set, named `<folder>/<stem>` (`metrics.score_sets`; decided 2026-11-03). One
  blended score would hide the gap between the training data's own domain and real speech, weigh sets by their length
  (corpus chrF and BLEU) and let one set's rows carry another's gates.
- `best_step*.safetensors` is a hard link to the checkpoint whose every set passes the generation
  health gates (`metrics.generation_health`: at most a tenth of its rows empty, at most 12 in 128
  repeating a 4-gram, a mean length ratio of at most 2) with a strictly higher mean corpus chrF over
  the first set of each direction (`eval_rows.selecting_sets`, by the column a set's audio is in):
  FLEURS dev for a VI→EN run, because the phone hears real speech; FLEURS dev both ways for a
  two-way run (user, 2026-11-11: the VI→EN set alone kept the early checkpoints, before EN→VI had
  learned) (`best.json`: `step`, `model`, `metric` `selecting_chrf`, `chrf`; a `best.json` of the
  earlier `free_running_chrf`, the first set's alone, does not load). A run whose checkpoints all
  fail the gates promotes none. The EOS count is reported, not gated (decided 2026-11-04): no
  checkpoint of either stream run reached the 91% it once needed (at best 268 of 361 FLEURS rows)
  while chrF rose, so it blocked every promotion. `val_log.jsonl` holds `teacher_forced` (by
  validation cache), the validation's `seconds` and, under `free_running`, each set's metrics per
  step; `eval/stepNNNNNN/predictions.csv` has an `eval_set` column.
- Training's chrF ranks the checkpoints of one run. Training (`generation.validate_free_running`,
  which SFT and GRPO share) and `eval.py` both translate through `generation.translate_rows`, rows
  sorted by `duration_s`, in bf16 batches of 64 by default, and `eval.py` passes every row of every
  `--pairs` file in one call (a direction-toggle model's repeat sets after them, as its run adds them), so given
  the trainer's `--eval-pairs` in order, its `--eval-batch-size` and its `--seed`,
  `eval.py` builds the trainer's batches; device numerics still differ. A set's score depends on the
  rows it shares batches with (batches are reseeded by index, and a row that never ends generates
  until its batch does), so FLEURS chrF from mixed batches does not compare with FLEURS scored
  alone: compare checkpoints under one `--pairs` list, seed and batch size.
- What a validation holds (`box.EVALS`; user, 2026-12-11: "only keep the essentials so that validation runs 4x
  faster"): FLEURS dev each way, which selects, the two short sets, FLEURS dev's repeat sets cut to their first 119
  rows by id (`eval_rows.REPEAT_ROWS`), and the loss on `--val-batches 64` of each [validation cache](tranche-cache.md#the-validation-cache).
  The epoch's 11 sets and their repeat sets (4,664 rows) took 307 s at `upstream_40k_rep` 162,000: ~49 s before
  generating (that loss, the bf16 copy, the pair's save), 19 batches of 256 generating 151 s (each its longest clip
  plus `tail_s` 20 s), and ~5 s after each scoring its voices row by row (`voice_scores.score` now takes a batch).
  These 1,791 rows generate in 7 batches and 69 s (`box.py score` at 171,000): ~2.2x on generation, ~2.4x a
  validation by estimate, the decay's first giving the trainer's; 4x would need a shorter `tail_s`, which cuts the
  late rows it scores, or batches of 512 beside the trainer's ~75 GiB. Nothing may run beside a batch's generation:
  moshi captures its CUDA graphs in global mode (`moshi/utils/compile.py`), and another thread's CUDA calls, even on
  their own stream, invalidate the capture (0f0033ce, reverted, `upstream_stable` 72,000).
- How far a score can be trusted (round 4's final model, 2026-11-10):
  - The same checkpoint, pairs, seed and batch size in two processes gave `en-vi-val/cv27`
    chrF 43.84 and 43.13 (79 and 80 rows ended): which graphs a process has compiled moves bf16
    near-ties, and sampled text diverges after one. Under ~1 chrF on a 180-row set, or ~0.6 on
    FLEURS dev, is noise; compare rounds on the test sets, in one call.
  - A row's text ends at its first EOS, as upstream's decode cuts it, even when the EOS comes before
    the source ends (the MLX and Swift runtimes' file mode goes on past such an EOS,
    [mlx-inference](mlx-inference.md)). 8–12 of FLEURS dev's 361 rows end that way at each of round
    4's validations, worth at most 0.2–0.5 chrF there.
  - 2–5% of the `en-vi-val` Common Voice rows (clips under ~6 s) get no word and no EOS at all,
    depending on the seed (nine of 180 failed a gate of 8 in a GRPO dry run), so the non-empty gate
    allows a tenth of a set (18 of 180, 36 of FLEURS dev's 361): sampling cannot reach it from 5%,
    and a collapse into silence still fails it. chrF already counts an empty row as a miss.

## Side tools

- `eval.py` is the correct-source free-running check on a pair file (`id`, the source audio,
  the reference text, `duration_s`): a file's audio column picks its direction
  (`eval_rows.EVAL_DIRECTIONS`: `vi_audio` scores against `text_en`, `en_audio` against `text_vi`;
  [two-way](two-way.md)), and files of both directions share batches. Its defaults are
  `generation.GenerationConfig`'s, which training's checkpoint selection uses too.
  - `translate_rows` samples every token at temperature 0.8, top-k 250, as the paper does
    (Sec. 4.5), until every row has emitted the text EOS, or 20 s past the batch's longest source.
  - Each prediction records `end_offset_s`, the time from the end of the source audio to the
    last generated word; the metrics report their median. It times the text as the 3B's
    `max_delay` of 2 places it, so a parallel-heads student's larger one (up to 8,
    which delays only its speech) is taken off ([student-heads](student-heads.md#design)).
  - With `--laal` (off by default, for a one-time comparison with the paper; the trainers'
    validation never computes it) it also records `laal_s`, text LAAL as the Hibiki-Zero paper
    computes it (Papi et al. 2022): each word's time less where an even pace over the source puts
    it, γ = source duration ÷ max(generated, reference words), averaged up to the first word at or
    after the source's end; the metrics report their mean (`mean_laal_s`) over the rows with a
    word, so a model that leaves hard rows empty looks faster; so does one that cuts rows short
    (an early EOS or silence leaves late words' even-pace times above their real ones, down to
    negative LAAL). A word is timed at its last piece (`generation.word_frames`), one frame after
    the source its token heard, as the end offset is. This is the paper's text LAAL (its RL plots);
    its Table 1 times Whisper words in the generated speech, which lags the text by `max_delay`
    frames and each word's length, so its speech LAAL should run above ours.
  - Decided 2026-11-03 (run 1's step 18,000, 48 FLEURS dev rows): at text temperature 0.4, which
    sharpens each frame's choice between a word and PAD toward PAD, the model fell behind, stalled
    and ended 11 rows, against 27 at 0.8 with the same 8 s tail and 33 with a longer one (chrF
    18.2 → 21.6 → 22.0). Its EOS came 2–14 s after a row ended (median 6.6 s): the 8 s tail cut a
    third. EOS is all or nothing: a row that ends peaks at P(EOS) 0.9–0.95, 5–38 frames after its
    last word (training's: a median 13); one that never ends at 0.002–0.05, past any threshold.
  - On the Mac (48 GB M4 Pro, torch 2.15), `--device mps` can score a checkpoint
    ([environment](environment.md#storage)): the second run's five sets (1,081 rows, `--seed 43`)
    in 21.5 min at batch 64, a 23 GB peak footprint, swap flat. Measured 2026-11-04:
    - A step is bound by per-op dispatch, not the GPU: 120 ms at batch 16 and 171 at 64, so rows
      per second nearly triple from 16 to 64. Batch 96 adds ~15% for 4 GiB more and pads more.
    - The KV cache sized to the batch's steps (`generate_batch`) took a batch-64 step from 318 to
      202 ms and 27 to 12 GiB (torch 2.13). Greedy text tokens matched the full cache over 150
      steps; 97% of audio tokens did, the rest split off at bf16 near-ties.
    - moshi's `torch.compile` gains nothing on MPS (`NO_TORCH_COMPILE=1` is within noise).
      PyTorch's MPS cache keeps each finished batch's blocks without reusing them (5 GiB a batch,
      to 50 GB and swap), so `translate_rows` empties it after each batch on MPS (7 GiB held).
    - With `--checkpoint`, `eval.py` and `validate.py` never read `--model-weight`
      (`model.load_lm`): 3.4 s against 11.0 s on MPS. `load_model` converts an fp32 checkpoint
      tensor by tensor, so its fp32 and bf16 copies are never whole at once (that held 18 GiB).
- `inference/tools/gate.py` scores an MLX model directory (quantized or BF16) on pairs files with this scoring
  (`metrics.score_sets`) and `translate_rows`' sampling and input, one row at a time, on the Mac ([mlx-inference](mlx-inference.md#gates)).
- `bootstrap.py A B` pairs two `eval.py` predictions.csv (`box.py test`'s): 1,000 shared resamples (seed 43) of each
  set's chrF, the 95% interval of B − A per set, the 11 test sets' mean (grpo1400 → 1800: +0.20, [−0.12, +0.51]),
  each direction and the gates' real speech.
- `validate.py` reports teacher-forced losses with BF16 weights on the validation streams of one
  cache, planned as `train.py` plans them, so it takes the other direction's cache as
  `--pair-cache-dir` ([sft-training](sft-training.md#target-timing)).
- `train.py`, `validate.py` and `eval.py` share `model.py` (loading) and, as each needs them,
  `losses.py` (teacher-forced losses) and `eval_rows.py`, `generation.py` and `metrics.py`
  (free-running translation and its scores). `train.py` and `eval.py` take a required `--out-dir`.

## Recording results

- Record every validation and test in full, for later reports (user, 2026-11-15). That means each
  set's chrF, BLEU, End Offset, length ratio, empty rows and health, and LAAL when the run
  computed it (`eval.py --laal`), not only the selecting score. Record what produced them too: the model and update, seed, batch, sampling,
  date and output directory. A rounded "~2.3 s" or one set's number is not a record.
- The owning note holds a full per-set table for each model that matters (the selected and the
  shipped ones), and points to the raw outputs for the rest.
- Raw outputs must outlive the box. The Hub gets a run's logs only on its final sync, and `/workspace/evals/` never.
  - Before a box ends, copy every run directory to the Mac, leaving out weights, optimizer
    states and WAVs. That covers `val_log.jsonl`, `best.json`, `train_args.json` and `eval/`.
    Copy `/workspace/evals/` too: every test's `metrics.json` and `predictions.csv`.
  - The destination is `/Volumes/data/hibiki-zero-evals/box-<id>/`.
    `/Volumes/data/hibiki-zero-evals/all_metrics.py FOLDER` flattens every value in a copied box
    into `FOLDER/all_metrics.csv`, one row per run, step, mode and set.
  - Mac runs (the gate, noise tests) write their outputs under `/Volumes/data/hibiki-zero-evals/mac/`,
    never only to a session's scratch directory.

## Evaluation sets

`training.finetune.eval_sets` (huggingface_hub, pyarrow, sphn, soxr and torch, and for
`giga-heldout` PyAV and num2words, so it runs on the Mac or the pod) writes `eval.py` pair files
under `data/eval/`; they are never trained on. They are also in the dataset repo under `eval/`,
audio included, and a pod downloads them ([finetune](../finetune.md#set-up-a-pod)):

| File | Rows | Hours | Use |
|---|---:|---:|---|
| `fleurs-vi/dev.jsonl` | 361 | 1.19 | checkpoint selection (Vietnamese to English) |
| `fleurs-vi/test.jsonl` | 857 | 3.00 | final report |
| `multimed-vi/select.jsonl` | 1,718 | 3.01 | non-regression gate; validated until 2026-12-11 |
| `multimed-vi/final.jsonl` | 1,719 | 3.02 | final report |
| `en-vi-val/cv27.jsonl` | 180 | 0.25 | in-domain check; validated until 2026-12-11, its `-noisy` and `-en` kin too |
| `en-vi-val/libriheavy.jsonl` | 180 | 0.66 | in-domain check, as `cv27` |
| `en-vi-val-noisy/{cv27,libriheavy}.jsonl` | 360 | 0.91 | the same rows under simulated recording conditions ([noisy-source](noisy-source.md#evaluation)) |
| `giga-heldout/test.jsonl` | 1,000 | 1.07 | the real-Vietnamese tranche's own distribution, held out; on the restricted repo (below) |
| `fleurs-en/{dev,test}.jsonl` | 392, 641 | 1.04, 1.76 | English to Vietnamese: FLEURS `en_us` audio against the `vi_vn` text of its sentence (8 rows without one skipped); dev selects the English-to-Vietnamese side; not in `eval/` yet |
| `en-vi-val-en/{cv27,libriheavy}.jsonl` | 360 | 1.04 | English to Vietnamese: `en-vi-val`'s rows with their English recordings; not in `eval/` yet |
| `en-vi-val-en-noisy/{cv27,libriheavy}.jsonl` | 360 | 1.04 | `en-vi-val-en`'s clips under simulated recording conditions, for English to Vietnamese ([noisy-source](noisy-source.md#evaluation)); not in `eval/` yet |
| `giga-heldout/short.jsonl`, `yodas-en/short.jsonl` | 400, 400 | | 1–5 s turns each way, at each validation after FLEURS dev ([short-turns](short-turns.md#evaluation)) |

- **Open: the user's own phone recordings** (conversational Vietnamese on a phone mic, 2–3 min
  monologues included, long enough to show whether the lag grows), the final gate before shipping.
- FLEURS is quiet, `fleurs-en` most: its clips peak at a median −39.6 dBFS (191 of 392 under −40), `fleurs-vi`'s at
  −14.5 (135 of 361 under −20), against −2 to −7 for `en-vi-val`, `en-vi-val-en` and MultiMed-ST: [input level](#input-level).
- `giga-heldout` samples, with `random.Random(0)`, 1,000 rows of GigaSpeech 2 archives 86 and 98
  (`repo.SOURCES["giga"].heldout`; 572 and 428 rows from 366 recordings, clips 0.7–17.6 s, median 3.38 s), from the
  rows `filters.vi_gate` keeps that share no run with the training text. Those archives are held out of training
  whole: voice.py and the cache build skip them, and nothing had voiced or cached them when they were chosen.
- Holding out archives does not hold out the text: GigaSpeech 2's recordings repeat stories,
  forecasts and outros across archives, and the same Vietnamese got the same machine English
  (`98-40-23` and the cached `147-317-17` share their reference). Of the 44,038 rows the gate keeps,
  16,717 (38%) share a run (the cache build's rule, `filters.runs`: 13 syllables, or a whole
  sentence of 9–12) with the transcripts of a doc of any other tranche shard, all of which are or
  will be training, joined in order as the trainer joins a doc's rows into a stream (a sentence can
  span two segments: `98-330-175` is `85-142-95` and `-96`); they are dropped before sampling
  (15,774 when each segment was matched alone). The rule cannot see rows under 9 syllables (stock
  phrases, not leaked content), so they make 24% of the set against 14% of the gated rows (mean clip
  3.84 s against 4.18 s), and 66 of those 239 equal a training segment word for word ("xin chào và
  hẹn gặp lại"), so their references were likely trained on. `en_speech` is not scanned: its
  Vietnamese translates English read speech.
- Each row is one segment, as a cache row is, decoded as the cache build decodes, but written as
  16-bit WAV (29 clips reach full scale) and resampled by `eval.py` with sphn rather than soxr;
  `text_vi` is the corpus transcript (upper case) and `text_en` the tranche's machine English, so
  its scores sit apart from FLEURS's human references. The build reads the tranche repo at a pinned
  commit (`GIGA_HELDOUT_REVISION`), so every pod writes the same rows.
- GigaSpeech 2's terms keep its audio off the public dataset repo (an upload of `data/eval` to its `eval/` passes
  `--exclude "giga-heldout/*"`): its sets and audio are on the private restricted repo's `eval/giga-heldout/`, which
  `box.py prepare` fetches; `eval_sets --sets giga-heldout` builds test.jsonl from the gated tranche (~5 min on the
  Mac). It is not in the cache build's overlap check (`filters.EVAL_SETS`): the build drops overlapping rows instead.
- FLEURS `google/fleurs` at `70bb2e8`: `vi_vn` 16 kHz WAV read speech; `text_en` is the `en_us` raw text of the same
  sentence id (every Vietnamese row has one). Several speakers read each sentence, so ids are the WAV stems.
- MultiMed-ST `leduckhai/MultiMed-ST` at `d8c3b30`, Vietnamese `corrected.test` (3,437 rows), split
  by a `random.Random(0)` shuffle into `select` and `final`. Every clip is **8 kHz** mono Vorbis
  (the card's 16 kHz is the decode rate): telephone band. Segments are cut mid-phrase (one starts
  with the tail of "bệnh viện") while the English is a clean sentence, so read chrF rather than
  BLEU. Only the test split's English was corrected by annotators; `eval` and `train` are raw Gemini
  drafts and are not used. No conversation ids exist, so the halves may share conversations.
- `en-vi-val` samples, with `random.Random(0)`, 180 rows per source from the validation split of
  `anquachdev/common-vi-en` at `2ce8777`: Common Voice dev (173 speakers) and Libriheavy dev (68
  speakers). Its Vietnamese is the TTS the training data uses, so read against FLEURS it separates
  translation failures from the real-speech gap. `sphn` decodes the Opus clips but keeps the
  encoder's pre-skip (312 samples) and the last packet's padding (168 or 648 samples here); the
  builder drops both, then writes 48 kHz WAV (a few peaks above full scale clip). That is the
  training decode (PyAV, FFmpeg's own Opus decoder) on the Common Voice clips, but not on the
  Libriheavy ones: libopus there sits 2 samples off with differences up to 0.45 (pod, 2026-11-04;
  [noisy-source](noisy-source.md#checks)). Scores are comparable across checkpoints either way. It
  cuts at the stored duration, not the last granule: the TTS encoder (`en_vi_dataset.tts.encode`)
  counts the pre-skip twice, so granules run 312 samples high. It refuses a clip that is not mono,
  has an output gain, or decodes shorter than its stored duration or a 20 ms packet or more longer.
  The rows keep `speaker` and `source_row`.

## Input level

Every runtime and `eval.py` raise quiet source audio before Mimi with one level stage,
`inference/hibiki_mlx/level.py` (`Leveller`; Swift's `Audio.Leveller` mirrors it sample for sample:
equal on 14 signals in 1-, 2- and whole-clip frame chunks, 2026-11-26). Each 80 ms frame takes one
gain from two trackers of the frame peaks, a signal envelope (instant rise, 6 dB a second fall) and
a noise floor (instant fall, 1.5 dB a second rise; digitally silent frames, under one 16-bit step,
leave it as it is): quiet speech is raised toward −6 dBFS, by at most 44 dB, unless that would lift
its noise floor past −26 dBFS. Frames whose envelope is above −6 dBFS pass unchanged, and nothing
clips. Non-finite or multichannel input is an error (Swift: `HibikiError.badAudio`, the session left
as it was). `eval_rows.read_source` levels each clip as a stream of its own (its `_stereo.wav` keeps
the levelled source, what the model heard); `main.py` levels a file's first channel or a mic
session, `Translator` a session (`reset` starts a new one); `prime` feeds its primers as recorded,
at −6 dBFS already. Scores do not compare across settings: none from before the stage (2026-11-12)
with later ones, most of all on FLEURS, nor from before 2026-11-26, when the first settings (−20,
−40 and 30 dB; the "Why" and "On the model" measurements below) all moved 14 dB louder: no loss
beyond noise on the 11 test sets' mean, quiet FLEURS-vi gained, EN→VI FLEURS lost a little, and
noise alone drew no more words ([the test](exposure-bias-runs.md#the-level-stage-test)).

Why (2026-11-12, the two-way run's predictions at 60,000 and 72,000; true sample peaks):

- Mimi codes quiet speech differently from the same speech loud. Against a −6 dBFS peak, the
  semantic codebook of ten loud FLEURS-en clips agrees on 96% of frames at −7 dBFS, 76% at −16,
  51% at −26, 19% at −36, 4% at −46 and 3% at −56, where 60% of frames take the codes of digital
  silence (4% at −7; moshi Mimi on the CPU). Levelled, loud clips lowered to −46 agree on 72%,
  and the FLEURS-en clips that came out empty on 74% (5% as heard), their silence codes 22% → 6%.
- Training never hears it: its sources peak at a median −2 to −6 dBFS (`en-vi-val`'s TTS,
  `en-vi-val-en`'s Common Voice and Libriheavy, `giga-heldout`'s GigaSpeech 2, none of its 1,000
  under −20), the noisy copies up to 15 dB lower (`augment.GAIN_DB`).
- The model translates quiet clips worse, then not at all. chrF of the non-empty rows by peak:
  FLEURS-vi 28.4 under −30 dBFS, 31.0-33.3 at −30 to −20, 37.3-41.2 above −20; FLEURS-en
  10.8-12.4 under −45, 15.5-16.4 at −45 to −40, 22.1-24.2 at −40 to −30, 26.1-29.7 above −30.
  Empty rows: FLEURS-en 34-61 of 191 under −40, 4 of 41 at −40 to −35, 1 of 160 above −35;
  FLEURS-vi's 3-5 all at −40 to −25 (none of 226 above −20). MultiMed-ST, peaking above
  −12 dBFS on 90% of its clips, shows no trend.

The noise ceiling: the gain cannot tell quiet speech from a quiet room, so with the envelope
alone a stream's start and every pause were raised to the target like speech (at the first
settings a −45 dBFS room to −20, and 22% of `en-vi-val-noisy`'s frames). With the floor tracker,
noise-only streams at −66 and −45 dBFS come out with their loudest frame at −22 to −23, as do
−45 dBFS noise after 2 s of digital silence and a −55 room after a 3 s mute that outputs zeros.
The first ceiling, −40, sat where the English training recordings' quietest 80 ms frame stays in
90% of clips (Common Voice −40, Libriheavy −48 dBFS at p90; medians −63; the VieNeu TTS is
digital silence; the tranche's GigaSpeech 2 runs louder, median −33, and `en-vi-val-noisy` −43);
the current one is 14 dB over it. What it costs or leaves:

- Speech whose quietest frames are less than ~20 dB under its peaks is raised less: leon.wav
  (continuous narration) lowered 30 to 50 dB comes out at −15 dBFS each time. Quiet speech whose
  pauses are exact zeros (noise-gated, trimmed) is raised less still, as only its speech frames
  set the floor: leon with its quietest 30% of frames zeroed, lowered 45 dB, comes out at −20.
- Frames from −90 to −70 dBFS set the floor at its lowest, so a real room that gets louder (a
  fan switched on) is raised toward −6 until the floor has risen to it: −75 dBFS for 2 s, then
  −45 noise, comes out near −6 at its onset, −8 to −11 at 4 s, −13 at 6 s and −19 at 10 s,
  its loudest frame settling near −23 once the floor has caught up (~15 s; three noise seeds).
  A mute that dithers (±1 16-bit step) counts as such a room. Only digital silence is left out of
  the floor; leaving out everything under −70 cost the quiet FLEURS clips' agreement 0.74 → 0.59,
  because their own floor is under −70 (FLEURS-en median −83, 2-3 16-bit steps).
- Mic mode on speakers: the stage raises the echo of the translation like any quiet sound, up
  to speech level a few seconds after the user stops talking, so mic mode cancels the echo
  before the stage ([mlx-inference](mlx-inference.md#runtime)).
- Frames raised over eight test sets' clips: FLEURS-vi 99%, FLEURS-en 98%, Libriheavy English 93%,
  `en-vi-val-noisy` 83–88%, Common Voice English 77%, MultiMed-ST 76%, the TTS 57% (45, 73, 4,
  13–17, 19, 5 and 1% at the first settings). The training caches were coded without the stage.
  leon.wav as it is (peak −3.8 dBFS) passes unchanged.

On the model (2026-11-13, the two-way run's step 252,000, `eval.py` batch 64, seed 47 without
and with the stage, seed 48 without for the noise between seeds):

- FLEURS-en 23.15 → 33.39 chrF, empty rows 36 → 4 (its 191 clips under −40 dBFS: 35 → 4 empty,
  18.0 → 34.1 on the non-empty rows); FLEURS-vi 36.21 → 39.35, empty rows 6 → 0 (seed 48: ±0.8).
- The loud sets hold: MultiMed-ST 37.37 both, `en-vi-val` 43.18/45.45 → 44.05/45.41,
  `en-vi-val-en` 31.83/38.72 → 32.77/39.73 (seed 48 moved cv27 2.8). `en-vi-val-noisy`,
  averaged over seeds 47 and 48: cv27 41.33 → 41.11, Libriheavy 42.62 → 43.07.
- Noise only (white −66 and −45 dBFS, −45 after 2 s of zeros, pink −55 and −40; each fed as
  either direction's source, seeds 47 and 48): text on 12 of 20 without the stage and 10 of 20
  with it. The stage adds none, but the model is not silent on noise: training's gaps between
  rows are digital silence ([sft-training](sft-training.md#trainer)) and its noisy clips carry
  noise only around speech.
