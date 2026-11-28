# EN→VI transcript translation

Read when touching the EN-VI dataset's `text_vi` or `/Volumes/data/datasets/en_speech_vi_text`, judging
a row's Vietnamese by the engine that wrote it, or translating English transcripts to Vietnamese again.
Back to [CONTEXT.md](../../CONTEXT.md) · [What exists](#what-exists) · [Engines](#engines) ·
[Prompt and checks](#prompt-and-checks) · [Retranslation](#retranslation) · [Running it again](#running-it-again)

## What exists

Every `en_speech` clip has a Vietnamese line for voice-transfer TTS to read ([vi-tts](vi-tts.md));
Vietnamese is the model's source stream, so each line stays aligned with its English audio. The
translation is finished; the lines are the EN-VI dataset's `text_vi`
([en-vi-speech-dataset](en-vi-speech-dataset.md)).

- 3,388,263 unique texts (526M characters) in 3,490,088 rows, by engine ([Engines](#engines)):
  Claude Sonnet 5.5 616,834 (all Common Voice), Gemini 3.8 Flash 375,868 and Muse Spark 1.3
  Contributor 2,395,561, those two only Libriheavy: no Common Voice text went to Google or Meta.
- `/Volumes/data/datasets/en_speech_vi_text/` keeps the working files: the selection
  (`texts.parquet`, `rows.parquet`), each engine's accepted batches (`translations.jsonl` for
  Claude, `gemini/translations.jsonl`, `muse/translations.jsonl`, `retranslations.jsonl`: `en`,
  `vi`, a later file's translation of a text winning; Gemini's and Muse's also `key` and `usage`)
  and rejected output (`rejects.jsonl` beside each), `claims.parquet` (which Libriheavy texts went
  to which paid key), each step's log, and the export, `train.parquet` (3,480,566 rows) and
  `validation.parquet` (9,522) of `id`, `text_vi`.
- The export's gates flagged 267 lines identical to the English and 167 over twice its length, and
  dropped none: they mostly flag good output (on the validation texts the 22 identical lines are
  names, the 17 long ones translate very short lines; Gemini's 35 long lines without Vietnamese
  diacritics are Latin, name lists and addresses kept as written).
- The tool that made it, `training/prep/translate_en_speech.py` (steps `texts`, `translate`, `claim`,
  `gemini`, `muse`, `retranslate`, `export`), was deleted once the translation finished; recover it
  with `git show 491422c:training/prep/translate_en_speech.py`.

## Engines

The Claude subscriptions' weekly caps would have stretched the whole corpus over weeks, so the user
chose to put 1,000 hours of Libriheavy on each of two paid Gemini keys, not to pay ~$300 more for
the rest on Gemini, and to give all the remaining Libriheavy to Muse while Sonnet finished the
Common Voice text (user).

- **Claude Sonnet 5.5**, low effort, through the local Claude API (subscription quota). In a blind
  benchmark on 100 validation transcripts, mean adequacy judged by Opus/Sonnet was 4.59/4.31 for
  Opus, 4.43/4.24 for Sonnet (tied on short Common Voice lines) and 3.82/3.74 for Haiku, which made
  meaning errors; Opus 5.5 costs twice Sonnet 5.5 per token, so Sonnet. Its Vietnamese is 1.00× the
  English characters. It refuses one Common Voice sentence ("Aqueous cyclodextrin solutions can
  generate aerosols in particle size ranges suitable for pulmonary deposition."), whose clip was
  deleted from the corpus ([en-speech-corpus](en-speech-corpus.md)).
- **Gemini 3.8 Flash** through the Batch API (half the interactive price), `thinking_level` LOW (it
  has no minimal; it used no thinking tokens): its share, 513,727 texts (105M characters), took 30
  minutes for ~$75 (30.1M input and 34.0M output tokens), 99.9% of lines accepted in the first
  rounds. Its Vietnamese is 1.10× the English characters, which matters for the 280-frame cap once
  voiced. Its errors are nuance: word choice, a plural "you", a stronger or weaker shade than the
  English. Of its lines, 10 came back empty (blocked), 1 `PROHIBITED_CONTENT` and 1 `RECITATION`
  (Freud-style passages and verse); one such line failed alone and went to Claude.
- **Muse Spark 1.3 Contributor** (`meta/muse-spark-1.3-contributor`) through OpenRouter's
  synchronous API (it has no `:batch` variant), `reasoning.effort` `minimal` (reasoning cannot be
  off): all 2,395,561 claimed texts for $33.93, slightly stiffer Vietnamese. Contributor prices buy
  Meta the right to train on prompts and replies, so Muse got only Libriheavy text, never a text with
  a Common Voice row. Its Vietnamese is 1.01× the English characters. `low` was rejected: 33% of
  its output reasoning against ~3%, dearer, scored lower, and one batch wrote `39}` for `39|`.
- All engines judged blind together on 100 Libriheavy validation lines (adequacy/fluency, 1-5):

  | Engine | Opus judge | Sonnet judge |
  |---|---:|---:|
  | Sonnet | 4.26 / 4.15 | 3.97 / 3.84 |
  | Gemini | 4.20 / 4.04 | 3.85 / 3.71 |
  | Muse `minimal` | 4.09 / 3.78 | 3.87 / 3.62 |
  | Muse `low` | 3.91 / 3.81 | 3.70 / 3.54 |

  Muse `minimal` trails Sonnet in fluency by 0.37 ± 0.10 (Opus) and 0.22 ± 0.10 (Sonnet judge),
  with literal calques and stiff word choice; in adequacy it is within ~0.1 of Gemini.

## Prompt and checks

- Every engine got the same prompt, line format and acceptance check. Lines went in and out as
  plain numbered `n|text` in batches of up to 200 (Libriheavy in recording order, so a batch carries
  the neighbouring book text for names, gender and forms of address), the instructions in a cached
  prefix; a batch was accepted only with exactly one `n|` line per input (about 1 batch in 350
  failed, mostly a translation broken across lines), and rejected lines were retried in smaller
  batches, then alone.
- Measured against that on Claude: one call per line +80% cost, no prompt cache +2.2%, no output
  numbers −2.1% (but merged or split lines would pass unnoticed), Telex or VIQR output +26% or +61%.
  Output was ~88% of the cost, 0.60–0.62 tokens per English character. On Gemini a trimmed
  120-token prompt saved ~1% of cost but lost 0.06-0.14 adequacy and ~0.16 fluency on both judges,
  so the full prompt stayed.
- The prompt keeps dialogue quotes and the English order of clauses: a wording that banned
  quotation marks made Sonnet move speech tags to the front of the line.

## Retranslation

- Muse and Gemini wrote letters of other scripts into some lines, mostly mid-word: 7,095 texts
  whose English has none, 3,860 with Chinese, Japanese or Korean (`kính畏`) and the rest Cyrillic
  (`thế là спас`, ~2,700 rows), Arabic, Thai, Devanagari, Greek and a few others. Where the English
  has them too (`京都`), they are right and stay. Sonnet does it as well, on some Sino-Vietnamese
  words (`征 dụng`, `ngoại延`), at any effort; instructions asking for Latin letters only fixed some.
- Those texts were translated again, rejecting any batch that still held such letters: on Sonnet
  at low effort, then the lines failing alone on Opus at high effort (7, all fixed), into
  `retranslations.jsonl`. `retexts.parquet` (`id`, `text_vi`) lists the rows of every
  retranslated text: 7,102 texts, 7,152 rows in 1,460 shards, voiced again with
  `en_vi_dataset.tts --texts` ([vi-tts](vi-tts.md#running)).

## Running it again

Only if a rerun is decided (the tool: [What exists](#what-exists)):

- Cost per million English characters: Gemini's Batch API ~$0.72 ($0.375 input and $1.875 output
  per million tokens, both double on 2027-01-01; it counts 0.29 input and 0.33 output tokens per
  English character, the instructions 311 tokens); Muse ~$0.09 ($0.10 input, $0.20 output per
  million tokens, ~$0.69 per 1,000 batches).
- Speed: Gemini's 2 × 1,000-hour jobs (~6,650 batches each) finished within 6 and 20 minutes, 30
  with three retry rounds a key; Batch API jobs are limited per project in enqueued tokens (3M on
  Tier 1, 400M on Tier 2), and a 1,000-hour job (~15M input tokens) was accepted on both keys, so
  they are above Tier 1. Muse is bound by latency (~25 s a call), not rate limits: 48 calls in
  flight ran ~110 batches a minute and 96 ~210, with no 429s.
