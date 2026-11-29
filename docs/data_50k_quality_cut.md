# Cutting the current data by the 50k quality plan

Date: 2026-11-29 · Code: [PR #225](https://github.com/huybik/hibiki-zero-mlx/pull/225) · Companion to
`docs/data_50k_quality_plan.md`

The current training data (8.78M rows, 17,734 h of recordings in each direction) now has a curation:
for each row and each direction, either "keep" or the first quality gate that leaves it out. Training
reads it with `--curation` and skips the rows it leaves out. No cache is rewritten.

As of this writing, VI→EN keeps ~12,500 h and EN→VI ~6,400 h. Part of the audio is still being
measured. Once it is, expect roughly **11,500 h VI→EN** and **5,500 h EN→VI**; the final numbers
come late on 2026-11-29.

## What a row must pass

The gates run in this order, each on the rows the ones before it kept. Hours are those of each row's
source recording.

| Gate | Leaves out | Why |
|---|---|---|
| no clip | GigaSpeech 2 rows whose English was never voiced | nothing to train on |
| markup | Libriheavy rows with `[193]` page numbers, `_italic_` marks or asterisks | written text the reader never said |
| transcript | GigaSpeech 2 rows whose ASR disagrees with the transcript by over 10% CER | wrong text, wrong translation |
| long | rows whose longer clip is over 17 s | the plan's 15–17 s ceiling; long rows get near-zero delay |
| overlap | Libriheavy rows sharing a 6-word run with an earlier kept row of the same recording | the segments overlap |
| two speakers | viVoice and GigaSpeech 2 rows whose recording's two halves sound like different people | the TTS cloned one voice for both |
| voice | rows whose cloned voice doesn't match the recording | a stranger's voice |
| noisy target | EN→VI only: GigaSpeech 2 | YouTube and podcast audio as a target |
| narrow band | EN→VI only: PhoAudiobook | 16 kHz files, nothing above ~7.7 kHz |
| target band | the target clip under 10.5 kHz | a dull target teaches dull speech |
| target clarity | the target clip's HNR under 2 dB, or under 1 s of speech | noise, roughness, buzz |
| duplicate | a sentence the same speaker already said in a kept row | repeats and re-uploads |
| speaker | a reader's or channel's rows past its first 15 h | one voice should not dominate |

The target is what the model learns to speak: the real English recording (Common Voice, Libriheavy)
or the VoxCPM2 English clone (viVoice, PhoAudiobook, GigaSpeech 2) for VI→EN, and the real Vietnamese
recording or the VieNeu Vietnamese clone for EN→VI. Noisy or 16 kHz audio stays as a source, since
real microphones sound like that, as the plan asks.

### The audio measures

Every row that passes the text gates (7.7M) gets its two clips decoded the way the cache build
decodes them, then measured:

- **Bandwidth:** the highest frequency within 50 dB of the spectrum's peak, at Mimi's 24 kHz.
- **Clarity:** harmonics-to-noise ratio (HNR) of both clips.
- **Voice match:** WeSpeaker ResNet34 cosine between the recording and its clone, and between the
  recording's two halves (viVoice, GigaSpeech 2).

Thresholds were set from 300-row samples:

| Measure | Line | What it rests on |
|---|---|---|
| clone vs recording | 0.25 | a row against another row's clone scores 0.17 at the 95th percentile; VieNeu against its own recording 0.24 at the 1st |
| recording halves | 0.40 | halves of two different channels' clips 0.42 at the 95th; halves of one clip 0.49 at the 1st |
| target bandwidth | 10.5 kHz | the plan's line; Mimi codes up to 12 kHz |
| target HNR | 2 dB | Libriheavy's 5th percentile is 2.1; the models' own speech scores 4–7 dB |

UTMOS and DNSMOS, which the plan also names, were not run: another model over 7.7M rows, and HNR
plus bandwidth already catch noise, buzz and dullness.

## What the measures found

- **VieNeu's Vietnamese is often dull.** 43% of its clips for Common Voice and 26% for Libriheavy
  read under 10.5 kHz. You allowed dropping the 10.5 kHz line "if too little data"; I kept it,
  because the clips under it are audibly duller well below 10 kHz, not just missing the top. Level
  under the spectrum's peak at 6 and 8 kHz (Common Voice / Libriheavy):

  | VieNeu bandwidth | 6 kHz | 8 kHz |
  |---|---|---|
  | 10.5 kHz or more | −39 / −38 dB | −43 / −41 dB |
  | 9.5–10.5 kHz | −44 / −48 dB | −49 / −49 dB |
  | 8–9.5 kHz | −48 / −54 dB | −51 / −54 dB |
  | under 8 kHz | −50 / −58 dB | −62 / −65 dB |
  | real English | −34 / −35 dB | −37 / −35 dB |

  With the line, EN→VI keeps about two-thirds of the first two-way run's ~8,500 h.
- **VoxCPM2 copies its reference's band.** A third of its English clones of PhoAudiobook's 16 kHz
  recordings read under 10.5 kHz, against 4.3% of its clones of viVoice. So target band also leaves
  VI→EN rows out.
- **A quarter of viVoice's own recordings are narrow band** (25.7% under 10.5 kHz). They stay as
  VI→EN sources but leave EN→VI.
- **Noisy real targets:** 8.3% of Common Voice and 4.4% of Libriheavy recordings score under 2 dB
  HNR.
- **Voice and speakers are rarely the problem:** clones under 0.25 are 0.9% of Common Voice, 0.1%
  of Libriheavy and none of viVoice or PhoAudiobook. viVoice has 366 rows with two speakers
  (~1 h). GigaSpeech 2, the podcast and YouTube set, is still to be measured.

## Hours as of this writing

Measured: Common Voice, viVoice, a third of PhoAudiobook, ~40% of Libriheavy. GigaSpeech 2 is not
measured yet. A row not yet measured passes every audio gate, so the kept hours below will fall.

VI→EN:

| Gate | Common Voice | GigaSpeech 2 | Libriheavy | PhoAudiobook | viVoice | Total |
|---|---|---|---|---|---|---|
| all | 943 | 5,738 | 9,542 | 939 | 571 | 17,734 |
| no clip, markup, transcript | 0 | 556 | 402 | 0 | 0 | 958 |
| long | 2 | 101 | 1,713 | 69 | 12 | 1,897 |
| overlap | 0 | 0 | 613 | 0 | 0 | 613 |
| two speakers, voice | 8 | 0 | 2 | 0 | 1 | 12 |
| target band | 12 | 0 | 131 | 133 | 24 | 300 |
| target clarity | 74 | 0 | 125 | 2 | 1 | 201 |
| duplicate | 0 | 516 | 3 | 1 | 4 | 524 |
| speaker | 12 | 0 | 598 | 0 | 93 | 704 |
| **kept** | **835** | **4,565** | **5,956** | **735** | **435** | **12,526** |
| of which not yet measured | 0 | 4,565 | 3,463 | 467 | 0 | 8,495 |

EN→VI:

| Gate | Common Voice | GigaSpeech 2 | Libriheavy | PhoAudiobook | viVoice | Total |
|---|---|---|---|---|---|---|
| all | 943 | 5,738 | 9,542 | 939 | 571 | 17,734 |
| no clip, markup, transcript | 0 | 556 | 402 | 0 | 0 | 958 |
| long | 2 | 101 | 1,713 | 69 | 12 | 1,897 |
| overlap | 0 | 0 | 613 | 0 | 0 | 613 |
| two speakers, voice | 8 | 0 | 2 | 0 | 1 | 12 |
| noisy target, narrow band | 0 | 5,081 | 0 | 871 | 0 | 5,952 |
| target band | 401 | 0 | 754 | 0 | 139 | 1,295 |
| target clarity | 13 | 0 | 17 | 0 | 0 | 30 |
| duplicate | 0 | 0 | 2 | 0 | 4 | 6 |
| speaker | 0 | 0 | 481 | 0 | 76 | 558 |
| **kept** | **520** | **0** | **5,558** | **0** | **338** | **6,416** |
| of which not yet measured | 0 | 0 | 3,505 | 0 | 0 | 3,505 |

The estimates above extend each corpus's measured drop rate to its unmeasured rows:
- Libriheavy loses ~9% more in VI→EN and ~27% in EN→VI. Some of that comes back, because the
  15 h speaker cap then leaves out less.
- PhoAudiobook loses ~33% in VI→EN.
- GigaSpeech 2 is a guess: 5–15% in VI→EN.

## What of the plan this covers

This is the plan applied to data that already exists, without generating anything new:

- **§1 asymmetric gates:** done. Noisy, 16 kHz and narrow-band audio stays as source only; a
  target must be full band, clear and in its speaker's voice. GigaSpeech 2 and PhoAudiobook are
  VI→EN only.
- **§2 speaker caps and deduplication:** done within each corpus (15 h per reader or channel,
  repeated sentences).
- **§3:**
  - Length ceiling: done (17 s).
  - Multi-speaker check: done after the fact on viVoice and GigaSpeech 2, the corpora with
    channels.
- **§4 transcript cleaning:**
  - Page numbers, italic marks and asterisks: rows dropped.
  - GigaSpeech 2: CER ≤ 0.10.
  - The lowercased GigaSpeech 2 text no longer reaches an EN→VI target.
- **§6 voice-match and clarity gates on generated clips:** done after the fact.
- **§7 per-row metrics:** every measure is stored per row, so a line can move with one `gate` run
  (~1–2 min) and no re-measuring.

Left for the data still to be made: new corpora and the short-utterance slice (§2), cutting on
sentence boundaries (§3), dual-ASR and the music/SNR pre-filter (§4), MT quality estimation (§5),
reference selection and mixing TTS engines (§6), the wider noise bank and causal alignment (§7), and
UTMOS/DNSMOS.

## How it was built

Three steps, in `training/finetune/`:

1. **`curate.py read`** reads each row's text, lengths and ASR CER from the Hub. It fetches only
   the needed columns as byte ranges, about 231 KB of a 205 MB shard. ~40 min on the Mac.
2. **`curate_audio.py`** measures the audio. It decodes in a worker pool, runs the speaker model on
   the GPU, and resumes by row after a stop or a gate change.
3. **`curate.py gate`** applies the gates and writes `curation.parquet` with hours per gate (the
   tables above).

Where the measuring ran:

- **Box 62513802:** Libriheavy and GigaSpeech 2. It shares the box with the other session's
  gen-40k ingest, so it runs only 8 decode workers (~73 rows/s, ~3 CPUs). At 17 it had slowed their
  ingest by ~70%. It rises to 12 when their English ingest starts, as agreed with that session.
- **Mac (`nice -n 19`):** viVoice and PhoAudiobook, overnight.

Along the way:

- **A memory fix for the speaker model on the Mac's GPU (MPS).** MPS compiled a new graph for
  every batch shape, so the process grew to 9 GB and slowed from 37 to 106 s a shard. Rounding
  batch sizes to a power of two fixed it: ~40 s a shard, identical scores.
- **A faster HNR:** computing it in float32 made it 2.3× faster, within 4e-6 dB of the float64
  result.
- **Three review rounds** found and fixed these, among others:
  - A shard's whole download stayed in memory, 24 GB on the box.
  - The duplicate check read Vietnamese letters as punctuation.
  - The overlap check counted rows already dropped (33 h too many).
  - CER exactly at 0.10 was dropped through float rounding.
  - One undecodable clip stopped the pass.
  - GigaSpeech 2's shard "1" picked up shard "10"'s measures.

  The last round found nothing critical.

## Using it

```bash
python -m training.finetune.train ... --curation /Volumes/data/datasets/curation/curation.parquet
```

`grpo.py` and `grpo_profile.py` take the same flag. Validation rows are never curated, so scores
stay comparable with past runs.

## Still to do

1. The rest of the measuring:
   - PhoAudiobook on the Mac, ~09:25 UTC+7.
   - Libriheavy on the box, ~11:40 or earlier.
   - GigaSpeech 2 on the box, ~22:00–23:00 on 2026-11-29.
2. The final `gate` run, then the final hours here and in
   [the curation note](agent-memory/curation.md#results).
3. Upload `curation.parquet` to the Hub next to the caches.
4. Your test of PR #225.
