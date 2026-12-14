# Vietnamese speech corpora

Read when choosing a Vietnamese speech corpus, checking its licence, or reading its files (layout,
labels, order, transcripts).
Back to [CONTEXT.md](../../CONTEXT.md) · [Corpora](#corpora) · [Corpus samples](#corpus-samples) ·
[YODAS layout and sample](#yodas-layout-and-sample) · [YODAS3](#yodas3). What the tranche takes from
them, and how, is in [real-vi-tranche](real-vi-tranche.md); the code reads each at the commit named here
(`SOURCES` in `training/core/data/repo.py`).

## Corpora

| Corpus | Hours | Content | Licence | Use |
|---|---:|---|---|---|
| YODAS2 vi, [`espnet/yodas2`](https://huggingface.co/datasets/espnet/yodas2)@`631fc44` (2.1 TB) | 14.7k (69k whole videos) | YouTube, mixed genres, 24 kHz, no speaker or dialect labels. Captions: ~0.78k h made by uploaders, ~9.2k h YouTube ASR; noisy, often unpunctuated, language labels unreliable | CC BY 3.0, per uploader | pool |
| Cleaned YODAS2, [`espnet/yodas_owsmv4`](https://huggingface.co/datasets/espnet/yodas_owsmv4)@`3bc62fd` | 4,644 vie | Segments of up to 30 s, re-aligned, wrong-language segments dropped; ids give the video and start/end in ms, so consecutive segments can be joined | CC BY 3.0 | first ~700 h |
| YODAS3 vi, [`espnet/yodas3.1`](https://huggingface.co/datasets/espnet/yodas3.1)@`3247e8c` (670 GB; `espnet/yodas3` redirects) | 12.6k (44k videos, none in v1/v2) | 94% of videos with YouTube ASR captions timed word by word; whole videos ([layout](#yodas3)) | CC BY 3.0 (the audio; the repo's metadata CC BY 4.0) | the YODAS pilot ([tranche-yodas](tranche-yodas.md)), then the scale-up pool |
| Common Voice 27 vi (Mozilla Data Collective) | 23 (7.8 validated), 419 speakers | Read prompts | CC0 | speakers |
| FOSD, `doof-ferb/fpt_fosd`@`e6ff950` ([source](https://data.mendeley.com/datasets/k9sxg2twv4/4)) | 30 (the mirror's "100h" is wrong) | FPT 2018, sentences without punctuation | CC BY 4.0 | read speech |
| [PhoAudiobook](https://huggingface.co/datasets/thivux/phoaudiobook)@`f19f241` (VinAI, gated) | 941 (+554 augmented), 710 speakers | Audiobooks: book text, long continuous reading | Research or education only | first tranche |
| [viVoice](https://huggingface.co/datasets/capleaf/viVoice)@`693e988` (gated) | 1,017, 186 channels | Clean YouTube speech | CC BY-NC-SA 4.0 | first tranche, 5–22.4 s clips |
| [Bud500](https://huggingface.co/datasets/linhtran92/viet_bud500)@`4b30571` (gated) | 500 | Mixed domains | CC BY-NC-SA 4.0 | not used ([samples](#corpus-samples)) |
| [GigaSpeech 2 vi](https://huggingface.co/datasets/speechcolab/gigaspeech2)@`8dc0d0e` (gated) | 6,039 refined | YouTube and podcasts, iteratively refined transcripts | Non-commercial research and education (access terms) | ~300 h first, then the scale-up pool |
| [VIVOS](https://huggingface.co/datasets/AILAB-VNUHCM/vivos) | 15 | Read sentences | CC BY-NC-SA 4.0 | read speech |
| VLSP2020 100h, LSVSC 100h (dialect-tagged) | 200 | Spontaneous, dialects | Only mirrors claim CC BY; primary terms unknown | after checking their terms allow research use |
| [VietSpeech](https://huggingface.co/datasets/NhutP/VietSpeech) (MMLab-UIT, gated, auto-approved) | 1,100, 1.03M rows | "Social resources": shuffled single sentences without video, speaker or order; some read like audiobooks; 16 kHz; p10/p50/p90 2.4/3.7/6.5 s, 45% of the hours in 5–16 s; lower case, no punctuation | Apache-2.0 on its authors' repo; the audio's origin unstated | `vietspeech` (2026-11-30, [data-40k](data-40k.md#sources)): each row its own doc, heard by the ASR for punctuation and agreement; a vi-en source only (16 kHz) |
| [ViMD](https://huggingface.co/datasets/nguyendv02/ViMD_Dataset) (102 h, 63 provinces); LEMAS vi | | | CC BY-NC-ND (no derivatives); LEMAS repackages GigaSpeech 2 and YODAS | not used |

- Emilia and Emilia-YODAS have no Vietnamese. Babel Vietnamese
  ([LDC2017S01](https://catalog.ldc.upenn.edu/LDC2017S01), 201 h of 8 kHz phone calls, four
  dialect regions) can be bought.
- Never train on the evaluation sets ([sft-evaluation](sft-evaluation.md#evaluation-sets)):
  - VietMed's labelled set is MultiMed-ST Vietnamese (the same 9,122 utterances and 3,437-row
    test set): `leduckhai/VietMed`, `doof-ferb/VietMed_labeled`, `leduckhai/MultiMed`, and the
    `vietmed_labeled` config of `nhatminh/vi-asr-relabel`. VietMed's unlabelled 2.2k h comes from
    the same TV channels.
  - FLEURS vi is inside `nvidia/Granary-v2` (its vi), the `fleurs_vi` config of
    `nhatminh/vi-asr-relabel` and `FluidInference/fleurs-full`.
  - YODAS may hold the same videos: drop every row whose transcript shares long n-grams with
    FLEURS vi or MultiMed-ST vi.

## Corpus samples

Measured 2026-11-04 on the box from one train shard each. The user accepted the four gated
corpora's terms for `huybik` that day.

- PhoAudiobook: parquet (`audio` as 16-bit PCM WAV at 16 kHz, though named float32, `text`,
  `speaker`), 803 train shards of 67–499 MB, 1,042,919 rows. From the names in every shard:
  - Shards 0–222 and the first 360 rows of 223 are the 290,037 original chunks
    (`chunk-<start>-<end>_trimmed_norm_float32.wav`, 947 h by their names, 10–20 s, p50 11.4 s).
    The rest, through shard 802, are the 752,882 "augmented short audio" clips (its card; 554 h,
    at most 10 s, cut inside the originals' spans), which the tranche left out.
  - Each reader's chunks come as runs in rising time, one per reading, which carries no book id:
    17,030 runs of ~17 chunks, 213 of them crossing a shard boundary. The chunks sample a reading
    rather than cover it: the gap to the previous chunk is 63 s at p50 and 401 s at p90, and only
    15% of seams are within 1 s.
  - The names' times predate trimming: decoded audio differs from end − start by +0.09 s at p50,
    and 1,143 of 197,808 clips are over 1.5 s shorter (the worst 9.1 s; viVoice's differ by −0.38
    to +0.52 s), so seams come from alignment, not from the names.
  - Some readers are platforms (`Voiz`, `Fonos.vn`, `HTV`, `VOH`, `TV5050`) rather than one
    voice, and `Voiz` may be viVoice's `@VoizFM`: check for shared audio before using both.
  - Text is lower case with sentence punctuation, and chunks start and end mid-sentence.
- viVoice: parquet (`channel`, `text`, `audio` as 24 kHz WAV), 354 shards of ~480 MB.
  - Rows are shuffled across channels (169 in one shard) and carry no video id, so neighbours
    cannot be rejoined.
  - Clips are single sentences, cased and punctuated, mostly short (p5/p50/p95 1.0/3.3/9.8 s):
    55% of the hours, ~560 h of the corpus, are in 5–22.4 s clips.
- Bud500: 1.6–3.7 s fragments cut mid-phrase (1% of the hours in 5–22.4 s), lower case without
  punctuation, with no speaker or order. It cannot give rows of whole sentences, so it is dropped
  and GigaSpeech 2 takes its place.
- GigaSpeech 2 vi: `data/vi/train/N.tar.gz` (16 kHz WAV per segment, ~3.2 GB each; 828 GB for
  the three languages) and `train_refined.tsv` (5.0M segments, upper case, no punctuation).
  - Ids `<archive>-<recording>-<segment>` keep each recording's order, with gaps where refinement
    dropped segments: 120k recordings, with 15 segments at p50 and 117 at p90.
  - Its transcripts need the ASR's punctuation, and agreement between the two is a filter.
- FOSD: 48 kHz MP3, lower case without punctuation, p50 2.9 s (38% of the hours in 5–22.4 s).
  VIVOS: upper-case prompts, 46 train speakers, in one tar.

## YODAS layout and sample

Measured 2026-11-04 from the index files and one yodas2 shard (the sample is on the Mac under
`/Volumes/data/datasets/yodas_sample/`, with 20 cut clips in `cuts_owsmv4_on_yodas2/`):

- owsmv4 keeps Kaldi files for all 75 languages together under `dump/raw/yodas0.10/` (vie
  4,644 h, the cleaned subset) and `yodas0.00/` (vie 7,751 h, unfiltered): `text` (12.3 GB),
  `wav.scp`, `utt2spk`. Ids are `<YouTube id>_<start ms>_<end ms>_vie_asr`. Its audio is 16 kHz
  FLAC inside 500 `data_wav.ark` files of 36.8 GB, readable by HTTP range per segment.
- yodas2 vi is `data/{vi000,vi100,vi101}/audio/NNNNNNNN.tar.gz`: 1,437 shards of ~1.48 GB, each
  ~10 h of whole-video 24 kHz WAV, readable only whole. All 38,596 owsmv4 vie videos are yodas2
  videos, and owsmv4's segment times match the yodas2 audio within 0.4 ms. 4,324 of owsmv4's
  hours come from YouTube ASR captions (vi100/101), 320 from uploaders' (vi000).
- yodas3 vi: 80 WebDataset tars ([YODAS3](#yodas3)).

| owsmv4 vie | 0.10 | 0.00 |
|---|---:|---:|
| Segments / videos | 620,326 / 38,596 | 1,033,917 / 48,784 |
| Segment length p5 / p50 / p95 | 18.5 / 28.2 / 29.8 s | 18.0 / 28.3 / 29.9 s |
| Minutes per video p50 / p90 | 3.9 / 16.6 | 5.5 / 22.1 |
| Hours under a 20-minute cap per video | 3,825 | 5,914 |
| Gaps between a video's segments: 0 / ≤ 2 s / > 10 s | 49% / 65% / 29% | 69% / 88% / 5% |
| Contiguous hours in runs of 2–10 min / ≥ 10 min (gaps ≤ 2 s joined) | 1,684 / 227 | 3,305 / 2,947 |

- The segments are 25–30 s windows, not sentences: only 7.6% last 5–22.4 s, and their edges
  fall inside speech, often mid-phrase.
- The text is YouTube ASR: of 200 random segments 8 have any punctuation, casing is random,
  misrecognitions are common, and the median pace is 2.8 syllables/s (p5 1.2: some are not
  speech). Re-transcription is required.
- Of 20 clips, 5 clip at full scale and 6 have nothing above 8 kHz (upsampled sources).
- ~700 h costs ~185 GB of yodas2 shards (the best 125, 0.33 GB per kept hour in vi100/101,
  2.15 in vi000), streamed and cut on the box, or ~43 GB of 16 kHz FLAC by range reads from the
  owsmv4 arks.

## YODAS3

Measured 2026-11-25 on the RTX 5090 box from all 80 metadata parquets (1.1 GB) and the head of tar
0000. `espnet/yodas3` now redirects to `espnet/yodas3.1` (its commit `81d802f` is gone; read at
`3247e8c`, modified 2026-11-19).

- `data/vi/audio/NNNN.tar` (0000–0079, 670 GB; 0079 holds one video) hold `<video>.json` then
  `<video>.webm` (Opus, mostly 48 kHz stereo) per video, sorted by the scrambled 32-hex id, so a tar
  streams video by video. The json is the metadata row with `transcript` as a list of cues
  `{start, duration, text, words: [{t, w}]}` in ms (`t` from the cue's start); the parquets under
  `data/vi/metadata/` hold the same rows with `transcript` as a JSON string.
- 44,007 videos, 12,564 h; 41,285 (12,249 h) have word times; 94 have no transcript. Videos are
  short: 0.5 / 3.9 / 40 minutes at p10 / p50 / p90.
- The captions are YouTube ASR: lower case or random case, 54% of videos with any punctuation,
  cue `duration` a display time (cues overlap) while the word times run in order. Words cover
  9,504 h of speech (runs with word starts ≤ 2 s apart); 4,364 h under a 20-minute cap a video,
  ~57 h a tar (48–65 at p10–p90).
- Tags as words or whole cues: `[âm nhạc]` (music, 43,703), `[ __ ]` (censored, 9,475),
  `[tiếng cười]`, `[ca hát]` (singing), `[vỗ tay]`…
- Pace over a video's words: 1.5 / 3.4 / 4.7 syllables/s at p5 / p50 / p95 (p5: music, sparse speech).
- Bandwidth (`estimated_bandwidth_hz`, hours of speech): 44.1 kHz 5,885, 32 kHz 2,536, 22.05 kHz
  686, 24 kHz 189, 16 kHz 112.
- Locale: 21,974 videos `vi`, 5,279 none, the rest other locales with Vietnamese captions (Khmer
  1,010).
- `translation_en` holds YouTube's own English captions, not used: the tranche translates
  Qwen3-ASR's transcript ([tranche-translate](tranche-translate.md)).
