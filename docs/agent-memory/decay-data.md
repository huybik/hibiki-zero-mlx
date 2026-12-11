# The decay's data

Read when touching `curate.py decay`, `curation_decay.parquet`, `modal_app.py`'s `measure` (the audio pass on
Modal), or a decay that starts before its epoch ends.
Back to [CONTEXT.md](../../CONTEXT.md) · [Why](#why) · [How](#how) · [State](#state)

## Why

The user (2026-12-11): "check what data haven't been trained in this run, we add short clips + tier 2 data to it,
and start decay now on it as the current run plateau", then "also do a curation scan if need to turn all remaining
data including short clips to teir 2 for the decay run". `upstream_40k_rep`'s 11-set mean had moved within ~0.7 of
41.2 since 81,000 ([cloud-sft](cloud-sft.md#runs)), so its decay starts from the 171,000 pair instead of 271,749,
on what Tier 2's gates keep of three parts, each row once:

- Tier 2 (`curation_anneal.parquet`, [curation](curation.md#tier-2)), the plan's decay data;
- the rows the epoch had not reached, which Tier 2's quotas alone would leave out;
- every recording under `ANNEAL_SHORT_S` (5 s) the same, trained or not ([short-turns](short-turns.md)).

Rows of the last two that the audio pass had not measured were measured first: Tier 2 keeps measured rows alone.

## How

1. The epoch's unseen rows: its plan rebuilt on the Mac from its `run_config.json` at its commit (`514d355`), from
   the manifests alone (`rows.load_rows`, `streams.StreamDataset`, `batches`), and checked against the run's plan
   digest (`streams.plan_digest`); the rows of its batches from 171,000 on, by direction. Script and output:
   `/Volumes/data/hibiki-zero-evals/mac/decay-now-2026-12-11/` (`plan_unseen.py`, `unseen_171000.parquet`). The
   digest matched (`5c25b14d`): 2,592,024 streams, 271,749 batches; unseen 3,092,396 EN→VI rows (8,058 h) and
   2,420,516 VI→EN (4,453 h), none a repeat row's.
2. The scan: of those rows and the short ones, real-in (the recording the source) and kept by the regated Tier 1,
   2,833,411 were unmeasured (yodas_en 1,634,607; yodas2 548,945, yodas 339,587, vietspeech 191,321, yodas_more
   118,951): `curation-scan.parquet`, Tier 1's rows cut to them, so `curate_audio.py` wants nothing else
   (those over Tier 2's CER it skips). `modal_app.py::measure` ran it on four L40S containers of 32 cores
   (`audio_pass`: yodas_en's even and odd shards apart, yodas2, the other three), on the Hub's `measures.tar`, so
   its new files take `<shard>.<n>.parquet`; 141–204 rows/s each, the embedding ~95% of the time. Their files were
   copied into `/Volumes/data/datasets/curation/measures/` (no name clashed) and the whole tree is the Hub's
   `curation/measures.tar`.
3. `curate.py gate --measures` and `anneal` again with every measure, then `curate.py decay --unseen`:
   `curation_decay.parquet`, Tier 2 with the quota's rows of the two parts kept and its others `seen`
   (`build.sh` beside `plan_unseen.py`, into `/Volumes/data/datasets/curation/decay-2026-12-11/`; `anneal` lists
   viVoice's synthetic parts with `.env`'s `HF_TOKEN_AN`). The table carries its own Tier 2: the measures moved
   `anneal`'s quota picks, so it is not the Hub's `curation_anneal.parquet` plus rows.

## State

- 2026-12-11, the scan (Modal app `ap-UteMJ318aOrBYHLkBGIwi5`, 08:06–09:11 +07): 1,980,217 rows measured, every
  row asked (yodas_en 1,104,419, yodas2 382,287, yodas 249,763, vietspeech 173,024, yodas_more 70,724); the other
  853,194 of the scope are over Tier 2's CER, which `curate_audio.py` skips.
- 2026-12-11, `curation_decay.parquet` (sha256 `53054057…`, the Hub's `curation/`): 12,534 recording h, VI→EN 5,691
  (YODAS three 2,088, giga 2,330, vietspeech 540, pho 488, vivoice 247) and EN→VI 6,843 (yodas_en 3,815 of which
  783 under 5 s, libriheavy 2,639, cv27 389), and the repeat rows' real targets; before the scan, 9,613 h. Of the
  unseen rows' recording hours, Tier 2's gates keep:

  | Direction | Unseen | Kept | Voice | Clarity | Over CER | Two speakers | Synthetic |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | VI→EN | 4,426 | 3,367 | 92 | 396 | 524 | 22 | 26 |
  | EN→VI | 8,030 | 5,272 | 1,347 | 433 | 845 | 132 | 0 |

  The CER column reads `unmeasured` in the table: that gate comes first, and the audio pass skips those rows.
- 2026-12-11, its rows as `train.py` loads them (manifests only, `decay_rows.py` beside `build.sh`): 6,682,451, 13,057
  source h: EN→VI 2,817,946 (6,836 h) and 146,444 repeat (342 h), VI→EN 3,621,744 (5,599 h) and 96,317 repeat
  (280 h); 2.8x the Tier 2 decay's 2,396,009. One pass is ~100,000–117,000 updates (the epoch's updates an hour,
  and its 57 rows an update), ~11–12 h at 0.37 s.
- 2026-12-11: the epoch stopped at 171,000 ([cloud-sft](cloud-sft.md#runs)). The decay's start, scored as it
  validates (`modal_app.py::score`, seed 55; raw: `/Volumes/data/hibiki-zero-evals/modal-essentials-171000-2026-12-11/`):

  | Set | chrF | BLEU | End offset | Empty | Speaker sim / HNR |
  |---|---:|---:|---:|---:|---|
  | `fleurs-vi/dev` | 41.96 | 12.11 | 4.2 s | 0 / 361 | 0.49 / 7.7 dB |
  | `fleurs-en/dev` | 43.94 | 24.41 | 3.3 s | 0 / 392 | 0.30 / 8.1 dB |
  | `giga-heldout/short` | 62.59 | 38.55 | 3.1 s | 1 / 400 | 0.46 / 7.1 dB |
  | `yodas-en/short` | 40.00 | 23.30 | 4.2 s | 7 / 400 | 0.25 / 8.0 dB |
  | `fleurs-vi/dev/repeat` | 65.21 | 51.28 | 6.8 s | 0 / 119 | 0.62 / 7.2 dB |
  | `fleurs-en/dev/repeat` | 65.22 | 41.30 | 4.7 s | 0 / 119 | 0.51 / 6.5 dB |

  Its run's own 171,000 validation (seed 54, every row of the repeat sets): FLEURS 42.09 / 43.45, repeat 67.69 /
  64.58. The teacher-forced loss on 64 batches is the decay's own from its first validation: none at its start.
