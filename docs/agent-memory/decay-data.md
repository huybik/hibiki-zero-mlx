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
   its new files take `<shard>.<n>.parquet`; 136–176 rows/s each, the embedding ~90% of the time.
3. `curate.py gate --measures` and `anneal` again with every measure, then `curate.py decay --unseen`:
   `curation_decay.parquet`, Tier 2 with the quota's rows of the two parts kept and its others `seen`.

## State
