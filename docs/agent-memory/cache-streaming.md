# Cache streaming: manifests and fetched codes

Read when touching `training/finetune/{manifest,fetch}.py`, `rows.Codes`, `streams.plan_blocks`, a run's
`--cache-dir`/`--pair-cache-dir`/`--repeat-cache-dir`/`--val-cache-dir`, or a box's disk during a run.
Back to [CONTEXT.md](../../CONTEXT.md) · [Manifests](#manifests) · [Blocks](#blocks) ·
[The fetcher](#the-fetcher) · [Building manifests](#building-manifests)

A run never waits for its caches to download (user, 2026-12-09: "refactor all of our steps to streaming or so so we
dont need to wait full data download on any box we rent from now on"). It names each cache as a Hub folder, plans every
row from the folders' manifests, and a child process fetches the shards' codes in the plan's order while it trains.

```text
Hub folder hf://datasets/<owner>/<repo>/<path>/
  shard_*.pt  manifest.parquet
      │            │ load_rows: listed, checked against the shards (SHA-256, size), planned
      │            ▼
      │      plan: rows → streams → batches, a block of shards at a time
      ▼            │ Fetcher.reach(block)
  fetch.py ──► data/hub/<owner>/<repo>/<path>/.codes/<stem>.<sha16>.bin ──► rows.Codes ──► streams
```

## Manifests

- `manifest.parquet` beside a folder's shards (`manifest.py`): a row per cache row, shard by shard in name order (id,
  doc, seq, frames, source/target/delay frames, `ocr`, and the text track's tokens: every entry not PAD, the EOS
  included, as frame and id lists), and in its schema metadata the version, layout and each shard's name, SHA-256,
  size, rows, frames, direction, tokenizer and `capacity` ids (the rows its build rejected for the frame grids).
- About 108 bytes a row, ~0.6% of a folder's bytes (80 KB for a 13.1 MB viVoice shard; the EN→VI validation
  cache's 9,260 rows 1.0 MB).
- `manifest.load` lists the folder on the Hub at a commit (each shard's LFS SHA-256 and size) and refuses a
  manifest that lists other shards, so a shard added, changed or deleted never goes unnoticed; the run fetches
  every shard at that commit. A local copy under `data/hub/` is used while it matches. A folder, repository or
  commit that is not there fails at once (no retries).
- SFT and GRPO list every folder at the commits they started at (`run_config.json`'s `revisions`, one per
  repository; `checkpoints.run_revisions`), so a resume plans and fetches the same shards whatever was pushed
  since. A new run on a folder whose build is still pushing shards is refused until the build pushes its manifest.
- `MANIFEST_VERSION` (1) changes when what a manifest holds does: `OCR_MARK`, the capacity reasons
  (`cache.timing.CAPACITY_REASONS`, their wording included) or the columns. Every folder is then built again: a
  manifest or saved entry of another version is not reused, and a run refuses one.
- Pair-only folders (`--pair-cache-dir`, read for their text alone) never fetch codes: their manifests hold all a
  run reads of them.

## Blocks

- `streams.plan_blocks` puts each folder's shards in a seeded order, interleaves the folders by their rows' hours so
  every block mixes them, and cuts blocks at `BLOCK_BYTES` (8 GB) of codes. Streams are planned and batches
  shuffled within each block (`block_seed(seed, b) = seed + (b << 32)`: a one-block plan, validation's, equals
  the plan before blocks); epochs replay the blocks in order.
- A run waits for nothing but its first block (~8 GB) and each later one only if the fetcher fell behind: SFT reads
  ~2.5 MB/s of codes on the H100 (~1.1 on a 5090), one Hub connection 17–27 MB/s and 8 at once 110–150 MB/s
  ([tranche-box](tranche-box.md#fetching-from-the-hub)).
- A stream's document and a batch's shuffle stay within a block: an 8 GB block holds ~1,350 h of rows (a frame's
  33 codes are 132 bytes, 5.9 MB an hour), far more than either draws from; a document split across blocks
  trains as two.
- GRPO fetches only the blocks its updates' streams come from (~64k of ~1.39M streams, the first blocks of its
  order); `grpo_profile.py` those of the streams it profiles.
- `plan` (the SHA-256 of the shards, blocks, streams and batch order, `streams.plan_digest`) is a resume key of SFT
  and GRPO: a resume on another plan is refused.
- Repeat rows are drawn across every shard of a repeat folder (`rows.repeat_rows`, ids in CRC-32 order), so a
  run fetches nearly all of a repeat folder's codes for its ~5% of rows: the upstream run's
  `en-vi-grounded-v2-noisy/train` adds ~78 GB to what it fetches, spread over its blocks.

## The fetcher

- `fetch.py` runs as a child process of the trainer (its own process group, ended with it), downloads 8 shards at
  a time in plan order from the run's position (a resume's included), checks each against its manifest's SHA-256,
  writes its codes (every row's [33, T] int32 back to back) to `.codes/<stem>.<sha16>.bin` (fsynced, renamed
  whole; a file of another size is fetched again) and drops the shard. `fetch_position` holds a protected `(low, high)`
  block range (`wait_block`/`advance` for DataLoader prefetching in `train.py`, `reach_blocks` for multi-block GRPO
  windows), so blocks still being read by workers are never evicted; `Fetcher` logs each wait (`[fetch] waited ...
  for block N`) and each block's arrival with its MB/s.
- Validation's shards are pinned: fetched first and never deleted during the run; validation waits for them
  (`wait_pinned`). `validate.py` fetches its caches the same way before scoring.
- Disk: the fetcher keeps free what the run has yet to write (`HIBIKI_RUN_DISK_GIB`, the run's whole need, which
  `h100.sh` exports, less what its directory holds, each inode once; at least 20 GiB) by deleting codes, those needed furthest ahead first: another plan's, then this plan's
  latest, never the run's block or the one before it (its last batches may still be assembling, so it is kept but
  not fetched again). Each fetcher records what it so protects, the next block too, in
  `data/hub/.fetchers/<pid>.json`, and no other running fetcher on the box deletes those (`validate.py` pins its
  caches until it ends). A fetcher holds `flock` on its `<pid>.lock` for its life, which tells a running one
  from a stopped one whose PID came round again. Codes left on disk serve later
  epochs and runs; `h100.sh`'s preflight counts them as free and wants room for three blocks (24 GB) beyond the
  run's need. A block that cannot fit beside the run's need stops the run with the shard named.
- Phase 1+2 of the plan train ~580 GB of codes ([upstream-sft](upstream-sft.md)), more than a 350 GB box holds:
  their second epoch fetches again what the first evicted.
- Codes are named by their shard's SHA-256, so a changed shard never reads old codes.

## Building manifests

- `python -m training.finetune.manifest build [--push] FOLDER...` reads each shard of the folder from the Hub once
  (8 at a time; a shard the folder's current manifest holds at the same SHA-256 is skipped) and with `--push`
  commits the manifest (anquachdev's repositories with `HF_TOKEN_AN`, huybik's with the default token).
- The tranche cache build (`tranche/cache.py`) needs no such pass: `repo.Pushes` keeps each shard's manifest rows
  in `<root>/cache/<key>/.manifest/<stem>.parquet` before it drops the pushed shard, and the build ends by building
  the manifest of every folder it pushed to from them (a shard without one, built on another box, is downloaded).
- Folders built before manifests existed need the pass once: on the Mac's ~7–15 MB/s line the ~650 GB of the
  20k and 40k caches would take 12+ h, so run it on a box.
- A run refuses a folder without a manifest, or with a stale one, naming the build command.
