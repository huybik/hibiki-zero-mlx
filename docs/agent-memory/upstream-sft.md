# The 3B from upstream on the curated data

Read when launching, watching or judging the two-way 3B trained from upstream's weights on the curated data
(`restart.sh upstream-*`), or bringing up a box for it.
Back to [CONTEXT.md](../../CONTEXT.md) · [Decision](#decision) · [Data](#data) · [Probe](#probe) · [Box](#box) ·
[State](#state)

## Decision

- The user (2026-12-05): "help me train new model on our cleaned data on the rented h100 box", by
  [docs/upstream_3b_plan/](../upstream_3b_plan/README.md): a clean start from `kyutai/hibiki-zero-3b-pytorch-bf16`
  on the Vietnamese tokenizer swap ([vi-tokenizer](vi-tokenizer.md#starting-a-checkpoint)), not from
  `twoway_final` ([teacher-next](teacher-next.md) planned that).
- The cleaned data is the [curation](curation.md) of the current caches (`curation.parquet`): VI→EN 12,096 h,
  EN→VI 7,843 h. The 40k run's new rows are translated but not yet voiced or cached ([data-40k](data-40k.md#state)).
- Real speech in, voiced speech out (user, 2026-12-05: "should it be real vi->tts en for vi-en, real en -> tts vi for
  en-vi, not vice versa?"): the model always hears people, as in use; its speech is its own clone either way. The
  plan's rule at its limit (it allowed TTS sources up to 15%): the shipped run heard voice-cloned English in ~80% of
  EN->VI and wrote English for quiet English clips; round 4e lost real Vietnamese as TTS Vietnamese grew
  ([two-way](two-way.md#wrong-language), [real-vi-tranche](real-vi-tranche.md#sft-results)).
- The plan's order: the cold-start rate probe first (its Step 1), then the warmup-stable-decay run's stable phase
  (`--schedule constant`), then its decay branches ([sft-training](sft-training.md#schedules-and-averaging)). The
  probe stays (user asked, 2026-12-05): no rate was ever compared from upstream on streams (runs 1 and 2 took 1e-6;
  the rate test's 1e-6/3e-6/1e-5 ran from run 2, already tuned, [real-vi-tranche](real-vi-tranche.md#sft-results);
  an older recipe collapsed into silence at 5e-5), and on box 64159564 it runs while the full data still downloads.

## Data

Every folder a direction trains, with `--curation data/curation/curation.parquet`, `--room-share 0.5`: real speech
in, so 12,737 h, ~200,000 updates a pass (~16.5 h with validation):

| Direction | Folder (`--cache-dir`) | Source → target | Kept by the curation |
|---|---|---|---:|
| VI→EN | the tranche's `giga`, `pho`, `vivoice` (`/workspace/tranche/repo/cache/`) | real VI → VoxCPM2 EN | 3,863 + 912 + 459 h |
| EN→VI | `data/cache/en-vi/en-vi-grounded-v2-noisy/train` | real EN (Libriheavy 6,597, Common Voice 906) → VieNeu VI | 7,503 h |

- Not trained, read only for their text, which times the other direction's sources (`start_floor`; a row without
  its pair is left out), so in `--pair-cache-dir`: `data/cache/en-vi-grounded-v2-noisy/train` (VieNeu VI → real EN,
  6,862 h the curation keeps) and the tranche's `en-vi/vivoice-noisy` (VoxCPM2 EN → real VI, 341 h), `en-vi/giga`
  and `en-vi/pho` (the curation trains neither: noisy and 16 kHz targets).
- A pair's pack is read only for its text (`rows.load_rows` maps `codes.bin` for trained shards alone), so on a box
  short of disk a pair folder's packs can lose `codes.bin`: they then load only as pairs, and a run training them
  fails on the missing file. Box 64159564 drops it for `en-vi/giga` and `en-vi/pho` (~48 GB), which no curation
  trains, and keeps it for the two folders above, which a share of TTS sources would need back.
- 12,737 h splits 41/59 VI→EN/EN→VI; the plan aims at 45–55%. The 40k run's rows add the same kinds both ways
  (real VI → TTS EN, real EN → TTS VI; [data-40k](data-40k.md#state)), to which the stable phase can continue.

## Probe

`restart.sh upstream-probe-a|b|c`: peaks 2.25e-6, 5e-6 and 1e-5 at 4,608 frames, each 5% warmup then cosine to 0 over
8,000 updates, seed 53, validated at 4,000 and 8,000 on the two-way runs' 11 sets (FLEURS dev both ways select).
- Its data is the full run's mix but for GigaSpeech 2 (85 GB both ways, ~1.7 h of box 64159564's line): VI→EN
  the tranche's PhoAudiobook and viVoice (1,371 h), EN→VI round 4e's first 200 `en_speech` shards
  (`box/en_speech_sub.txt`, ~820 h), each timed by its other direction, the shards hard-linked into
  `data/cache/probe/`. Delete that folder after the probe: its packs are its own.
- Judged as the plan's Step 1 says: finite gradients and no silence, both directions' teacher-forced losses and
  FLEURS dev chrF at 8,000, swapped Vietnamese pieces gone from English, FLEURS-vi dev's quietest quartile.

## Box

Vast 64159564 (rented by the user 2026-12-05): an H100 SXM 80 GB at 700 W, Washington US, $1.83/h with its 350 GiB
disk, a 26.88-CPU quota, 684 GiB of RAM (cgroup), driver 610.57.04. **Its lease ends 2026-12-07 23:00 UTC+7.**
- Its line is a cable ISP's (Charter, 66.189.182.26), not a datacenter's: ~9.3 MB/s down in all however many
  connections (8 or 32 alike), one connection 2–4 MB/s from the Hub, CloudFront or OVH and under 1 from Hetzner,
  openslr or Cloudflare with the line idle (2026-12-05). Not the MTU: a smaller `TCP_MAXSEG` changed nothing
  consistently; the container cannot change routes or sysctls (no NET_ADMIN; reno and cubic only).
- So Xet, which this repo's fetches turn off on fast lines: its compressed chunks carry the int32 code shards in 0.71
  of their bytes, 13.6 MB/s of files on the 9.3 MB/s line against ~9 over plain HTTP (`HF_XET_CHUNK_CACHE_SIZE_BYTES=0`
  keeps its cache off the disk). The ~263 GB of caches take ~5.3 h. The bring-up fetched in the order the jobs need
  (the probe's folders first) and packed each folder as it landed (`packs --drop-shards`). Uploads not yet measured.
- The image (`vastai/vllm`) serves Qwen3.5-9B: `supervisorctl stop vllm model-ui ray` leaves `vllm serve` and its
  `VLLM::EngineCore` running (PPID 1, 18.7 GB of the GPU): kill both by PID. Their entries are dropped from
  `/etc/portal.yaml` (the original in `portal.yaml.orig`).
- The image's files sit in read-only lower layers: deleting them frees none of the 350 GiB.

## State

- 2026-12-05 07:40 UTC+7: bring-up (`h100.sh setup`, the fetch, the packer) from a clone of `main`, logs in
  `/workspace/logs/`.
