# The 3B from upstream on the curated data

Read when launching, watching or judging the two-way 3B trained from upstream's weights on the curated data
(`restart.sh upstream-*`), or bringing up a box for it.
Back to [CONTEXT.md](../../CONTEXT.md) · [Decision](#decision) · [Data](#data) · [Speed](#speed) · [Box](#box) ·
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
- No rate probe (user, 2026-12-05: "dont invest too much in the prob for learning rate, we already do a tons on
  that. we can use the time to heavy optimize training speed on h100"), though the plan's Step 1 asks one. What is
  known: from upstream on streams, 1e-6 trained stably but slowly (runs 1 and 2); an older recipe from upstream
  trained at 3e-5 and collapsed into silence at 5e-5; from an already tuned model 1e-5 and 3e-6 knocked FLEURS back
  before recovering ([real-vi-tranche](real-vi-tranche.md#sft-results)). The download's wait goes to the H100's
  speed instead ([Speed](#speed)).
- The order: the warmup-stable-decay run's stable phase (`--schedule constant`), then its decay branches
  ([sft-training](sft-training.md#schedules-and-averaging)).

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

## Speed

The H100's own path, apart from the 5090's (user, 2026-12-05: "we should separate code path for h100 and 5090 dont
mix them"): the H100 trains fp32 masters with fused AdamW under bf16 autocast; `--bf16-adamw`, `--fp8` and
`--park-states` are the 5090's ([sft-speed-5090](sft-speed-5090.md)) and stay off it. The baseline and what was
tried are in [sft-speed](sft-speed.md#measurements).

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
  (the weights first) and packed each folder as it landed (`packs --drop-shards`). Uploads not yet measured.
- The image (`vastai/vllm`) serves Qwen3.5-9B: `supervisorctl stop vllm model-ui ray` leaves `vllm serve` and its
  `VLLM::EngineCore` running (PPID 1, 18.7 GB of the GPU): kill both by PID. Their entries are dropped from
  `/etc/portal.yaml` (the original in `portal.yaml.orig`).
- The image's files sit in read-only lower layers: deleting them frees none of the 350 GiB.

## State

- 2026-12-05 07:40 UTC+7: bring-up (`h100.sh setup`, the fetch, the packer) from a clone of `main`, logs in
  `/workspace/logs/`.
