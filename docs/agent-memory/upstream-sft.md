# The 3B from upstream on the curated data

Read when launching, watching or judging the two-way 3B trained from upstream's weights on the curated data
(`restart.sh upstream-*`), or bringing up a box for it.
Back to [CONTEXT.md](../../CONTEXT.md) · [Decision](#decision) · [Data](#data) · [Direction](#direction) ·
[Speed](#speed) · [Box](#box) · [State](#state)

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
- The direction is a toggle the user sets, not a guess from the voice ([Direction](#direction)), though the plan
  kept it for after a first run.

## Data

Every folder a direction trains, with `--curation data/curation/curation.parquet`, `--room-share 0.5`: real speech
in, so 12,737 h, and ~600 h of repeat rows ([Direction](#direction)): ~104,000 updates of 8,192 frames a pass
(~59,500 stream frames a source hour, ~7,640 a batch), ~11.6 h at 19,062 frames/s and ~1.2 h of validation:

| Direction | Folder (`--cache-dir`) | Source → target | Kept by the curation |
|---|---|---|---:|
| VI→EN | the tranche's `giga`, `pho`, `vivoice` (`/workspace/tranche/repo/cache/`) | real VI → VoxCPM2 EN | 3,863 + 912 + 459 h |
| EN→VI | `data/cache/en-vi/en-vi-grounded-v2-noisy/train` | real EN (Libriheavy 6,597, Common Voice 906) → VieNeu VI | 7,503 h |

- Not trained, read only for their text, which times the other direction's sources (`start_floor`; a row without
  its pair is left out), so in `--pair-cache-dir`: `data/cache/en-vi-grounded-v2-noisy/train` (VieNeu VI → real EN,
  6,862 h the curation keeps) and the tranche's `en-vi/vivoice-noisy` (VoxCPM2 EN → real VI, 341 h), `en-vi/giga`
  and `en-vi/pho` (the curation trains neither: noisy and 16 kHz targets).
- A pair's pack is read only for its text (`rows.load_rows` maps `codes.bin` for trained and repeat shards alone),
  so on a box short of disk a pair folder's packs can lose `codes.bin`: they then load only as pairs, and a run
  training them or drawing repeat rows from them fails on the missing file. Box 64159564 dropped it for
  `en-vi/giga` (44.5 GB), whose targets the curation calls noisy; `en-vi/pho` kept it (packed before the rule), and
  the two folders above keep it for their repeat rows ([Direction](#direction)).
- 12,737 h splits 41/59 VI→EN/EN→VI; the plan aims at 45–55%. The 40k run's rows add the same kinds both ways
  (real VI → TTS EN, real EN → TTS VI; [data-40k](data-40k.md#state)), to which the stable phase can continue.

## Direction

The user (2026-12-05): "also we should train for explicit en-vi or vi-en toggle not auto detect anymore." The
plan had kept the toggle for after a first run
([03_grpo_and_eval](../upstream_3b_plan/03_grpo_and_eval.md#4-explicit-direction-toggle)).
Of repeat rows (the other direction's speech said back) or silent ones (stay quiet on it), repeat at ~5% (user:
"go with your recommend"): the output speaks the toggled language either way, and silence could teach the model to
go quiet on accented speech it misjudges.
- The model: `training.finetune.direction` adds moshi's `lut` table `direction` (`vi-en`, `en-vi`; 16 wide, its
  projection to 2,048 at zero) summed into every frame's input, as closed PR #125 did:
  `weights/upstream_3b_vi6k_direction/` (config.json + model.safetensors, `--config-path` and `--model-weight`).
  At zero it scores as its parent exactly (9.73235 on a validation batch under either entry), and the gradient
  reaches the projection. The table trains at `--condition-lr` 1e-4, as PR #125's did.
- Repeat rows (`rows.repeat_rows`): the table alone was ignored on update 1,400, since every row's audio already
  told the direction ([two-way](two-way.md#wrong-language)). A repeat row hears a clip in its direction's target
  language and says it back after the smallest lag `start_floor` allows, so the same audio trains under both
  entries with different outputs. Its clip is a real target of a `--repeat-cache-dir` cache, the clean recording (a
  noisy cache's augmentation is on its source), kept by the curation in that direction: Vietnamese from
  `en-vi/vivoice-noisy` (vivoice: 333 h qualify; giga's are noisy targets, pho's narrow band), English from
  `en-vi-grounded-v2-noisy/train` (Common Voice and Libriheavy, 6,862 h). Each direction takes 5% of its trained
  source hours, by the ids' CRC-32: EN→VI would take 375 h and gets vivoice's 333; VI→EN 262 h.
- Validation adds `fleurs-vi/dev/repeat` and `fleurs-en/dev/repeat` (`eval_rows.repeat_sets`): the selecting
  sets' clips under the other entry, scored against their own language's text; they gate nothing.
- Before it ships, the runtimes need closed PR #126's port: MLX and Swift take the direction, the apps a picker,
  `convert_mlx` carries the table.

## Speed

First the H100's own path, apart from the 5090's (user, 2026-12-05: "we should separate code path for h100 and
5090 dont mix them"), then the 5090's levers on it after all (user: "can use similar code optimized for 5090 like
fp8 etc to speed up on h100 path"; "note can increase batch size, overlapping validation etc if there still idle
ram"). The kernel profile is in [sft-speed](sft-speed.md#measurements). Steps 101–200 on the tranche's `pho`,
`vivoice` and `en-vi/vivoice-noisy`, 2026-12-05:

| Training step | frames/s | s/step | peak |
|---|---:|---:|---:|
| fp32 AdamW, 4,608 frames (baseline) | 15,891 | 0.2559 | 70.1 GiB |
| + the clip inside fused AdamW (`grad_scale`) | 16,142 | 0.2519 | 70.1 GiB |
| `--fp8` | 14,252 | 0.2853 | 65.3 GiB |
| `--bf16-adamw`, 4,608 frames | 16,751 | 0.2427 | 47.1 GiB |
| `--bf16-adamw`, 6,144 | 18,075 | 0.3044 | 56.9 GiB |
| `--bf16-adamw`, 8,192 | 19,062 | 0.3981 | 70.0 GiB |
| `--bf16-adamw`, 9,216 | 19,416 | 0.4477 | 76.6 GiB |

- `--fp8` is off: slower (its quantize kernels take ~50 ms a step, the depformer's GEMMs are too small to gain),
  and from upstream's bf16 weight its loss misleads. 0.45% of the weights sit exactly on an FP8 rounding tie (the
  rowwise scale, amax/448, of bf16 values), so a 1e-9 update tips them all downhill by a whole FP8 step: after one
  step at 1e-9 the FP8 loss fell from 10.72 to 9.78 while the bf16 model did not move, and the bench's logged loss
  read ~1.4 low by step 10. Frozen (lr 1e-12) the two agree within 0.03.
- `--bf16-adamw` is on: by step 10 its loss is fp32 AdamW's (10.8306 against 10.8402), 5% faster, ~19 GB less.
- 8,192-frame batches: +14% over 4,608 at 70 GiB, as round 4 trained ([sft-speed](sft-speed.md#by-gpu)). 9,216 adds
  2% but leaves validation 2.6 GiB.
- Validation at `--eval-batch-size 256` took 324 s against 581 at 64 (the 11 sets' 3,911 rows; chrF alike): 22
  validations a pass would be ~2 h.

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
- A benchmark that saves (a validation's step, `--max-steps`) writes a ~37 GB fp32 pair: 72 GB of them filled
  `/workspace/bench` by 11:30 UTC+7; delete them after reading the logs.

## State

- 2026-12-05 07:40 UTC+7: bring-up (`h100.sh setup`, the fetch, the packer) from a clone of `main`, logs in
  `/workspace/logs/`.
- 12:50 UTC+7: the toggle end to end on the box (`/workspace/bench/dir_test`): 40 updates of the job's settings at
  5e-6 with repeat rows (vivoice's for EN→VI; for VI→EN the validation cache's, a test only), then a validation at
  a 74.0 GiB peak in 207 s. At step 40 `fleurs-en/dev/repeat` scored chrF 28.7 (upstream writes English) and
  `fleurs-vi/dev/repeat` 9.1: the Vietnamese repeat is what the toggle has to learn.
- `restart.sh upstream-stable` (lr 3e-6, round 4's for 8,192 frames, the trainer's default by the square-root rule)
  waits for the en_speech folders (2,200 of 3,665 files at 11:54) and the noise bank; `/workspace/bringup/launch.sh`
  starts it once all 10 folders are packed and `data/rirs_noises/rirs_noises.zip` is in place (log
  `/workspace/logs/launch.log`). The openslr mirrors gave this line 0-11 KB/s (aria2c had left ~6 MB at 09:19), so
  the bank came from the Mac's copy (`/Volumes/data/datasets/rirs_noises/`, its SHA-256 the one `augment.py` pins) by
  rsync at ~1.3 MB/s.
- 13:04 UTC+7: `upstream-stable` started itself (`runs/upstream_stable`, Hub prefix `upstream_stable`): 6,261,053
  rows, 13,134 source hours with the repeat rows (EN→VI 156,244 of vivoice, 333 h, 4.5%; VI→EN 90,021, 256 h, 5.0%),
  963,093 streams, 101,305 updates, warmup to 5,065. 0.39–0.41 s a step; a pair is 18.8 GB (bf16 model 6.3, AdamW
  12.5). hf_sync uploads only the validation steps' pairs (every 9,000) and the promoted best, so the line's upload
  rate shows at the first validation.
