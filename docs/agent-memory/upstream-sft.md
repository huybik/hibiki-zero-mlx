# The 3B from upstream on the curated data

Read when launching, watching or judging the two-way 3B trained from upstream's weights on the curated data
(`restart.sh upstream-*`), or bringing up a box for it.
Back to [CONTEXT.md](../../CONTEXT.md) · [Decision](#decision) · [Data](#data) · [Direction](#direction) ·
[GRPO](#grpo) · [Speed](#speed) · [Box](#box) · [Tests](#tests) · [State](#state)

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
- The order (user, 2026-12-05: "dont need decay test. the plan is to continue with second epoch, until no clear
  improvement on the validations. dont do decay yet as we can continue with more data later. also line up grpo run
  after training done"): the warmup-stable-decay run's stable phase (`--schedule constant`) for up to two epochs,
  ended earlier by `--patience 2 --min-gain 0.3` (user, 2026-12-05: "change early stop to less than 0.3 for two
  consecutive vals"; was `--patience 3` at +0.7): 2 validations in a row, 18,000 updates, without +0.3 chrF on the 11
  sets' mean over the last gain's or, since 2026-12-06, the previous validation's (user: "apply both rule, either
  fires should reset the count"; `train.stale_validations`; inside the ~0.7 two evaluations of one model differ by,
  so a noisy bump can count as a gain); no decay branches, so the stable phase continues from its last pair when more data
  (the 40k run's) lands; then GRPO on its promoted best ([GRPO](#grpo)). The plan's 50%/100% decay test is not run,
  and the second epoch replays the first's streams (the trainer's epochs; a fresh plan would be a new run).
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
- GRPO keeps the toggle: every rollout, π_old pass, update and anchor forward runs under its stream's direction,
  and its rollouts include the repeat rows (their reference is the clip's own text) ([grpo](grpo.md#design)).
- Before it ships, the runtimes need closed PR #126's port: MLX and Swift take the direction, the apps a picker,
  `convert_mlx` carries the table.

## GRPO

`restart.sh upstream-grpo` lines it up (`training/tranche/box/upstream_grpo.sh`): it waits until `upstream_stable`
ends (its log's "Saved final full-model checkpoint" line, the GPU under 2 GB; the run's own sync may still be
uploading), hard-links the run's promoted best into `weights/upstream_stable_stepNNNNNN.safetensors` and starts
`grpo_launch.sh grpo_upstream` on it:
- Anchored to its start at the plan's β 0.02 (`--teacher-weight` itself, `--teacher-config` and `--config-path` the
  toggle's config); no β probe, as no rate probe ([03_grpo_and_eval](../upstream_3b_plan/03_grpo_and_eval.md#2-profiling-and-anchored-grpo-recipe)):
  0.02 led 0.1 at 200 updates from `twoway_final` ([exposure-bias](exposure-bias.md#experiments)).
- Its rollouts are the SFT's data (`grpo_launch.sh` since 2026-12-05): real speech in both ways under the
  curation, timed by the pair caches, plus the repeat rows (`--repeat-cache-dir`, as the SFT's).
- The shipped run's H100 sizes (`--gen-frames 614400 --micro-batch 2`, [grpo](grpo.md#running)), `--eval-batch-size
  256`, `--keep-checkpoints 1`, 2,000 updates (~12 h; the anchored probe peaked at 74.9 GiB, ~22 s an update). Not
  profiled first: the SFT holds the GPU until GRPO starts. Its 10 sets plus the 2 repeat sets every 200 updates;
  stopped by hand after two evaluations without a new best while the mean of all sets stops rising (the plan's rule).
- Disk: its preflight asks 93 GB (a 37.5 GB fp32 pair kept, one being written, the promoted model); the SFT's last
  pair (18.8 GB, to continue from) and best stay.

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
- Destroy it when the SFT and its GRPO are done (user, 2026-12-06: "can destroy the box after training and grpo
  done"): first the plan's test sets ([03_grpo_and_eval](../upstream_3b_plan/03_grpo_and_eval.md#3-full-evaluation--ship-gates))
  on GRPO's best, the SFT's best and `grpo1400` in one `eval.py` call, seed 43; the records copied to
  `/Volumes/data/hibiki-zero-evals/box-64159564/`; every weight checked on the Hub by SHA-256; then
  `vastai destroy instance 64159564 -y`. The SFT is not resumed on it, though the later rule would not have ended it
  (user, 2026-12-06: "teardown when done grpo").
- Its line is a cable ISP's (Charter, 66.189.182.26), not a datacenter's: ~9.3 MB/s down in all however many
  connections (8 or 32 alike), one connection 2–4 MB/s from the Hub, CloudFront or OVH and under 1 from Hetzner,
  openslr or Cloudflare with the line idle (2026-12-05). Not the MTU: a smaller `TCP_MAXSEG` changed nothing
  consistently; the container cannot change routes or sysctls (no NET_ADMIN; reno and cubic only).
- So Xet, which this repo's fetches turn off on fast lines: its compressed chunks carry the int32 code shards in 0.71
  of their bytes, 13.6 MB/s of files on the 9.3 MB/s line against ~9 over plain HTTP (`HF_XET_CHUNK_CACHE_SIZE_BYTES=0`
  keeps its cache off the disk). The ~263 GB of caches take ~5.3 h. The bring-up fetched in the order the jobs need
  (the weights first) and packed each folder as it landed (`packs --drop-shards`). Uploads run ~8 MB/s (a validation
  step's 18.8 GB SFT pair ~40 min, inside the ~66 min between validations; a GRPO pair, 37.5 GB, ~80 min).
- The image (`vastai/vllm`) serves Qwen3.5-9B: `supervisorctl stop vllm model-ui ray` leaves `vllm serve` and its
  `VLLM::EngineCore` running (PPID 1, 18.7 GB of the GPU): kill both by PID. Their entries are dropped from
  `/etc/portal.yaml` (the original in `portal.yaml.orig`).
- The image's files sit in read-only lower layers: deleting them frees none of the 350 GiB.
- A benchmark that saves (a validation's step, `--max-steps`) writes a ~37 GB fp32 pair: 72 GB of them filled
  `/workspace/bench` by 11:30 UTC+7; delete them after reading the logs.
- Disk for GRPO's 93 GB preflight (2026-12-05): dropped `en-vi/pho`'s shards and `codes.bin` (a pair folder, 7.4 GB
  of shards), the bank's zip (unpacked) and `weights/upstream_3b_vi6k.safetensors` (the toggle model's parent). Not
  upstream's own weight: `h100.sh`'s preflight checks its SHA-256 for every run, so deleting it stopped the resume
  until it was fetched again (702 s). 108 GB free at 16:03 UTC+7.

## Tests

2026-12-06 on box 64159564 (`eval.py` on 715a55e5, seed 43, batch 64, voice scores on; `/workspace/bench/test_upstream.sh`):
the 11 two-way test sets in one call per model, `en-vi-val-en-noisy` in another. Each cell chrF / BLEU / median end
offset (s) / length ratio; every set healthy. Records in `/Volumes/data/hibiki-zero-evals/box-64159564/evals/`.

| Set | GRPO 1,000 | SFT 108,000 | `grpo1400` (shipped) |
|---|---|---|---|
| `fleurs-vi/test` | 39.15 / 9.23 / 1.4 / 1.30 | 38.34 / 9.96 / 4.9 / 1.21 | 41.93 / 11.67 / 1.0 / 1.24 |
| `multimed-vi/select` | 37.15 / 10.81 / 2.3 / 1.26 | 36.59 / 11.05 / 4.6 / 1.21 | 40.67 / 13.30 / 2.3 / 1.26 |
| `multimed-vi/final` | 37.86 / 11.29 / 2.4 / 1.25 | 36.92 / 11.01 / 4.7 / 1.22 | 40.72 / 13.64 / 2.5 / 1.24 |
| `giga-heldout/test` | 63.86 / 37.83 / 1.9 / 1.10 | 61.56 / 36.11 / 2.7 / 1.09 | 68.28 / 43.03 / 2.2 / 1.15 |
| `en-vi-val/cv27` | 39.12 / 11.89 / 2.1 / 1.26 | 39.90 / 12.96 / 4.9 / 1.21 | 47.11 / 16.50 / 2.1 / 1.14 |
| `en-vi-val/libriheavy` | 39.17 / 12.63 / 2.0 / 1.05 | 38.83 / 12.01 / 5.6 / 1.04 | 48.15 / 21.74 / 2.5 / 1.06 |
| `en-vi-val-noisy/cv27` | 35.86 / 7.81 / 2.3 / 1.29 | 36.69 / 10.33 / 5.8 / 1.30 | 46.10 / 17.61 / 2.2 / 1.18 |
| `en-vi-val-noisy/libriheavy` | 38.23 / 11.36 / 2.4 / 1.12 | 36.94 / 11.10 / 6.4 / 1.07 | 45.90 / 19.75 / 2.2 / 1.07 |
| `fleurs-en/test` | 39.55 / 18.00 / 0.9 / 1.05 | 36.63 / 16.06 / 3.0 / 1.02 | 37.67 / 17.47 / 1.6 / 1.03 |
| `en-vi-val-en/cv27` | 40.83 / 21.44 / 0.7 / 1.10 | 37.75 / 19.17 / 1.5 / 1.05 | 38.47 / 18.92 / 0.9 / 1.16 |
| `en-vi-val-en/libriheavy` | 45.65 / 24.33 / 1.5 / 1.06 | 42.78 / 22.02 / 5.0 / 1.02 | 45.35 / 24.00 / 1.8 / 1.07 |
| **Mean of the 11** | **41.49** | 40.27 | **45.49** |
| `en-vi-val-en-noisy/cv27` | 35.76 / 16.63 / 0.8 / 1.13 | 32.81 / 15.27 / 2.0 / 1.06 | 25.60 / 11.22 / 1.4 / 1.04 |
| `en-vi-val-en-noisy/libriheavy` | 43.70 / 22.42 / 1.7 / 1.06 | 39.87 / 18.95 / 5.3 / 1.03 | 37.69 / 18.49 / 2.4 / 1.03 |

- Paired bootstrap (1,000 resamples, `bench/paired_bs.py`), GRPO 1,000 against `grpo1400`: the 11's mean −4.00 [−4.41,
  −3.59]; VI→EN −6.06 [−6.52, −5.61] (every set down, FLEURS-vi −2.78, MultiMed −2.9/−3.5, giga −4.4, the VieNeu-source
  `en-vi-val` sets −7.7 to −10.2); EN→VI +1.51 [+0.72, +2.24] (FLEURS-en +1.88), noisy EN→VI +10.16 / +6.01. Against
  the SFT's 108,000: +1.22 [+0.88, +1.55], VI→EN +0.58, EN→VI +2.95. `grpo1400` scored 45.49 (45.34–45.48 before).
- The plan's ship gates ([03_grpo_and_eval](../upstream_3b_plan/03_grpo_and_eval.md#3-full-evaluation--ship-gates)): core
  translation fails (VI→EN regresses), noisy EN→VI passes, latency passes (FLEURS test 1.4 / 0.9 s against 1.0 /
  1.6). Not run: the wrong-language clips (OneVoice, the user's), on no machine reachable from here; LAAL; rooms.
- It ends text with an EOS far more often (FLEURS-vi 851 of 857, FLEURS-en 562 of 641, against 708 and 458).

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
  12.5). hf_sync uploads only the validation steps' pairs (every 9,000) and the promoted best.
- Its validations (11 sets' mean chrF, the repeat sets aside; median end offset on FLEURS dev VI→EN / EN→VI):

  | Step | Mean | FLEURS-vi | FLEURS-en | `fleurs-vi/dev/repeat` | `fleurs-en/dev/repeat` | Teacher-forced VI→EN / EN→VI | End offset |
  |---|---:|---:|---:|---:|---:|---|---|
  | 9,000 | 23.94 | 28.83 | 17.67 | 20.00 | 64.70 | 3.585 / 3.337 | 5.3 / 3.7 s |
  | 18,000 | 29.22 | 33.24 | 24.33 | 31.64 | 68.19 | 3.525 / 2.788 | 6.3 / 4.3 s |
  | 27,000 | 31.07 | 34.43 | 26.84 | 35.53 | 66.70 | 3.452 / 2.587 | 7.0 / 6.3 s |
  | 36,000 | 33.64 | 37.38 | 30.25 | 43.26 | 69.19 | 3.443 / 2.479 | 5.6 / 3.4 s |
  | 45,000 | 35.03 | 37.71 | 32.72 | 46.97 | 71.31 | 3.409 / 2.415 | 5.5 / 3.5 s |
  | 54,000 | 35.00 | 37.14 | 33.24 | 45.72 | 68.33 | 3.407 / 2.372 | 6.5 / 3.3 s |
  | 63,000 | 36.39 | 38.59 | 34.51 | 48.45 | 66.86 | 3.411 / 2.341 | 7.1 / 2.9 s |
  | 72,000 | 36.67 | 38.65 | 36.27 | 47.17 | 68.27 | 3.388 / 2.314 | 5.8 / 2.3 s |
  | 81,000 | 37.19 | 38.68 | 36.12 | 46.40 | 68.37 | 3.442 / 2.290 | 6.8 / 2.8 s |
  | 90,000 | 37.75 | 39.44 | 36.13 | 42.34 | 68.43 | 3.398 / 2.269 | 7.2 / 2.8 s |
  | 99,000 | 37.16 | 39.14 | 36.90 | 47.37 | 66.68 | 3.402 / 2.252 | 4.6 / 2.1 s |
  | 108,000 | 37.78 | 40.36 | 37.57 | 51.25 | 67.89 | 3.399 / 2.242 | 5.5 / 2.7 s |

  The Vietnamese repeat set, at 9.1 in the test from upstream, climbs: the toggle is learned. The end offsets sit
  past GRPO's 3 s promotion limit (3B starts were 2.7–4.1 s), so GRPO promotes nothing until it pulls them under.
- 15:21 UTC+7: stopped at the step-18,000 pair after its validation and extended by hand
  ([sft-recovery](sft-recovery.md#checkpoints-and-recovery)): `run_config.json` `epochs` 2, `total_steps` 202,610,
  `warmup_steps` 10,130 (past already), `patience` 3; `--epochs 2 --patience 3` added to `train_args.json` and to
  the job; `run_id.json`'s commit set to 3dfb7f75 and uploaded as `run.json`. The originals are in `/workspace/bench/`.
- Meanwhile a GRPO smoke test on the step-18,000 model (`/workspace/bench/grpo_test.sh`, `upstream_grpo.sh`'s flags,
  one window of 32 streams): 1,393,299 streams of 30–75 s with the repeat rows, the repeat sets evaluated, a
  512-row generation batch, peak 77.5 GB (nvidia-smi), `kl_text`/`kl_audio` 0.0002/0.0007 (the floor), ~9.5 s an
  update. The first ratio read 1.0009 (0.16% clipped) while the update built the toggle's conditions outside
  autocast and π_old inside; on 3dfb7f75, both inside, 1.0000 and nothing clipped.
- 16:00 UTC+7: resumed at 18,000 on 3dfb7f75 (step 18,130 loss 2.6251 against 2.6252 before: the same streams).
  Two epochs end by ~14:30 UTC+7 2026-12-06, earlier if `--patience` ends them. `restart.sh upstream-grpo` waits
  for it; GRPO's 2,000 updates then take ~13 h with evaluations, to ~03:30 UTC+7 2026-12-07 at the latest.
- Every set healthy at every validation. 27,000's end offsets rose (7.0 / 6.3 s) and came back at 36,000. 54,000
  gained nothing (35.00 against 35.03); 63,000 gained 1.36, so the run went on. 72,000 is the best (FLEURS mean
  37.46) but gained 0.28 on the 11 sets' mean; 81,000 gained 0.80 over 63,000's (37.19) and 90,000 0.56 more
  (37.75), so the next needed 38.05. 99,000 is the best (FLEURS mean 38.02, end offsets down to 4.6 / 2.1 s) but its
  mean fell to 37.16, the first of two without the gain. 108,000's mean was 37.78, so **the run ended there**
  (03:19 UTC+7 2026-12-06, 1.07 epochs), its best the last validation: FLEURS mean 38.97, both FLEURS sets still
  rising (40.36 / 37.57), the 11 sets' mean 0.03 over 90,000's. Under the rule that came after (a gain over the
  previous validation also counts), 108,000 gained 0.62 over 99,000 and the run would have gone on: its 108,000 pair
  is whole on the Hub (`upstream_stable/checkpoints/`) for a resume, 94,610 updates (~11.5 h) short of two epochs.
- 03:20 UTC+7 2026-12-06: `upstream_grpo.sh` started `grpo_upstream` from `weights/upstream_stable_step108000.safetensors`
  on 715a55e5 (106.6 GB free at its preflight). Its evaluations (10 sets' mean chrF, the repeat sets aside; GRPO
  promotes only under 3 s FLEURS end offset):

  | Update | Mean 10 | FLEURS-vi | FLEURS-en | `fleurs-vi/dev/repeat` | `fleurs-en/dev/repeat` | End offset | Promoted |
  |---|---:|---:|---:|---:|---:|---|---|
  | 0 | 38.12 | 40.04 | 37.30 | 51.40 | 68.23 | 5.2 / 3.0 s | no (update 0) |
  | 200 | 38.20 | 40.31 | 37.63 | 51.48 | 67.71 | 2.7 / 0.8 s | yes, FLEURS mean 38.97 |
  | 400 | 38.56 | 39.90 | 38.30 | 51.89 | 67.41 | 2.0 / 0.6 s | yes, FLEURS mean 39.10 |
  | 600 | 38.91 | 40.01 | 38.04 | 52.62 | 67.88 | 1.5 / 0.6 s | no (39.03) |
  | 800 | 39.60 | 40.38 | 39.03 | 53.73 | 68.53 | 1.6 / 0.7 s | yes, FLEURS mean 39.71 |
  | 1,000 | 39.88 | 40.66 | 39.31 | 54.43 | 68.88 | 1.5 / 0.8 s | yes, FLEURS mean 39.98 |

  Stopped by hand after update 1,000's evaluation, still gaining (user, 2026-12-06: "grpo can stop after step
  1000"): TERM to the launcher 09:19 UTC+7, its final sync then uploading the 1,000 pair. Its best is update 1,000
  (`best_step001000.safetensors`, linked as `weights/upstream_grpo_best1000.safetensors` for the tests).

  Against `grpo_twoway` (the shipped teacher's run, [grpo](grpo.md#running)) on the 8 sets both validate, at update
  600: EN→VI ahead (FLEURS-en 38.04 against 37.08, `en-vi-val-en` 41.88 against 40.07, its 1,400's 41.98), VI→EN
  behind (FLEURS-vi 40.01 against 41.96, flat since update 0 while the old one rose) and far behind where the source is
  VieNeu's Vietnamese (`en-vi-val` 39.43 against 46.98, its noisy copy 37.02 against 44.13): this SFT trains VI→EN
  on real Vietnamese only, the old one on VieNeu's too. Mean of the 8: 39.34 against 42.68. FLEURS-vi row by row
  (sentence chrF, 600 against 600): the loss is on short clips (−5.3 a row under 8 s, −2.5 at 8–12 s, −0.5 over
  12 s; 72 rows worse by over 10, 36 better), and the worst are mishearings (Byzantine → "bullet population", Islam →
  "arduous soreness"), not format: the new model writes 3 rows with Vietnamese letters against 37, but 1.33 words a
  reference word against 1.22. Its Vietnamese listening is younger: upstream never heard Vietnamese, and this SFT
  gave it 1.07 epochs of 5,111 h, where the old start was tranche round 4's VI→EN model before 287,558 two-way updates.
  ~8 s an update (the plan said ~22), 200 updates and their evaluation in ~70 min; evaluations take ~190 s. By 400
  FLEURS-vi's length ratio rose (1.23 → 1.33) and its BLEU fell (10.88 → 9.36) at an even chrF; FLEURS-en's EOS share
  fell (377 → 353 of 392), as in the shipped run ([grpo](grpo.md#running)).
- Disk under GRPO: a pair is 37.6 GB (fp32 model 12.5, optimizer 25.1), saved every 20 updates (`--save-every 20`,
  a resume key), and `hf_sync` holds an evaluation's pair until its upload ends: the 200 pair had not finished in 75
  min at ~2 MB/s out. Held pair, a promoted best apart from it, the newest pair and the one being written need ~117
  GiB, against 107 free at the start: the save at 440 would have filled the disk. 05:50 UTC+7: deleted
  `runs/upstream_stable/trainer_step108000.pt` (12.5 GB; on the Hub, same size) and
  `weights/hibiki-pytorch-77f82164@110.safetensors` (upstream's weight; nothing running reads it, but `h100.sh`'s
  preflight does: fetch it again before any start or resume on this box). The worst case keeps ~8 GiB free.
- 20:24 UTC+7: stopped after the step-54,000 pair and resumed on 715a55e5 with `--patience 2 --min-gain 0.3` (user:
  "change early stop to less than 0.3 for two consecutive vals"): `run_config.json` `patience` 2, `min_gain` 0.3,
  `train_args.json` and the job alike, `run_id.json`'s commit, `run.json` uploaded; the originals in
  `/workspace/bench/upstream_stable_54000_orig/`. 54,000 is the first validation without a gain, so the run ends at
  63,000 (~21:40 UTC+7) unless its mean reaches 35.33, and GRPO starts on its best.
- 21:39 UTC+7: stopped after the step-63,000 pair and resumed on 0f0033ce (`run_id.json`'s commit and `run.json`
  alone) for its overlapped scoring, which crashed the 72,000 validation (CUDA graph capture,
  [sft-evaluation](sft-evaluation.md#checkpoint-selection)). 22:47: resumed from the 72,000 pair on 715a55e5
  again, its validation rerun first; the box's checkout is 715a55e5, so GRPO starts there too.
