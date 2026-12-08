# Cache build speed and memory on CUDA

Read when running, tuning or bringing up a grounded cache build (`CUDAModels` in
`training/cache/cuda.py`, on `mimi_cuda` and `wav2vec2_cuda`) or a noisy copy (`cache.noisy encode --device cuda`) on a GPU,
above all on a new GPU or a box with little RAM: what each lever measured, and on which GPU. How
the build works is in [cache-build](cache-build.md#cuda). Back to [CONTEXT.md](../../CONTEXT.md) ·
[Judging a lever](#judging-a-lever) · [Memory](#memory) · [RTX 5090](#rtx-5090) ·
[Blackwell kernels and pipeline](#blackwell-kernels-and-pipeline) ·
[The 40k build](#the-40k-build-on-the-rtx-5090) · [H100 and H200](#h100-and-h200)

## Judging a lever

Every speed lever passes these on the same shards (`libriheavy-large-00012-00103` `en-vi` and a YODAS shard
both ways) before it is kept:

| Part | Against | Bar |
|---|---|---|
| Mimi | fp32: codebook 0 equal, all 16, fp32 decode SNR on 256 clips | codebook 0 ≥ 99.8%; SNR within ±0.02 dB of fp32's or better |
| wav2vec2 CTC | fp32: argmax equal overall and on the worst clip, English and Vietnamese; accept/reject; token frames | every clip ≥ 99.0%; < 0.1% of token frames moved by 1; no systematic rejection drift |
| Viterbi | the NumPy one it replaced (`text_timing._ctc_token_frames`, in git at 6123809) | spans bit-identical, scores within 1e-6 |
| batched augment (`Bank.apply_batch`) | `Bank.apply` | waveform max abs diff < 1e-5, codebook 0 ≥ 99.9% equal |
| a whole shard | the old build | the same rows, ids, delays and fields; `streams.py` packs and loads it |

FP16 has TF32's 10 mantissa bits (bf16 7), so FP16 storage with FP32 accumulation meets these where bf16
rewrote half the residual codes ([H100 and H200](#h100-and-h200)).

## Memory

- A build holds the decoded clips of several windows at once (being decoded, being filled, queued,
  on the GPU), in `/dev/shm` and the main process (both clips at 24 kHz for Mimi, the aligned side's
  at 16 kHz for the CTC, float32). So `CUDAModels.window` sets the build's RAM: on Libriheavy ~5 GB
  plus ~10 MB a window row. 512 rows since 2026-11-22; it was 4,096, sized on boxes with 137 GB or
  more. On four Libriheavy shards on the RTX 5090 (31 GB; anonymous + shared memory, page cache
  excluded):

  | Window | Build | Peak RAM |
  |---:|---:|---:|
  | 4,096 | killed out of memory (a 40-shard batch) | |
  | 2,048 | 2,018× | 26.0 GB |
  | 1,024 | 2,106× | 15.6 GB |
  | 512 | 2,133× | 10.4 GB |
- A Vast container's `/dev/shm` may be smaller than its RAM (15 GB of 31 on the RTX 5090): the
  clips in flight must fit there too.
- Profile a build on several shards, never one: a shard under one window's rows never holds a
  second window, so it hides the memory a long build needs (one 3,218-row shard ran at 4,096 rows,
  then 40 shards were killed).
- A build killed outright (SIGKILL, the out-of-memory killer) cannot clean up after itself. Its
  `/dev/shm` clips hold RAM until deleted (four killed builds left ~11 GB), and its spawned
  workers lived on, blocked on a job queue whose write end they hold (14 idle workers, ~1.4 GB, on
  the RTX 5090). Now each build's directory holds a lock its build keeps (`pcm_dir`), and a build
  first removes every directory whose lock it can take; the workers of the build and of the noisy
  copy exit once their parent is gone (`paths.exit_with_parent`). Read a memory profile with no
  `cache_build_pcm_*` in `/dev/shm` and no `spawn_main` process left from a dead build.
- 512 rows has not run on an H100 or H200, whose builds ran at 4,096: there a window passes in
  ~1.5 s, and the GPU's queue empties twice a window (CTC to Mimi, then to the next window's CTC),
  so measure 512 against a larger window there before a full run.
- The GPU: `nvidia-smi` showed 16 GB for one shard and 25–30 GB over four or a batch of 40
  (PyTorch's cache keeps what it freed); the 32 GB card ran them all.
- `cache.noisy encode` at `--batch-seconds` 320 and 640 (RTX 5090, interleaved twice): 2,128–2,131×
  against 2,137–2,145×, 27.0 against 29.9 GB of the card, codes equal but for near-ties (29 of
  3,147 rows, 99.9989%). Its main process peaked at 4.7 GB of RAM on one shard.

## RTX 5090

The stock path (moshi's Mimi and transformers' wav2vec2 in TF32, before the
[fast paths](#blackwell-kernels-and-pipeline)) on Vast 61906288: 32 GB, driver 580 (CUDA 13.0), a 15.4-CPU quota,
31 GB of RAM, 15 GB of `/dev/shm`; the cache env alone. Measured on the `en-vi` build,
wav2vec2-base-vietnamese-250h timing the text:

- One shard (`libriheavy-large-00012-00103`, 3,218 rows): 1,676× with the start (~14 s of loading and
  the first window's decodes, the GPU idle), ~2,200× after it, the GPU 99% busy, the CPU 6–15%.
  Four Libriheavy shards at window 512: 2,133×, the GPU 98% busy while active.
- A production batch of 40 shards (`envi_box.py`, [envi-data](envi-data.md#the-box-run)): the
  build 933 s, the noisy copies 265 s, the upload of both 66 s; 13.2 GB of RAM at peak, the GPU
  98% busy while active. The full run's first batch (Libriheavy-medium, 801 h against that
  batch's 571 h) built in 1,316 s and made its noisy copies in 364 s: the same ~2,200×, on longer
  shards. At that size a 40-shard batch takes ~29 min of GPU, ~15 h for the run's 1,264 builds
  if the Mac took none. A batch's RAM peaked in the noisy fetch, not the build: ~18 GB for ~17 s
  reading 16 local parquets' audio at once (`--jobs 16`; a `--dataset-dir` fetch now defaults to
  4), against ~13 GB in the build and the encode (batches 2 and 3 of the full run).
- Against the Mac's `--ane-ctc` build of that shard (c1e778c): the same 3,147 rows kept and 71
  rejected for the same reasons, every non-code field equal, 22 rows with one word a 12.5 Hz frame
  apart, scores within 0.0105, audio codes 94.9% equal (first codebooks 99.8%): TF32's near-ties,
  as in [cache-build](cache-build.md#across-devices). The Vietnamese aligner's CUDA path, the
  English aligner's code, had been checked on the CPU only.
- `cache.noisy encode` on moshi's Mimi: ~2,100× (7.08 h of re-encoded English in 12 s) in fp32; TF32,
  interleaved with fp32 on the GPU alone (two shards of batch 11, 3,135 rows, 10.8 h re-encoded), 14 s
  against 17 s every run (+20%; 2,645 → 3,182× on the 7.45 h shard), codebook 0 99.85% equal to fp32, all
  16 95.3%, the build's TF32 near-ties; each precision repeats its own codes exactly.
- The noisy fetch reads a local shard's sources in ~1 s (2 s on a 25 h shard). Between batches the
  GPU idles ~40 s: each step's start and the fetch.

## Blackwell kernels and pipeline

Measured on Vast `62513802` (RTX 5090 32 GB, sm_120, torch 2.15 + triton 3.9, 19 CPUs) against the stock
path (TF32 moshi + transformers, `NO_TORCH_COMPILE=1`) on 4 shards × 1,080 real Opus bilingual rows
(4,320 rows, ~25 h Mimi audio per direction, 15 workers):

- **Model microbenchmarks (320 s batch, 16 × 20 s):**
  - `mimi_cuda.FastMimiEncoder` (channels-last `(B, T, C)`, FP16 SEANet + FP32 TC accum, Triton fused
    `init_conv1d_k7` & stages 0–2 residual+ELU, zero-copy strided GEMM downsamples, FP16 8L transformer
    with cached RoPE, transposeless FP32 RVQ with Triton argmin, the transformer eager):
    **`18.63 ms` (`17,175× RT`, `3.15 GiB`)** vs stock moshi TF32 `119.23 ms` (`2,684× RT`, `19.79 GiB`)
    — **6.40× faster, 6.3× less VRAM**. Against exact FP32 (`6.746 dB` decode SNR): `cb0 = 99.83%`,
    `all16 = 93.59%`, SNR **`6.795 dB`** (beats stock moshi TF32 `99.78%` / `92.29%` / `6.745 dB`).
  - `wav2vec2_cuda.FastWav2Vec2CTC` (FP32 `c0_conv` + Triton two-pass masked GroupNorm+GELU + FP16
    NHWC `conv2d` `c1..c6` + load-time folded `pos_conv_embed` `weight_norm` + fused QKV + additive
    float mask cuDNN SDPA + FP32 `lm_head`):
    - English (`vi-en`): **`43.00 ms` (`7,442× RT`, `4.01 GiB`)** vs `119.76 ms` (`2,672× RT`, `20.56 GiB`)
      — **2.79× faster**; argmax vs single-clip exact FP32 `mean = 99.889%`, `min = 99.387%`.
    - Vietnamese (`en-vi`): **`43.41 ms` (`7,371× RT`, `5.07 GiB`)** vs `121.81 ms` (`2,627× RT`, `21.51 GiB`)
      — **2.81× faster**; argmax vs single-clip exact FP32 `mean = 99.945%`, `min = 99.552%`.
    - Its attention on an additive float16 key mask (memory-efficient attention: [the 40k build](#the-40k-build-on-the-rtx-5090))
      and `c1..c6` as NHWC `conv2d` took SDPA `12.30 → 4.52 ms` and `c1..c6` `18.18 → 11.45 ms`, the 320 s CTC `59.1 → 43.0 ms`, without `flash_attn`.
- **End-to-end 4-shard builds (plus C99 Viterbi `_ctc_viterbi.c`, 32-row `/dev/shm` slabs, zero-copy
  delay staging, double-buffered pinned output pools, async shard writer, `DualBuilder`):**
  - `vi-en` (`24.61 h`): stock `46 s` (`1,939× RT`; shards 1–3 `27 s` = `2,461× RT`) → **`23 s`
    (`3,791× RT`; shards 1–3 `9 s` = `7,384× RT`, 3.00× steady-state)**; `4,200/4,200` kept, `30/30`
    rejected, `99.883%` exact text frames (`max_shift = 7 fr`), `cb0 = 99.66%`.
  - `en-vi` (`25.15 h`): stock `44 s` (`2,063× RT`; shards 1–3 `26 s` = `2,614× RT`) → **`25 s`
    (`3,676× RT`; shards 1–3 `10 s` = `6,797× RT`, 2.60× steady-state)**; `4,212/4,212` kept, `27/27`
    rejected, `99.995%` exact text frames (`max_shift = 1 fr`), `cb0 = 99.66%`.
  - `DualBuilder` (`--direction both`, 8 shards, `49.75 h`): **`41.27 s`** vs `95.81 s` for two passes
    (**2.32× faster**, `4,357× RT` incl. startup / `~5,400× RT` steady-state), 100% kept/rejected match.
  - `cache.noisy encode` (4 shards, `6.11 h` re-encoded; `FastMimiEncoder` + `Bank.apply_batch` +
    32-clip `/dev/shm` slabs + background loader/saver): stock `18.22 s` (`2,009–2,990× RT` steady) →
    **`11.76 s` (`4,965–11,911× RT` steady, ~3.3× steady-state)**; `1,694/1,694` clean rows byte-identical,
    `2,506/2,506` conditions match, `cb0 = 99.74%`, `all16 = 95.41%`.
- **Rejected after measurement on the RTX 5090 (their code is gone):**
  - `torch.compile` on `FastMimiEncoder`'s transformer with static shapes: saves only `1.36 ms` per 320 s
    (`18.63 → 17.27 ms`) while adding `12–17 s` of compile/recompile stalls on variable shapes
    (`B = 1` tail batches). Compiled with dynamic shapes it is kept for the batch jobs
    ([the 40k build](#the-40k-build-on-the-rtx-5090)).
  - FP8 (`FrozenFP8Linear`) on wav2vec2's transformer linears: min per-clip argmax agreement below
    the 99% gate (`93.87%` EN, `97.63%` VI).
  - A GPU 24 kHz → 16 kHz Kaiser resampler for the CTC: min per-clip argmax against the workers'
    `soxr` `94.48%` EN / `96.04%` VI; `soxr` in the workers stays.
  - `c0_conv` in FP16: passes the 99% gate (`99.19%` EN, `99.60%` VI, `38.75 ms`), but EN's
    `max_lp_diff` was 4× larger (`2.99` vs `0.75`) for only `4.2 ms`/320 s; it stays FP32.
  - Never measured, removed: FP8 on Mimi's transformer, and FlashAttention-2 paths (no env installs
    `flash_attn`).
- `/workspace/envs/cache` keeps `triton` (`box/envs.sh`): `mimi_cuda` and `wav2vec2_cuda` need it
  and fail to import without it, and `torch.compile` always runs (nothing sets `NO_TORCH_COMPILE`).
  `restart.sh cache` uses `--direction both --drop-inputs`.
- CPU: before the slabs and the C Viterbi, a build cost 233 CPU-s (196.32 s user, 37.02 s sys) on
  `libriheavy-large-00012-00103` (24.93 h of Mimi audio, 3,147 rows; `/usr/bin/time -v`,
  `box-61906288/envi_box/prof/build_w14.log`): ~74 CPU-ms a row, ~385× real time a CPU, a ceiling of
  ~5,900× on 15.4 CPUs and ~7,400× on 19.2. The sys time and 7,760,576 minor page faults were a `/dev/shm`
  file a row, which the 32-row slabs replaced. The fast build's steady 6,797–7,384× on 19 CPUs reaches that
  old ceiling, and its own CPU per row is unmeasured: measure it before a box with fewer CPUs.
- YODAS's ~20k h both ways with its noisy `en-vi` copy is ~84k h of Mimi audio to build and ~12k h to
  re-encode.
- Open, from the plan these kernels came from (494ccda):
  - two builds on the card under MPS (or the CTC on its own stream beside Mimi), each on its own shards or
    direction (~6–8 GiB each on the fast path): one's compute-bound wav2vec2 would overlap the other's
    memory-bound SEANet and staging and hide the shard-boundary and start-up gaps. Projected, with FP8 and a
    multi-shard prefetch, ~9,500–12,000× both ways, against the measured ~5,400× steady;
  - the GPU runner in its own process, off the GIL that Triton turns back on: free-threading gave 3,409 →
    3,471× on the H100 ([H100 and H200](#h100-and-h200)).
  Not worth doing: TensorRT for Mimi (its projected 18–24 ms per 320 s is what `FastMimiEncoder` runs) and
  varlen FlashAttention-2 for the CTC (no env installs `flash_attn`; the float mask took the SDPA to 4.52 ms).

## The 40k build on the RTX 5090

Vast 64380350 (RTX 5090 32 GB, capped by its host at 431 W, an 11.52-CPU quota, 58 GiB of RAM, 30 GB of
`/dev/shm`), `tranche.cache build --direction both` on six shards of the 40k sources (yodas_en 0100, yodas2
vi000-00000300 and vi101-00000235, vietspeech train-00005, yodas 0040, yodas_more 0040; 636.5 h of Mimi audio),
inputs local, pushes stubbed, 2026-12-08:

- **6,621× → 7,779×** (346 → 295 s; yodas 0040 110 → 96 s, vietspeech 86 → 75 s), the GPU 95.3% and 95.6% busy
  after start-up at ~422 W, 5.1 → 6.1 of 11.5 CPUs, nothing throttled. Against the old build's shards: 146,174
  rows kept by both, 3 by the old alone and 10 by the new, all at the 0.5 score cut; every rejection in the same
  class; scores up on 50.0% of rows and down on 50.0% (mean +2e-6); text frames 99.98% equal, codebook 0 99.96%.
- Each lever on two windows (504 rows, both directions; yodas_en 0100 and yodas 0040) against stock FP32
  (transformers' wav2vec2, moshi's Mimi, each clip alone):

  | Lever | Window | Against FP32 |
  |---|---:|---|
  | before | 2,750 ms | CTC argmax EN 99.884 / 99.863%, VI 99.977 / 99.983%; Mimi codebook 0 99.789%, all 16 85.31%, SNR 6.6385 dB (FP32's own 6.6365) |
  | `c0_conv` + GroupNorm + GELU fused (`_c0_stats_kernel`, `_c0_norm_gelu_kernel`) | | CTC as before; the kernel matches float64 to FP16 rounding |
  | host-to-device copies on their own stream (`_stage`) | | outputs identical |
  | Mimi's transformer compiled, dynamic shapes (`cuda_mimi`) | 2,375 ms | CTC EN 99.875 / 99.879%, VI 99.976 / 99.986%, worst clip 98.97% (short; one frame is ~1%); Mimi codebook 0 99.786%, all 16 85.12%, SNR 6.6366 dB: near-ties of the eager codes |

  The bar's codebook 0 ≥ 99.8% and worst clip ≥ 99.0% were set on Libriheavy; on these YODAS clips the old
  path itself reads 99.789% and a worst clip of 98.45%. Mimi's compile costs ~9 s once (5 recompiles, all in the
  first 30 s).
- cuDNN attention in the CTC (`sdpa_kernel(..., set_priority=True)`; without it PyTorch picks memory-efficient
  attention for the float mask): 2.2% off a window in a bench that repeats its shapes, but cuDNN builds a plan for
  each new (batch, length), nearly every batch in a build, the GPU idle meanwhile: a trace of three windows found
  542 of 631 ms of idle there, and the build ran 6,847× against 7,402× without it on two shards. The CTC pins
  memory-efficient attention. Judge a lever by the build, not only a window bench.
- Dropped, no gain in the build: `c1` as two strided GEMMs (3.24 ms against cuDNN's 2.90 per 320 s), the
  positional convolution channels-last (2.12 against 2.22 ms a call, under 1% of a window), 640 s batches
  (`CUDA_BATCH_S`: 6,800 against 6,847×), a 0.5 ms GIL switch interval (6,831×; Triton turns the GIL on).
- The build's main thread waits on the GPU thread ~70% of the time, and the GPU thread never waits for a window
  (0.8 s of gaps in 181 s), so the GPU is the limit: what is left is its kernels (a window: CTC EN 293, CTC VI
  260, Mimi 608 ms on yodas 0040).

## H100 and H200

**H200 (2026-11-09, GigaSpeech 2 shards 228–229 rebuilt and compared with their Hub copies):
1,342× → 3,286× real time**, the GPU 92–94% busy at ~640 W (was 66%, ~500 W). Steps, each measured
on the same rows (bench: a 4,094-row window for the models, whole shards for the build):

| Step | Build | Why |
|---|---:|---|
| fp32, encode in the main thread (before) | 1,342× | GPU idle while the main thread planned, unpickled PCM, collected |
| TF32 (`CUDA_TF32`) + encode in a GPU thread, the next window queued | 2,014× | CTC 11.7 → 4.1 s, Mimi 13.8 → 7.9 s a window |
| decode **and** `plan` in the workers, clips through `/dev/shm` (`cache.rows.Planned`) | 2,311× | the pool's one result pipe moved ~1.4 MB a row: ~30 s of main thread a shard |
| pinned double-buffered staging, batch k+1 launched before k is collected | 3,298× | the GPU thread's host work hid behind kernels: a window 16.5 → 12 s |
| `CUDA_BATCH_S` 1,280 → 320 | 3,286× | models alone 11.3 → 10.7 s a window, 27 → 7.4 GiB peak; end to end within noise |

- TF32's effect on the rows: 0.021% of text token frames move (at most 4 frames), no row changes
  its accept/reject; Mimi's first codebook 99.92% equal, residual ones 96–99%. These are near-ties:
  the fp32 decode of TF32 codes is as close to the source as that of fp32 codes (SNR 9.043 against
  9.040 dB on 256 clips). Shards before 2026-11-09 16:40 UTC are fp32, the rest TF32; both are
  valid encodings. The noisy re-encode (`cache.noisy`) took TF32 too on 2026-11-22 ([RTX 5090](#rtx-5090)):
  the box run's noisy shards are TF32 from batch 13 on and fp32 before; its clean shards are all TF32.
- Rejected: bf16 Mimi (half the residual codes rewritten, ~10% faster than TF32); bf16 CTC (slower
  than TF32, 0.43% of token frames moved; for omniASR too, the `en-vi` aligner: 82 s against 65 s
  on GigaSpeech 2 shards 0–1, the H100 SXM, 2026-11-10); `cudnn.benchmark` (no change); `torch.compile` on Mimi:
  at 1,280 s batches it hits `CUDA_ERROR_ILLEGAL_ADDRESS` (64 channels × 30.7M samples, past int32
  indexing), and at 320 s it runs 14% faster but its codes are wrong (19.7% equal, 0.76 dB SNR).
- A run's start costs ~10 s (the first shard's read and window of decodes). Mimi's time is mostly
  its first SEANet layers at 24 kHz (memory-bound convolutions, ELU, pads), CTC's its layers. The
  workers use ~15 ms of CPU a row (decode 8.9, soxr 2.3, Viterbi ~3): the 30-CPU box idles.
- **The en-vi build (omniASR CTC, the Japan H100 SXM, 2026-11-11): 3,101× → 3,471×**, the GPU
  86% → 98% busy. Each step on GigaSpeech 2 shards 0–2 (the speed between the first shard out and
  the last, inputs fetched first, nothing pushed), every shard compared with its Hub copy:

  | Step | Build | Why |
  |---|---:|---|
  | before | 3,101× | in each ~20 s window Mimi held the GPU at 100% for ~10 s, the CTC at 35–85% for ~9 s |
  | a decode job of 32 rows (`DECODE_JOB_ROWS`), an alignment job of a CTC batch (`align_rows`) | 3,344× | a job a row: the main thread 100 → 51 s of CPU, the pool's manager thread 44 → 8 s, all under the GIL the GPU thread needs |
  | the CTC encoder without its host syncs (now `FastWav2Vec2CTC`'s additive mask and pinned frame counts) | 3,409× | a boolean-mask write, the mask's padding check and a blocking mask copy emptied the GPU's queue every CTC batch |
  | free-threaded Python 3.14 (`/workspace/envs/cache`), Mimi's rope eager | 3,471× | no GIL between the GPU thread and the threads feeding it; CTC 91 → 84 s |

  The text timing came out as the old build's own rebuild (the same 8, 11 and 4 token frames moved
  against the Hub copies, every accept and reject alike). Audio codes: 99.95% equal on 3.12, 99.47%
  on 3.14, all from Mimi's rope run eager (the 3.12 `.venv` under `NO_TORCH_COMPILE=1` gives the same
  codes byte for byte; PyAV 19 decodes as 15.1 to subnormals), near-ties as TF32's. Rejected: CTC batches of 1,280 s (3,344×); Triton under `PYTHON_GIL=0` (died
  without a traceback in its first window). The env now keeps Triton for the Blackwell kernels, which
  turns the GIL back on; the decode and Viterbi run in worker processes, so that costs little against
  their gain ([Blackwell kernels](#blackwell-kernels-and-pipeline)). safetensors is built from source.
- These H100 and H200 numbers predate `FastMimiEncoder` and `FastWav2Vec2CTC` (FP16, Triton,
  compiled), measured on the RTX 5090 only ([above](#blackwell-kernels-and-pipeline)):
  profile them on an H100 or H200 before a full run there. Unmeasured: one worker less, as the main
  process used ~1.8 CPUs and 20% of the cgroup's periods throttled. `FastWav2Vec2CTC` rebuilds
  transformers 5.22.1's `Wav2Vec2ForCTC` forward from its modules: check it again on an upgrade.
- Method (the scripts were per session): rebuild whole shards already built and compare them, bench a
  window's models for code equality and decode SNR; judge precision by reconstruction.
- CPU: check the main process is not the one throttled (`/sys/fs/cgroup/cpu.stat`): 25 workers on
  the Japan box's 26.9-CPU quota throttled 14% of the 100 ms periods in bursts (2026-11-07).

