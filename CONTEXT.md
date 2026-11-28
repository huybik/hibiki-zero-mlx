# Hibiki MLX — project context

Last verified: 2026-11-28

## Purpose

Hibiki-Zero simultaneous speech translation, Vietnamese ↔ English in the speaker's voice, from
training to the phone: full-model SFT and GRPO of the 3B on rented GPUs, MLX and Swift runtimes
on Apple Silicon, and small students for the iPhone's Neural Engine. Upstream:
[kyutai-labs/hibiki-zero](https://github.com/kyutai-labs/hibiki-zero),
[paper](https://arxiv.org/abs/2602.11072).

## Map

```text
training/ (CUDA boxes; the Mac voices and publishes the EN-VI dataset and can build caches in MLX)
  EN-VI dataset ─► en_vi_dataset/{tts,publish} ─► HF common-vi-en
  real-Vietnamese tranche ─► tranche/{ingest,translate,voice,cache} on the box ─► HF tranche repos
  ─► cache/ (one grounded cache build, MLX or CUDA; en_speech, noisy, publish) ─► HF cache repo
  ─► finetune/ (train, grpo, eval) via h100.sh or tranche/box/*.sh ─► runs/, HF recovery repo
  ─► student/ (cut and train the phone students)
inference/ (Apple Silicon)
  checkpoint ─► tools/convert_mlx ─► weights/ ─► main.py, hibiki_mlx/ (MLX), macos/ app, tools/gate
  student ─► tools/export_lm_coreml, Mimi ─► tools/export_mimi_coreml ─► swift/ (Core ML LM, iOS)
```

- `training/`: `h100.sh`, shared `paths.py`, `hub.py`, `decode_attention.py`, and the packages
  above plus `audio/` (decode, augment, Kaldi features) and `vi_tokenizer/`. Modules run from the
  repo root as `python -m training.<package>.<module>`; each docstring says what it does and how
  to run it (`cache/`, `en_vi_dataset/` and `finetune/` also have READMEs).
- `inference/`: `main.py`, `hibiki_mlx/` (its LM in `lm/`, vendored from moshi-mlx), `tools/`
  (`python -m inference.tools.<tool>`), `macos/`, `swift/`.
- `docs/`: the pod guide (`finetune.md`), the technical report, the vision, and these notes.
- Gitignored: `weights/`, `data/` (pairs, caches), `runs/`, `translations/`.

## Where things stand

- The teacher is GRPO update 1,400 of the two-way 3B (`release/twoway_grpo1400/`, 6 bits in MLX):
  mean chrF 45.48 over the 11 test sets, FLEURS end offset 0.9 s VI→EN and 1.4 s EN→VI
  ([grpo](docs/agent-memory/grpo.md#running)); how it got there:
  [real-vi-tranche](docs/agent-memory/real-vi-tranche.md#sft-results),
  [two-way](docs/agent-memory/two-way.md#two-way-run). It still writes some quiet, conversational
  English in English ([two-way](docs/agent-memory/two-way.md#wrong-language)).
- The phone runs the slices student, 6-bit Core ML (`release/student_slices_coreml6/`), in Speech
  Live; wider slices are on trial for its voice
  ([phone-student](docs/agent-memory/phone-student.md#which-student-ships)).
- The teacher's next round has run its gates; the data gate failed on quiet clips and the full
  SFT waits for the user ([teacher-next](docs/agent-memory/teacher-next.md)). The YODAS pilot showed
  no gain, and the user decides on the tranche's scale-up
  ([tranche-yodas](docs/agent-memory/tranche-yodas.md#pilot-results)).

## Essential invariants

- Profile and optimize every job before its full run, never during it: time each stage on a few
  shards, profile a few steps' GPU kernels (`torch.profiler`: stage times hid generation's
  whole-cache attention through 1,600 GRPO updates; user, 2026-11-25), sample `nvidia-smi`, know
  the CPU budget (`/sys/fs/cgroup/cpu.max`, not `nproc`), and compare variants on the same rows by
  throughput per GPU-hour. A busy GPU is no proof (user, 2026-11-08: "we didn't optimize voicing
  enough and wasted lot's of time and money") →
  [cache-speed-cuda](docs/agent-memory/cache-speed-cuda.md#judging-a-lever).
- One implementation per job: every grounded cache runs Mimi and wav2vec2 through
  `training/cache/build.py`. Before adding a device, model or speed lever, find where that model
  already runs (`MimiEncoder`, `get_mimi`, `Wav2Vec2`) and extend it →
  [cache-build](docs/agent-memory/cache-build.md).
- Record every validation and test in full (each set's chrF, BLEU, End Offset, length ratio,
  health, LAAL when run, with model, update, seed and date), and copy raw outputs off a box
  before it ends to `/Volumes/data/hibiki-zero-evals/` (user, 2026-11-15) →
  [sft-evaluation](docs/agent-memory/sft-evaluation.md#recording-results).
- Never print, log or commit `.env` values (`HF_TOKEN`, `HF_TOKEN_AN`, `MDC_API_KEY`, the Gemini
  and OpenRouter keys) → [environment](docs/agent-memory/environment.md).
- Data generation, training and evaluation run on the rented CUDA box. The user games on the Mac:
  local runs stay small, single-process and under `nice -n 19`, subagents too; overnight (UTC+7) it
  may take a share of a box job sized to finish by morning (user, 2026-11-04). The next two-way
  run's EN→VI data is the exception, built on the Mac (user, 2026-11-21) →
  [envi-data](docs/agent-memory/envi-data.md).
- Use the newest version of any third-party model (ASR, TTS, LLM, aligner) (user, 2026-11-04).
- Runs start only through `training/h100.sh run` (SFT) or `h100.sh grpo`, which tie a run to its
  commit and HF recovery prefix, and resume only from the newest complete model and optimizer
  pair of the same run → [sft-recovery](docs/agent-memory/sft-recovery.md).
- Cache rows are `[33, T]`: text, 16 target codebooks, 16 source codebooks (`vi-en` or `en-vi`),
  with fixed EOS and -1 positions; the trainer joins rows into streams and never rewrites a cache
  → [sft-data-caches](docs/agent-memory/sft-data-caches.md).
- Source audio reaches Mimi only through the input level stage (`hibiki_mlx/level.py`, Swift's
  `Audio.Leveller`, `eval_rows.read_source`): the model translates quiet speech worse, under
  −35 dBFS often not at all. Caches are coded without it (their sources are loud) →
  [sft-evaluation](docs/agent-memory/sft-evaluation.md#input-level).
- In MLX, give each thread its own `rustymimi.Tokenizer`, pass NumPy arrays between threads, and
  `mx.compile` only functions that see a few fixed shapes (a new shape per call grew wav2vec2 to
  61 GB) → [mlx-inference](docs/agent-memory/mlx-inference.md#memory).
- A model directory's `config.json` names its MLX weights (`moshi_name`), tokenizer, sampling
  (`lm_gen_config`) and per-layer `quantization`, loaded strictly by both runtimes; a Core ML LM
  (`lm_coreml`) runs only in Swift. The gate feeds files as training's evaluation does →
  [mlx-inference](docs/agent-memory/mlx-inference.md#model-directories).

## Topic Index

| Working on… | Note | Main paths |
|---|---|---|
| **Inference** | | |
| MLX runtime, conversion, quantization, gate, macOS app | [mlx-inference](docs/agent-memory/mlx-inference.md) | `inference/` but `swift/` |
| Swift runtime, iOS bench app, on-device tests | [swift-runtime](docs/agent-memory/swift-runtime.md) | `inference/swift/` |
| Mimi on the Neural Engine | [mimi-npu](docs/agent-memory/mimi-npu.md) | `inference/tools/{mimi_step,export_mimi_coreml}.py` |
| A student's LM on the Neural Engine | [lm-npu](docs/agent-memory/lm-npu.md) | `inference/tools/{lm_step,export_lm_coreml}.py`, `NeuralLM.swift` |
| **Training** | | |
| SFT trainer: streams, defaults, objective, schedules | [sft-training](docs/agent-memory/sft-training.md) | `training/finetune/` |
| Launcher, checkpoints, resume, HF recovery sync | [sft-recovery](docs/agent-memory/sft-recovery.md) | `training/h100.sh`, `finetune/{checkpoints,hf_sync,run_files}.py` |
| Evaluation, checkpoint choice, eval sets, the level stage | [sft-evaluation](docs/agent-memory/sft-evaluation.md) | `finetune/{eval,validate,eval_rows,generation,metrics,eval_sets}.py` |
| Voice scores of decoded translations | [voice-scores](docs/agent-memory/voice-scores.md) | `finetune/voice_scores.py`, `audio/kaldi.py` |
| GRPO: rollouts, rewards, update, launcher | [grpo](docs/agent-memory/grpo.md) | `finetune/grpo*.py`, `finetune/rewards.py`, `box/grpo_launch.sh` |
| On-policy distillation in GRPO | [on-policy-distillation](docs/agent-memory/on-policy-distillation.md) | `finetune/grpo_objective.py` |
| Exposure bias, scheduled sampling, anchored GRPO | [exposure-bias](docs/agent-memory/exposure-bias.md), [exposure-bias-runs](docs/agent-memory/exposure-bias-runs.md) | `grpo.py --teacher-weight` |
| SFT speed on the H100, choosing a pod | [sft-speed](docs/agent-memory/sft-speed.md) | `finetune/lm_training.py` |
| Training on a 32 GB RTX 5090 | [sft-speed-5090](docs/agent-memory/sft-speed-5090.md) | `finetune/{bf16_adamw,fp8_linear}.py` |
| Two-way speech, its run, the wrong-language problem | [two-way](docs/agent-memory/two-way.md) | `--direction`, `cache/rows.py`, `finetune/{rows,streams}.py` |
| Vietnamese tokenizer swap | [vi-tokenizer](docs/agent-memory/vi-tokenizer.md) | `training/vi_tokenizer/` |
| The 3B teacher's next round | [teacher-next](docs/agent-memory/teacher-next.md) | `finetune/train.py`, `box/grpo_launch.sh` |
| **Phone students** | | |
| Any phone student: which ships, cut, distillation, on-policy, 6-bit, export, Speech Live | [phone-student](docs/agent-memory/phone-student.md) | `training/student/{cut,palettize}.py`, `box/test_sets.sh` |
| The parallel-heads student and its runs | [student-heads](docs/agent-memory/student-heads.md) | `training/student/heads.py`, `runs/both_heads_z*` |
| The slices student: design, recipe, speed | [student-slices](docs/agent-memory/student-slices.md) | `training/student/slices.py`, `restart.sh student-slices*`, `hibiki_mlx/lm/lm.py` |
| The slices runs, release, voice, wide slices | [slices-runs](docs/agent-memory/slices-runs.md) | `runs/both_slices_z`, `release/student_slices_coreml6` |
| **Data** | | |
| Every grounded cache build, MLX or CUDA | [cache-build](docs/agent-memory/cache-build.md) | `training/cache/`, `audio/decode.py` |
| Cache builds on a GPU: levers, memory, speed | [cache-speed-cuda](docs/agent-memory/cache-speed-cuda.md) | `cache/{cuda,mimi_cuda,wav2vec2_cuda}.py` |
| The EN-VI dataset's caches, publishing, row layout | [sft-data-caches](docs/agent-memory/sft-data-caches.md) | `cache/{en_speech,publish}.py`, `training/paths.py` |
| Noisy source and the noisy caches | [noisy-source](docs/agent-memory/noisy-source.md) | `audio/augment.py`, `cache/noisy.py`, `finetune/rooms.py` |
| The next two-way run's EN→VI data, built on the Mac | [envi-data](docs/agent-memory/envi-data.md) | `/Volumes/data/datasets/envi_mac/` |
| The EN-VI speech dataset | [en-vi-speech-dataset](docs/agent-memory/en-vi-speech-dataset.md) | `en_vi_dataset/publish.py`, `anquachdev/common-vi-en` |
| English read speech (Common Voice, Libriheavy) | [en-speech-corpus](docs/agent-memory/en-speech-corpus.md) | `/Volumes/data/datasets/en_vi_speech` |
| EN→VI transcript translation | [en-vi-translation](docs/agent-memory/en-vi-translation.md) | `/Volumes/data/datasets/en_speech_vi_text` |
| Vietnamese TTS in MLX (the EN-VI dataset) | [vi-tts](docs/agent-memory/vi-tts.md) | `en_vi_dataset/{tts,vieneu_mlx}.py` |
| The real-Vietnamese tranche, its SFT results | [real-vi-tranche](docs/agent-memory/real-vi-tranche.md) | `tranche/{repo,ingest,filters,asr}.py` |
| The tranche's VI→EN translation on the box | [tranche-translate](docs/agent-memory/tranche-translate.md) | `tranche/translate.py`, the `mt` env |
| VieNeu TTS on the box, the ASR check | [tranche-tts](docs/agent-memory/tranche-tts.md) | `tranche/{voice,asr}.py`, `tranche/vieneu/`, `training/decode_attention.py` |
| YODAS3's Vietnamese, its pilot | [tranche-yodas](docs/agent-memory/tranche-yodas.md) | `tranche/yodas.py` |
| The tranche's caches and row gates | [tranche-cache](docs/agent-memory/tranche-cache.md) | `tranche/cache.py` |
| Box bring-up, job order, the launchers | [tranche-box](docs/agent-memory/tranche-box.md) | `training/tranche/box/` |
| Vietnamese speech corpora | [vi-corpora](docs/agent-memory/vi-corpora.md) | `tranche/repo.py` (`SOURCES`) |
| **Other** | | |
| Python, secrets, storage, pushing | [environment](docs/agent-memory/environment.md) | `.env`, `weights/`, `/Volumes/data` |
| The pod guide, the technical report, the vision | [docs-and-plans](docs/agent-memory/docs-and-plans.md) | `docs/` |

## Canonical resources

- Upstream model: https://huggingface.co/kyutai/hibiki-zero-3b-pytorch-bf16
- Run recovery repo (`HIBIKI_HF_REPO`): https://huggingface.co/huybik/hibiki-zero-vi-full-sft;
  its `release/twoway_grpo1400/` is the shipping two-way model, and `release/student_heads_coreml6/`
  and `release/student_slices_coreml6/` the phone students in Core ML, each with a card.
- Training caches: https://huggingface.co/datasets/huybik/hibiki-zero-vi-full-sft
- EN-VI speech and text pairs: https://huggingface.co/datasets/anquachdev/common-vi-en
- Real-Vietnamese tranche: https://huggingface.co/datasets/anquachdev/en-vi-speech-20k (public,
  gated; with PhoMT's pairs) and its caches, https://huggingface.co/datasets/anquachdev/mimi-en-vi-speech-20k
  (gated). The first tranche's private repos `huybik/hibiki-zero-vi-real{,-restricted}` are never public.

## Maintaining context

- This file orients; `docs/agent-memory/<topic>.md` holds one note per job, read when work
  touches its paths. Together they replace each agent's local memory: save there what you would
  have saved locally.
- Record current facts checked against the code, and how to work (decisions, feedback) with the
  reason; no history (git has it). One owner per fact: link instead of copying. A note owns a
  job, not a file, and lists every path doing it.
- Update the owning note in the same commit as the change; a new subject gets a note and an index
  row. Keep this file near 1,500 words (update `Last verified` when you change it) and each note
  under 300 lines, opening with `Read when touching …`, a link back here and its sections.
