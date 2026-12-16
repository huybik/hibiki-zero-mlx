# Live Speech — project context

Last verified: 2026-12-14

## Purpose

Hibiki-Zero simultaneous speech translation, Vietnamese ↔ English in the speaker's voice, from
training to the phone: full-model SFT and GRPO of the 3B on rented GPUs, MLX and Swift runtimes
on Apple Silicon, and small students for the iPhone's Neural Engine. Upstream:
[kyutai-labs/hibiki-zero](https://github.com/kyutai-labs/hibiki-zero),
[paper](https://arxiv.org/abs/2602.11072).

## Map

Three roots, each a `core/` (the framework its features share) and one folder per feature. A feature imports
only itself and the core folders, never another feature; training's core may use inference's (the level stage),
never the reverse (user, 2026-12-14: "one folder per feature, strict import bans"). `lint-imports` checks it (the
contract in `pyproject.toml`, a pre-commit hook): code two features need moves into a core, and a new feature
folder joins the contract's list. Every folder holding Python has an `__init__.py`: a regular package is found in one
checkout only, so a worktree never runs the editable install's copy of a module it lacks.

```text
training/ (CUDA boxes; the Mac voices and publishes the EN-VI dataset and can build caches in MLX)
  core/  paths, hub; audio/ (decode, augment, measures); model/ (the LM, its students' parts, the direction
         toggle, losses, kernels); data/ (cache manifests, fetch, rows, streams, rooms, word timing, the tranche
         repos' layout and filters); run/ (checkpoints, HF recovery sync); scoring/ (eval rows, generation,
         metrics, voice scores)
  EN-VI dataset ─► en_vi_dataset/{tts,publish} ─► HF common-vi-en
  real-Vietnamese tranche ─► tranche/{ingest,clean,translate,voice} on the box ─► HF tranche repos; eval_sets
  ─► cache/ (one grounded cache build, MLX or CUDA; en_speech, tranche, noisy, publish) ─► HF cache repo
  ─► curation/ (the rows each direction leaves out) ─► sft/ (train, validate) ─► grpo/ ─► eval/
       launched by launch/ (h100.sh; box/*.sh on the box; cloud/ on Modal and HF Jobs) ─► runs/, HF recovery repo
  ─► student/ (cut the phone students, snap them onto their palettization); vi_tokenizer/
inference/ (Apple Silicon)
  core/  the MLX runtime: model loading, file and mic modes, level stage, voice gate, echo, primers, lm/, assets/
  checkpoint ─► convert/convert_mlx ─► weights/ ─► translate/main.py (MLX), macos/ app, gate/ (gate, bench)
  student ─► coreml/export_lm_coreml, Mimi ─► coreml/export_mimi_coreml ─► swift/ (Core ML LM, iOS)
  student, teacher ─► onevoice-ai-challenge's ONNX + AI Hub w8/w4a16 build ─► app/android (Snapdragon NPU)
app/ (Speech Live) ─► ios/ (iPhone and Mac), android/, vad/ (the Silero weights both apps load)
```

- Run Python from the repo root as `python -m <root>.<feature>.<module>` (`python -m training.sft.train`,
  `python -m inference.translate.main`); each docstring says what it does and how to run it. `pip install -e .`
  puts the repo root on the path for the MLX runtime's environment.
- `app/`: Speech Live for iPhone and Mac (`ios/`) and for Android (`android/`), the one place for the
  apps' code. They moved back from onevoice-ai-challenge (user, 2026-12-14: "move the macapp, phone app,
  android app etc back to my own code repo hibiki zero. leave only old version there"), which keeps them as
  of its `c596c0f` and keeps An Quach's phone graph build (`scripts/`, `hz/`, `snapdragon/`): it is private
  and An's, so it stays there. The repository was hibiki-zero-mlx until it became live-speech the same day.
- `docs/`: the pod guide (`finetune.md`), the technical report, the vision, and these notes.
- Gitignored: `weights/`, `data/` (pairs, caches), `runs/`, `translations/`.

## Where things stand

- The teacher is "40k" (`release/40k/`, user, 2026-12-12): `grpo_40k`'s update 1,800, the 3B from upstream on the
  40k data with the direction toggle; mean chrF 46.75 over the 11 test sets against the previous teacher's 45.44
  ([cloud-sft](docs/agent-memory/cloud-sft.md#runs)). The previous, GRPO update 1,400 of the two-way 3B
  (`release/twoway_grpo1400/`), guessed the direction from the voice and wrote some quiet, conversational English in
  English ([two-way](docs/agent-memory/two-way.md#wrong-language)); the phone apps still run it and its students.
- The phone runs the depformer student (GRPO update 2,000) in 6-bit Core ML
  (`release/student_grpo2000_coreml6/`) in Speech Live; the heads and slices students' releases
  moved to the Hub's `archive/`, out of the app's list
  ([phone-student](docs/agent-memory/phone-student.md#which-student-ships)). The whole 3B runs
  on the Neural Engine too, for the user's coming iPhone 18 Pro (`release/twoway_grpo1400_coreml6/`;
  on the A15 it loads but takes ~123 ms a frame: [lm-npu](docs/agent-memory/lm-npu.md#the-3b)). The 40k at 4 bits
  after QAT (`release/upstream40k_qat6000_coreml4/`, 750 KV slots, the counting top-k) takes ~78 ms there rested,
  88–99 once the phone throttles ([qat-3b](docs/agent-memory/qat-3b.md#on-the-a15)).
- The next teacher trains from upstream's 3B on the curated data, by `docs/upstream_3b_plan/` (refreshed 2026-12-11
  with the clean-start phone student and 4-bit QAT plans), real speech in both ways, its direction a toggle the user
  sets ([upstream-sft](docs/agent-memory/upstream-sft.md)); the round planned from `twoway_final`
  ([teacher-next](docs/agent-memory/teacher-next.md)) is not run. The 40k caches (done 2026-12-09,
  [data-40k](docs/agent-memory/data-40k.md#state)) and Tier 1 (`curation-40k.parquet`,
  [curation](docs/agent-memory/curation.md#the-40k-caches)) trained `upstream_40k_rep` to its plateau at step 171,000
  ([cloud-sft](docs/agent-memory/cloud-sft.md#runs)); `curation_decay.parquet` is built ([decay-data](docs/agent-memory/decay-data.md))
  and `upstream_40k_decay` trained from it (2026-12-11); anchored GRPO from its final (`grpo_40k`, 2026-12-12) chose
  update 1,800 (FLEURS dev pair 44.81 → 47.09; the 11 test sets 46.75 against `grpo1400`'s 45.44, one short-turn
  latency gate missed by 0.2 s: [cloud-sft](docs/agent-memory/cloud-sft.md#runs)), released as `release/40k/`. Its
  clean-start phone student trains on Colab ([student-40k](docs/agent-memory/student-40k.md)), then 4-bit QAT
  ([04_phone_student](docs/upstream_3b_plan/04_phone_student.md), [05_3b_on_phone](docs/upstream_3b_plan/05_3b_on_phone.md)).

## Essential invariants

- Profile and optimize every job before its full run, never during it, until its costliest
  resource stays busy (the first noisy encode ran ~3 h with its GPU idle half the time): time each
  stage on a few shards, profile a few steps' GPU kernels (`torch.profiler`: stage times hid
  generation's whole-cache attention through 1,600 GRPO updates; user, 2026-11-25), sample
  `nvidia-smi` every 0.5 s, know the CPU budget (`/sys/fs/cgroup/cpu.max`, not `nproc`), and judge
  variants on the same rows by throughput per GPU-hour beside the box's other jobs. A busy GPU is
  no proof: voicing read ~94% busy while changes still sped it up (user, 2026-11-08: "we didn't
  optimize voicing enough and wasted lot's of time and money") →
  [grpo-speed](docs/agent-memory/grpo-speed.md),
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
- Data generation, training and evaluation run on the rented CUDA box, written for CUDA; the Mac
  keeps the MLX inference work. The user games on the Mac:
  local runs stay small, single-process and under `nice -n 19`, subagents too; overnight (UTC+7) it
  may take a share of a box job sized to finish by morning (user, 2026-11-04). The next two-way
  run's EN→VI data is the exception, built on the Mac (user, 2026-11-21) →
  [envi-data](docs/agent-memory/envi-data.md).
- Use the newest version of any third-party model (user, 2026-11-04).
- Runs start only through `training/launch/h100.sh run` (SFT) or `h100.sh grpo`, which tie a run to its
  commit and HF recovery prefix, and resume only from the newest complete model and optimizer
  pair of the same run → [sft-recovery](docs/agent-memory/sft-recovery.md).
- Cache rows are `[33, T]` (text, 16 target and 16 source codebooks, fixed EOS and -1 positions);
  the trainer joins rows into streams and never rewrites a cache → [sft-data-caches](docs/agent-memory/sft-data-caches.md).
  Runs stream caches from the Hub, never waiting on a whole download (user, 2026-12-09) →
  [cache-streaming](docs/agent-memory/cache-streaming.md).
- Source audio reaches Mimi only through the input level stage (`inference/core/level.py`, Swift's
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
- When a run, evaluation or decision ends, add it to Connect's research record as well as its
  note: the notes hold the current state, the record the project's history and its map →
  [research-record](docs/agent-memory/research-record.md).

## Topic Index

| Working on… | Note | Main paths |
|---|---|---|
| **Inference** | | |
| MLX runtime, conversion, quantization, gate, macOS app | [mlx-inference](docs/agent-memory/mlx-inference.md) | `inference/` but `swift/` |
| The MLX bundles shipped, why 6 bits, their gates; the 40k's 6-bit builds for MLX and Core ML | [mlx-releases](docs/agent-memory/mlx-releases.md) | the Hub's `release/*_mlx_q6`, `release/upstream40k_*` |
| Swift runtime, iOS bench app, on-device tests | [swift-runtime](docs/agent-memory/swift-runtime.md) | `inference/swift/` |
| Mimi on the Neural Engine | [mimi-npu](docs/agent-memory/mimi-npu.md) | `inference/coreml/{mimi_step,export_mimi_coreml}.py` |
| A student's LM or the 3B on the Neural Engine | [lm-npu](docs/agent-memory/lm-npu.md) | `inference/coreml/{lm_step,export_lm_coreml}.py` |
| The 3B at 4 bits for the phone: its QAT runs, the export's palettization check | [qat-3b](docs/agent-memory/qat-3b.md) | `box.py` `qat4_3b*`, `inference/coreml/coreml.py` |
| Speech Live for Android: the student and the 3B on Snapdragon NPUs | [android-app](docs/agent-memory/android-app.md) | `app/android/` |
| **Training** | | |
| SFT trainer: streams, defaults, objective, schedules | [sft-training](docs/agent-memory/sft-training.md) | `training/sft/`, `core/data/`, `core/model/` |
| Caches as Hub folders: manifests, codes fetched as a run goes, a run's disk | [cache-streaming](docs/agent-memory/cache-streaming.md) | `core/data/{manifest,fetch}.py` |
| Launcher, checkpoints, resume, HF recovery sync | [sft-recovery](docs/agent-memory/sft-recovery.md) | `launch/h100.sh`, `core/run/` |
| Evaluation, checkpoint choice, eval sets, the level stage | [sft-evaluation](docs/agent-memory/sft-evaluation.md) | `eval/`, `sft/validate.py`, `core/scoring/`, `tranche/eval_sets.py` |
| Voice scores of decoded translations | [voice-scores](docs/agent-memory/voice-scores.md) | `core/scoring/voice_scores.py`, `core/audio/{kaldi,hnr}.py` |
| GRPO: rollouts, rewards, update, launcher | [grpo](docs/agent-memory/grpo.md) | `training/grpo/` |
| GRPO's speed: sizes, profiles, the bench on Modal's H200 | [grpo-speed](docs/agent-memory/grpo-speed.md) | `grpo_profile.py`, `box.py grpo-bench` |
| On-policy distillation in GRPO | [on-policy-distillation](docs/agent-memory/on-policy-distillation.md) | `grpo/grpo_objective.py` |
| Exposure bias, scheduled sampling, anchored GRPO | [exposure-bias](docs/agent-memory/exposure-bias.md), [exposure-bias-runs](docs/agent-memory/exposure-bias-runs.md) | `grpo.py --teacher-weight` |
| SFT speed on the H100, choosing a pod | [sft-speed](docs/agent-memory/sft-speed.md) | `core/model/lm_training.py` |
| The 3B's SFT on Modal and HF Jobs, the phone student's on Colab: the Halo credits, launchers, bench, the 40k run | [cloud-sft](docs/agent-memory/cloud-sft.md) | `training/launch/cloud/`, `h100.sh install` |
| Short turns (1–5 s sentences): their share in training, Tier 2's voice bar, the short validation sets | [short-turns](docs/agent-memory/short-turns.md) | `--single-row-share`, `curate_audio.py --under-s`, `eval_sets.py` |
| Training on a 32 GB RTX 5090 | [sft-speed-5090](docs/agent-memory/sft-speed-5090.md) | `core/model/{bf16_adamw,fp8_linear}.py` |
| Two-way speech, its run, the wrong-language problem | [two-way](docs/agent-memory/two-way.md) | `--direction`, `cache/rows.py`, `core/data/{rows,streams}.py` |
| Vietnamese tokenizer swap | [vi-tokenizer](docs/agent-memory/vi-tokenizer.md) | `training/vi_tokenizer/` |
| The 3B teacher's next round | [teacher-next](docs/agent-memory/teacher-next.md) | `restart.sh`, `grpo_launch.sh` |
| The 3B from upstream on the curated data: its run and when it ends, the direction toggle and its repeat rows, its GRPO, the H100's speed, its box | [upstream-sft](docs/agent-memory/upstream-sft.md) | `restart.sh upstream-*`, `upstream_grpo.sh`, `training/core/model/direction.py` |
| **Phone students** | | |
| Any phone student: which ships, cut, distillation, on-policy, 6-bit, export | [phone-student](docs/agent-memory/phone-student.md) | `student/{cut,cut_slices,snap}.py`, `core/model/{heads,slices,palettize}.py` |
| Speech Live, the iPhone app: its voice gate, turn ending, headphones | [speech-live](docs/agent-memory/speech-live.md) | `app/ios/` |
| Speech Live on the Mac: its audio devices and echo removal, Settings, replaying its turn loop | [speech-live-mac](docs/agent-memory/speech-live-mac.md) | `app/ios/SpeechLive/AudioDevices.swift` |
| The parallel-heads student and its runs | [student-heads](docs/agent-memory/student-heads.md) | `core/model/heads.py` |
| The slices student: design, recipe, speed | [student-slices](docs/agent-memory/student-slices.md) | `core/model/slices.py`, `restart.sh` |
| The slices runs, release, voice, wide slices | [slices-runs](docs/agent-memory/slices-runs.md) | `runs/both_slices_z` |
| The 40k teacher's clean-start student: its cut, Stage 1 on Colab | [student-40k](docs/agent-memory/student-40k.md) | `box.py` `student_40k*` |
| **Data** | | |
| Every grounded cache build, MLX or CUDA | [cache-build](docs/agent-memory/cache-build.md) | `training/cache/`, `core/audio/decode.py` |
| Cache builds on a GPU: levers, memory, speed | [cache-speed-cuda](docs/agent-memory/cache-speed-cuda.md) | `cache/{cuda,wav2vec2_cuda}.py`, `core/model/mimi_cuda.py` |
| The EN-VI dataset's caches, publishing, row layout | [sft-data-caches](docs/agent-memory/sft-data-caches.md) | `cache/{en_speech,publish}.py`, `training/core/paths.py` |
| Noisy source and the noisy caches | [noisy-source](docs/agent-memory/noisy-source.md) | `core/audio/augment.py`, `cache/noisy.py`, `core/data/rooms.py` |
| The next two-way run's EN→VI data, built on the Mac | [envi-data](docs/agent-memory/envi-data.md) | `/Volumes/data/datasets/envi_mac/` |
| The EN-VI speech dataset | [en-vi-speech-dataset](docs/agent-memory/en-vi-speech-dataset.md) | `en_vi_dataset/publish.py` |
| English read speech (Common Voice, Libriheavy) | [en-speech-corpus](docs/agent-memory/en-speech-corpus.md) | `/Volumes/data/datasets/en_vi_speech` |
| EN→VI transcript translation | [en-vi-translation](docs/agent-memory/en-vi-translation.md) | `/Volumes/data/datasets/en_speech_vi_text` |
| Vietnamese TTS in MLX (the EN-VI dataset) | [vi-tts](docs/agent-memory/vi-tts.md) | `en_vi_dataset/{tts,vieneu_mlx}.py` |
| The real-Vietnamese tranche, its SFT results | [real-vi-tranche](docs/agent-memory/real-vi-tranche.md) | `tranche/{ingest,asr}.py`, `core/data/{repo,filters}.py` |
| The box's translation: the tranche VI→EN, `--direction en-vi` | [tranche-translate](docs/agent-memory/tranche-translate.md) | `tranche/translate.py`, the `mt` env |
| VieNeu TTS on the box, the ASR check | [tranche-tts](docs/agent-memory/tranche-tts.md) | `tranche/{voice,asr}.py`, `tranche/vieneu/` |
| Optimizing VieNeu: its bench, levers, what is open | [vieneu-speed](docs/agent-memory/vieneu-speed.md) | `tranche/vieneu/`, `decode_attention.py` |
| YODAS3's Vietnamese and English ingest, the pilot | [tranche-yodas](docs/agent-memory/tranche-yodas.md) | `tranche/yodas.py` |
| The 40k-hour generation: sources, sizes, YODAS2's cutter, state | [data-40k](docs/agent-memory/data-40k.md) | `tranche/yodas2.py` |
| The tranche's caches and row gates | [tranche-cache](docs/agent-memory/tranche-cache.md) | `cache/tranche.py` |
| Box bring-up, job order, the launchers | [tranche-box](docs/agent-memory/tranche-box.md) | `training/launch/box/` |
| Vietnamese speech corpora | [vi-corpora](docs/agent-memory/vi-corpora.md) | `core/data/repo.py` (`SOURCES`) |
| Curation: the rows each direction leaves out, the audio measures | [curation](docs/agent-memory/curation.md) | `training/curation/`, `core/audio/bandwidth.py` |
| A decay's data when it starts before its epoch ends: the unseen rows, the scan on Modal | [decay-data](docs/agent-memory/decay-data.md) | `curate.py decay`, `modal_app.py::measure` |
| **Other** | | |
| Python, secrets, storage, pushing | [environment](docs/agent-memory/environment.md) | `.env`, `/Volumes/data` |
| The pod guide, the technical report, the vision | [docs-and-plans](docs/agent-memory/docs-and-plans.md) | `docs/` |
| Connect's research record (Research Crafter): where it lives, adding a result | [research-record](docs/agent-memory/research-record.md) | connect's `research/` |

## Canonical resources

- Upstream model: https://huggingface.co/kyutai/hibiki-zero-3b-pytorch-bf16
- Run recovery repo (`HIBIKI_HF_REPO`): https://huggingface.co/huybik/hibiki-zero-vi-full-sft;
  its `release/40k/` is the teacher (the direction toggle), `release/twoway_grpo1400/` the two-way model the apps
  run, `release/student_grpo2000_coreml6/` the phone student in Core ML, `release/twoway_grpo1400_coreml6/` the 3B
  in Core ML and `release/upstream40k_qat6000_coreml4/` the 40k after 4-bit QAT in Core ML, each with a card;
  `archive/` holds releases taken out of Speech Live's list.
- Training caches: https://huggingface.co/datasets/huybik/hibiki-zero-vi-full-sft
- EN-VI speech and text pairs: https://huggingface.co/datasets/anquachdev/common-vi-en
- Real-Vietnamese tranche: https://huggingface.co/datasets/anquachdev/en-vi-speech-20k (gated,
  with PhoMT's pairs) and its caches, https://huggingface.co/datasets/anquachdev/mimi-en-vi-speech-20k;
  `huybik/hibiki-zero-vi-real{,-restricted}` stay private.

## Maintaining context

- This file orients; `docs/agent-memory/<topic>.md` holds one note per job, read when work
  touches its paths. Together they replace each agent's local memory: save there what you would
  have saved locally.
- Record current facts checked against the code, and how to work (decisions, feedback) with the
  reason; no history (git has it). One owner per fact: link instead of copying. A note owns a
  job, not a file, and lists every path doing it.
- Update the owning note in the same commit as the change; a new subject gets a note and an index
  row. Change this file only when orientation, an invariant or the index changes, and update
  `Last verified` then. Keep it under ~1,500 words and each note under 300 lines: split a subject
  into a new note before it grows past that. Each note opens with `Read when touching …`, a link
  back here and its sections.
