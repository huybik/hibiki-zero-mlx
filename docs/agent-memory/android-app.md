# Speech Live for Android

Read when touching `inference/android/` (the Android app, its C++ engine, its models per chip) or
when building the 3B for a Snapdragon NPU.
Back to [CONTEXT.md](../../CONTEXT.md) · [Layout](#layout) · [Models per chip](#models-per-chip) ·
[The 8 Gen 1 build](#the-8-gen-1-build) · [Device test](#device-test)

## Layout

- The Android counterpart of Speech Live for iPhone (onevoice-ai-challenge `apps/ios/SpeechLive`,
  which runs the slices student, [phone-student](phone-student.md)). It runs the two-way 3B
  (`release/twoway_grpo1400/`) instead, w8a16 on the Hexagon NPU through ONNX Runtime's QNN
  execution provider (`onnxruntime-android-qnn` 1.29.0, `qnn-runtime` 2.50.0). Kotlin and Jetpack
  Compose, package `com.huybik.speechlive`; build commands and the file map in its
  [README](../../inference/android/README.md).
- `app/src/main/cpp/engine.h` is a cut copy of An Quach's `snapdragon/hz_engine.h` (onevoice-ai-challenge
  commit `abea4df`), `hz_config.h` copied unchanged: 9 graphs a frame (Mimi encoder, 5 temporal
  parts, 2 depformer chunks, Mimi decoder), the embedding tables read once at load, text sampled at
  0.8 / top-k 250 as `lm_gen_config` says. AI Hub renames outputs `output_<i>`; the engine sorts them.
- The app follows the iPhone app's behaviour and look, port by port: the turn-based `Interpreter`,
  the Silero gate (`VoiceGate.kt`, equal to Python silero-vad to 1.1e-6), the level stage at the
  iPhone's -20 dBFS target (`Audio.kt` `Leveller`), the 7.6 kHz input low-pass, the call-mode
  audio with echo removal and the doubling playback lead (`AudioIO.kt`; a chunk counts as gone
  when the mixer takes it, `playbackHeadPosition`, as iOS's `.dataRendered`), the session WAVs and
  `.jsonl` log (step, turn and level records with CPU time; `SessionFiles.kt`).
- Lighter UI while the model runs, as iOS commit `13b3d13`: each part of `MainScreen` reads only
  the state it shows; the orb and the wave strip draw from a 30 fps clock read in the draw phase
  (`Controls.kt` `timeline`), paused while still; running surfaces are flat panels.

## Models per chip

- A model is `Android/data/com.huybik.speechlive/files/models/<name>/{graphs/<graph>/model.onnx +
  model.bin, host/{emb_audio.f16, emb_text.f16, emb_dep_text.f16, prefix.bin, vocab.txt}}`. The
  graphs are per chip (QNN context binaries); the host files are the same for every chip.
- `ModelStore.releases` picks by `Build.SOC_MODEL`: SM8450 (8 Gen 1) from
  `huybik/hibiki-zero-vi-full-sft` `release/twoway_grpo1400_qnn/{8-gen1,host}`; SM8650, SM8750,
  SM8850 from An's `anquachdev/connect-hibiki-zero-vi` `snapdragon/<chip>` and `snapdragon/host`.

## The 8 Gen 1 build

- An's recipe (onevoice `scripts/README.md`, steps 1–7) targets HTP v73 and newer. Its w8a16
  graphs do not link for v69 (8 Gen 1): v69 cannot multiply two 16-bit activations ("incorrect
  Value 69, expected >= 73" at `/layers.0/MatMul`), which attention's q·kᵀ and p·v do.
- Fix: `inference/android/v69_attention.py` edits each quantized QDQ graph before compile: it
  drops the quantize/dequantize pair after every MatMul whose inputs are both activations, and
  after the reshapes and transposes that follow one (the converter carries an encoding back
  through them, so p·v stayed 16-bit until those went too; p·v's `out_proj` runs in fp16 as a
  result). Everything else stays w8a16. All 9 graphs then compile, link and wrap for "Samsung
  Galaxy S22 (Family)" (scratch scripts in `/Volumes/data/hibiki-android-build/v69_*`).
- Pin QAIRT on every job: AI Hub's link and compile default to 2.51, and a 2.51 context binary
  does not load on the app's 2.50 runtime (`LoadCachedQnnContextFromBuffer` error 5000). Pass
  `--qairt_version 2.50` to compile and link (the ONNX wrap takes no options).
- The graphs do not fit one process on the 8 Gen 1. Each context's NPU memory is its weights plus
  its graph I/O (float KV caches and their 16-bit copies; QNN logs it at verbose level as
  "estimated PD size"): codec 0.24 GB, each temporal part 0.42–0.53 GB, each depformer chunk
  0.50 GB, 3.7 GB in all. One process maps 1.8–2.2 GB before `fastrpc memory map` fails (error
  1002; the v69 DSP's 32-bit address space). `extended_udma` and `ep.share_ep_contexts` change
  nothing. Running it needs three processes (codec + p0–p1, p2–p4, depformer), each with its
  parts' KV caches.
- Speed on AI Hub's S22, per call: Mimi encoder 7.4 ms, temporal parts 34.8, 36.4, 34.2, 28.9,
  31.8, depformer chunks 22.8 and 22.7, Mimi decoder 6.4: 225 ms per 80 ms frame, 2.8× slower
  than real time before host work. The 8 Gen 3 runs the 3B near real time (onevoice
  `docs/architecture.md`: 48.9–91.7 ms over its devices).
- AI Hub uploads stall near 1 GB about half the time; restart an upload that crawls under
  1 MB/s.

## Device test

- The user's phone: Sony Xperia 1 IV (SM8450, 11 GB, Android 14), serial `QV770460CQ`.
  `adb shell svc power stayon true` keeps it awake on the cable.
- Push a model and clips to `Android/data/com.huybik.speechlive/files/`, then
  `adb shell am start -n com.huybik.speechlive/.MainActivity --es file clip.wav` and
  `adb logcat -s SpeechLive` (README, "Test from a Mac").
