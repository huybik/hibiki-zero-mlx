# Speech Live for Android

Read when touching onevoice-ai-challenge's `apps/android/` (the Android app, its C++ engine, its
models and their build) or when building a model for a Snapdragon NPU.
Back to [CONTEXT.md](../../CONTEXT.md) · [Layout](#layout) · [Models](#models) ·
[The 8 Gen 1 build](#the-8-gen-1-build) · [4-bit weights](#4-bit-weights) · [Device test](#device-test)

## Layout

- The Android counterpart of Speech Live for iPhone (`apps/ios/SpeechLive` beside it,
  [phone-student](phone-student.md)). It moved from this repository's `inference/android` to
  onevoice (#20), replacing that repository's first Android app, which had run only on cloud
  phones with no microphone. It runs the depformer student (GRPO update 2,000) or the
  two-way 3B (`release/twoway_grpo1400/`) on the Hexagon NPU through ONNX Runtime's QNN
  execution provider (`onnxruntime-android-qnn` 1.29.0, `qnn-runtime` 2.50.0). Kotlin and Jetpack
  Compose, package `com.huybik.speechlive`; build commands and the file map in its
  [README](https://github.com/anthoai97/onevoice-ai-challenge/blob/main/apps/android/README.md).
- `app/src/main/cpp/engine.h` is cut from An Quach's `snapdragon/hz_engine.h` (onevoice-ai-challenge
  commit `abea4df`): a frame runs the Mimi encoder, the temporal parts, the depformer chunks (2 for
  8 audio codes, 3 for 16) and the Mimi decoder; the embedding tables are read once at load; text
  is sampled at 0.8 / top-k 250 as `lm_gen_config` says. Shapes, sampling and graphs come from the
  model's `host/model.json` (`model_json.py` writes it from onevoice's generated `hz_config.h`), so
  one engine runs every model. AI Hub renames outputs `output_<i>`; the engine sorts them.
- `model.json`'s `processes` says which process runs which graph: process 0 is the app's own and
  holds Mimi; `NpuService` (`:npu1`, `:npu2`) runs the others, and the engine reaches them over
  binder (`remote.h`, `libbinder_ndk`). Each process keeps its temporal parts' KV caches, so a
  frame sends only the hidden state (and the depformer's inputs). `Interpreter.loadModel` starts
  `processes.size - 1` helpers and stops them on unload or failure.
- The app follows the iPhone app's behaviour and look, port by port: the turn-based `Interpreter`,
  the Silero gate (`VoiceGate.kt`, equal to Python silero-vad to 1.1e-6; 0.5 threshold, open 1.6 s
  after speech), the level stage at the iPhone's -20 dBFS target (`Audio.kt` `Leveller`), the
  7.6 kHz input low-pass, the call-mode audio with echo removal and the doubling playback lead
  (`AudioIO.kt`; a chunk counts as gone when the mixer takes it, `playbackHeadPosition`, as iOS's
  `.dataRendered`), the session files and Recordings ([speech-live](speech-live.md#session-files);
  `SessionFiles.kt`, `ui/RecordingsScreen.kt`; Save copies to Download/Speech Live through
  MediaStore, Share goes through a `FileProvider`), and the model list read from the Hub (onevoice
  #15, #17).
- The screen changes only when something happens, as the iPhone's
  ([speech-live](speech-live.md#the-screens-cost); onevoice #25, 2026-12-06): each part of
  `MainScreen` reads only the state it shows; no wave strip; `hearing` follows the voice gate;
  the halos read the voice's level in the draw phase, 12.5 times a second while someone speaks;
  the ring is drawn once and turned by its layer 30 times a second while a turn finishes; still
  dots on an empty card. Each frame costs the render thread and SurfaceFlinger CPU and the GPU
  (not the model's: it runs on the NPU), and the display runs at 60 or 120 Hz
  (`dumpsys display` `renderFrameRate`), so a Compose animation draws up to 120 frames a second.
  One session each, back to back (warm, 60 Hz; the student w8, a 69 s clip of five turns): app
  frames 44.6 → 30.4 a second, main thread 17 → 10% of a core, render thread 17 → 11%,
  SurfaceFlinger 20 → 16%, GPU busy 26 → 17%; the model's 76–77 ms a frame unchanged. Show
  performance details costs ~1% of a core. Raw data and the measuring script (`/proc` per
  thread, `gfxinfo` frames, `kgsl-3d0/gpubusy`): `/Volumes/data/hibiki-zero-evals/android/
  speechlive-motion/`. Measure on the release build (the debug one is unminified and
  debuggable: 42% and 147% of a core).

## Models

- A release is `huybik/hibiki-zero-vi-full-sft` `release/<name>/{host, <chip>}`, `<chip>` one of
  `8-gen1`, `8-gen3`, `8-elite`, `8-elite-gen5` (`ModelStore.chips`, by `Build.SOC_MODEL`). The
  app lists every release with `host/model.json` and its chip's folder (one recursive tree
  listing, paged by the `Link` header), so a pushed release appears without an app update, and
  downloads `host/` and the chip's folder into `Android/data/com.huybik.speechlive/files/models/
  <name>/{host,graphs}` (copying a folder there over USB works too).
- Releases, measured on the user's 8 Gen 1 (ms per 80 ms frame, median, one Vietnamese clip):
  `student_grpo2000_qnn_w8` 73 (1 process; real time; text 45, depformer 14, Mimi 15),
  `student_grpo2000_qnn_w4` 64 (drops words and names), `twoway_grpo1400_qnn_w8` 170
  (3 processes), `twoway_grpo1400_qnn_w4` 139 (2), `twoway_grpo1400_qnn_w4_cb16` 155 (2; the
  third depformer chunk adds 14 ms). The 3B releases keep the meaning. The student has 8 audio
  codes (`dep_q` 8), so there is no 16-code student.
- `twoway_grpo1400_qnn_w8`'s `8-gen3`, `8-elite`, `8-elite-gen5` are An's graphs, copied from
  `anquachdev/connect-hibiki-zero-vi` `snapdragon/<chip>`; untested with this app's host files
  and 3-process split (onevoice measured 48.9–91.7 ms a frame in one process).
- The build trees live in `/Volumes/data/hibiki-android-build/{onevoice,student}` (onevoice
  `abea4df` archives: exports, calibration, AI Hub state in `build/aihub/state.json`, graphs in
  `build/phone_8gen1/`). Beside them `stage.py` lays out the releases (`release/<name>`, hard
  links), `hf_upload.py` uploads them, `qeval.py` compares a quantized graph with fp32, and
  `clips/` holds the test clips.

## The 8 Gen 1 build

- `apps/android/build_8gen1.py` runs at the root of an onevoice checkout after its export and
  calibration: quantize on AI Hub, [4-bit ranges](#4-bit-weights), `v69_attention.py`, compile,
  link and wrap for "Samsung Galaxy S22 (Family)"; Mimi in fp16
  (`default_graph_htp_precision=FLOAT16`). It retries stalled uploads (they stall near 1 GB about
  half the time), uploads one at a time and keeps job IDs in `state.json`, so a rerun resumes.
- HTP v69 cannot multiply two 16-bit activations ("incorrect Value 69, expected >= 73" at
  `/layers.0/MatMul`), which attention's q·kᵀ and p·v do. `v69_attention.py` drops the
  quantize/dequantize pair after every activation-by-activation MatMul and after the reshapes and
  transposes that follow one (the converter carries an encoding back through them), so those run
  in fp16, and gives the op that then takes a float input (`out_proj`) its float weight: through
  its quantize/dequantize pair the converter made the weight a graph input
  ("input not given: onnx::MatMul_1390_qdq" at the first step).
- Pin QAIRT on every compile and link (`--qairt_version 2.50`; the ONNX wrap takes no options): a
  2.51 context binary does not load on the app's 2.50 runtime (error 5000).
- One process maps 1.8–2.2 GB of NPU memory before `fastrpc memory map` fails (error 1002; the
  v69 DSP's 32-bit address space); each context needs its weights plus its graph I/O.
  `extended_udma` and `ep.share_ep_contexts` change nothing. Hence the process split: the
  8-bit 3B (3.7 GB) in 3, the 4-bit one in 2, the student in 1.
- The student's onevoice checkout differs from the 3B's: its config and checkpoint, 8 source
  codebooks (`lm_quant.py` `SRC_K`, `export_phone_prefix.py`, `export_phone_host.py`
  `ENC_CODEBOOKS`), `DEFAULT_TEMPORAL_PARTS = 2`, `DEFAULT_DEPFORMER_CHUNKS = [(0, 4), (4, 8)]`.
- 16 audio codes add `depformer_s8_16` (steps 8–15 share one weight set) and
  `mimi_decoder_cb16`. Its calibration needs a capture with 16 output codebooks; the temporal
  parts' inputs keep the 8-code range there, so the 8-code temporal graphs serve both.

## 4-bit weights

- AI Hub's w4a16 (`QuantizeDtype.INT4`) is per output channel, symmetric (-8..7), min_max. It
  links on v69. Alone it garbled the student. SeqMSE (`hub.quantize_passes.SeqMSE`) is refused on
  this account ("AIMET quantization passes are not enabled").
- AI Hub's QDQ graph holds its weights already rounded to its levels, so `w4_ranges.py` takes
  them from the exported fp32 graph (same names; `<name>_copy_<i>` are copies of a shared weight).
  It picks each channel's scale from 1.0 to 0.35 of min_max by the squared error weighted by each
  input channel's mean square on the calibration inputs. Plain weight error halved the weight
  error but wrecked the output: it clips the weights that meet the model's few large activations.
- Effect (ORT CPU against fp32, calibration frames): the student's `temporal_p0` cache outputs'
  worst cosine 0.879 → 0.969 (8-bit 0.996); its `depformer_s0_4` codes equal to fp32's
  67% → 88% (8-bit 98.7%). On the phone the student went from garbled to understandable.

## Device test

- The user's phone: Sony Xperia 1 IV (SM8450, 11 GB, Android 14), serial `QV770460CQ`.
  `adb shell svc power stayon true` keeps it awake on the cable.
- Push a model folder and clips to `Android/data/com.huybik.speechlive/files/` (one file per
  `adb push`, with `</dev/null` in a loop: adb reads stdin), then
  `adb shell am start -n com.huybik.speechlive/.MainActivity --es file clip.wav` and
  `adb logcat -s SpeechLive` (README, "Test from a Mac"). The summary line gives ms per frame
  and CPU; the session's `.jsonl` (performance details on) splits each frame into stages.
- `run-as com.huybik.speechlive` (to set `shared_prefs/models.xml` `model`) works on the debug
  build only; on the release build pick the model in Settings.
