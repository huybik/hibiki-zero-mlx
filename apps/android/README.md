# Speech Live for Android

Live speech translation between Vietnamese and English on a Snapdragon phone, with no network
once the model is on it: the depformer student or the two-way 3B, and the Mimi codec, run on the
phone's NPU (Hexagon HTP) through ONNX Runtime's QNN execution provider. It is the Android
counterpart of Speech Live for iPhone ([`apps/ios`](../ios/README.md)): the same turns, voice
gate, level stage, input filter, screens and session log.

```text
app/src/main/cpp/          the engine and its JNI bridge
  engine.h                 a frame through the graphs, cut from
                           onevoice-ai-challenge's snapdragon/hz_engine.h (An Quach, commit abea4df); shapes, sampling
                           and the process split from the model's host/model.json
  remote.h                 the graphs another process of the app holds, over binder
app/src/main/java/…/       the app (Kotlin, Jetpack Compose)
  Interpreter.kt           the turn loop on its own thread: gate open → steps, gate closed → end of
                           input and silence until the translation ends, then a fresh session
  VoiceGate.kt             Silero VAD v6 (assets/silero_vad_v6_16k.safetensors) and the gate
  Audio.kt                 the level stage, the 7.6 kHz input filter, WAV writing, file decoding
  AudioIO.kt               microphone and speaker as a voice call (echo removal), the playback lead
  ModelStore.kt            the models on the phone, the Hub's list, their download
  NpuService.kt            the processes :npu1 and :npu2 that hold graphs for the engine
  LiveSession.kt, ui/      the screen state and the screens
build_8gen1.py             builds a model's graphs for the 8 Gen 1 on AI Hub, with
  v69_attention.py         attention in fp16 (HTP v69 cannot multiply two 16-bit activations)
  w4_ranges.py             4-bit weight ranges by output error
model_json.py              writes host/model.json
```

## Models

A model is the folder `release/<name>` in `huybik/hibiki-zero-vi-full-sft`: `host/` (embedding
tables, vocabulary, the precomputed stream start, and `model.json`: shapes, sampling, graphs and
which process runs each) and one folder of compiled graphs per chip (`8-gen1`, `8-gen3`,
`8-elite`, `8-elite-gen5`, by `Build.SOC_MODEL` SM8450, SM8650, SM8750, SM8850). The app lists
every release with `host/model.json` and a folder for its chip, on the first screen and in
**Settings › Model**, so a release pushed there appears without an app update. It downloads one
into `Android/data/com.huybik.speechlive/files/models/<name>/{host,graphs}`; a model folder
copied there over USB shows up too.

| Release | Weights | Audio codes | Size | NPU processes | 8 Gen 1, ms per 80 ms frame |
|---|---|---|---|---|---|
| `student_grpo2000_qnn_w8` | 8-bit | 8 | 1.9 GB | 1 | 73 |
| `student_grpo2000_qnn_w4` | 4-bit | 8 | 1.3 GB | 1 | 64 |
| `twoway_grpo1400_qnn_w8` | 8-bit | 8 | 3.7 GB | 3 | 170 |
| `twoway_grpo1400_qnn_w4` | 4-bit | 8 | 2.4 GB | 2 | 139 |
| `twoway_grpo1400_qnn_w4_cb16` | 4-bit | 16 | 2.5 GB | 2 | 155 |

The student is the depformer student at GRPO update 2,000 (`grpo_student`, 1.4B, 10 layers; it
speaks 8 audio codes, so it has no 16-code release); the 3B is `release/twoway_grpo1400`. Times
are medians on a Sony Xperia 1 IV over one 7.7 s Vietnamese clip; under 80 keeps up. On that
clip the 8-bit student and the three 3B releases keep the meaning, and the 4-bit student drops
words and names. Every release has 8 Gen 1 graphs; `twoway_grpo1400_qnn_w8` also has An Quach's
graphs for the 8 Gen 3 and the 8 Elite chips (`anquachdev/connect-hibiki-zero-vi`
`snapdragon/<chip>`; 48.9–91.7 ms a frame in onevoice-ai-challenge's [test-results.md](https://github.com/anthoai97/onevoice-ai-challenge/blob/c596c0f/docs/test-results.md)).

### Building a release

The graphs come from onevoice-ai-challenge's phone graph build ([scripts/README.md](https://github.com/anthoai97/onevoice-ai-challenge/blob/c596c0f/scripts/README.md#build-the-8-bit-phone-graphs),
commit `abea4df`), in a checkout of that repository per model: the model exported to ONNX (temporal parts,
depformer chunks of 4 and 4 steps, plus steps 8–15 for 16 codes) and Mimi's encoder and decoder,
then the LM graphs calibrated on 9 real Vietnamese and English clips (`lm_quant.py capture16`).
For the student, its checkpoint (`grpo_student/best/best_step002000.safetensors`) and
`config.json`, 8 source codebooks (`SRC_K`, `src_codebooks`, `ENC_CODEBOOKS`), 2 temporal parts
and 2 depformer chunks (`hz/model.py`). For 16 codes, calibrate `depformer_s8_16` with 16 output
codebooks (the temporal parts' inputs keep their 8-code range).

Then, at that checkout's root, this folder's `build_8gen1.py <graphs> --bits 8 4` builds them for the 8 Gen 1 on
[Qualcomm AI Hub](https://workbench.aihub.qualcomm.com/) (Galaxy S22) into
`build/phone_8gen1/{w8,w4,fp16}/`:

- LM graphs: AI Hub quantizes them (8- or 4-bit weights, 16-bit activations, min_max ranges).
  For 4 bits, `w4_ranges.py` then picks each output channel's scale by the error it leaves in
  the layer's output on the calibration inputs: AI Hub's min_max 4-bit garbled the student.
  `v69_attention.py` runs attention's activation products in fp16, as HTP v69 needs. Mimi
  graphs are fp16.
- Every compile and link pins QAIRT 2.50: AI Hub's default binaries do not load on the app's
  2.50 runtime.

`model_json.py snapdragon/hz_config.h host/model.json --out-k 8|16 --process … --process …`
writes `model.json` beside the host files (`export_phone_host.py`, `export_phone_prefix.py`).
The first process is the app's own and holds Mimi. One process maps about 2 GB of NPU memory on
the 8 Gen 1, so a model bigger than that splits across processes (the engine runs each temporal
part and the depformer where `model.json` says, keeping its KV caches there).

## Build and install

You need JDK 21 and the Android SDK command-line tools (`brew install openjdk@21 && brew install
--cask android-commandlinetools android-platform-tools` on a Mac), then the SDK packages:

```sh
sdkmanager "platforms;android-37.2" "build-tools;36.0.0" "cmake;3.31.6" "ndk;30.0.16248370"
```

From this directory, with `JAVA_HOME` and `ANDROID_HOME` set:

```sh
./gradlew assembleRelease
adb install -r app/build/outputs/apk/release/app-release.apk
```

Gradle fetches ONNX Runtime with its QNN provider (1.29.0) and the QNN runtime (2.50.0) from
Maven Central; the APK keeps the HTP backend for V69 (8 Gen 1) and newer. The release build is
signed with the debug key.

On the phone, open **Speech Live**, choose a model to download, then tap the microphone button and
speak Vietnamese or English. The direction comes from each turn's speech. A long press on a turn
copies or shares it. The recordings button, right of the microphone button, lists the saved
sessions, newest first, each titled by the first words of its translation. Open one to read its
translation, play its voice or its translation, **Share** its two WAV files, **Save** them to
Download › Speech Live, or **Delete** it. **Translate an audio file** there translates a recording instead of the
microphone. **Settings** holds the same switches as on the iPhone: speak translations aloud, the
models, save session audio (on by default: two WAV files a session, the voice and the
translation, and the translation's text, in `Android/data/com.huybik.speechlive/files/Sessions`),
and performance details (on by default: the model's time per 80 ms frame, how far behind it is,
the phone's thermal status and memory; a `.jsonl` of measurements a session in the same folder).

## Test from a Mac

Copy a model in without downloading it, then play a clip into a session as if someone spoke it;
the app logs each turn and the session's summary:

```sh
DIR=/sdcard/Android/data/com.huybik.speechlive/files
adb push MODEL_DIR $DIR/models/NAME                  # graphs/ and host/
adb push clip.wav $DIR/clip.wav
adb shell am start -n com.huybik.speechlive/.MainActivity --es file clip.wav
adb logcat -s SpeechLive
```

`--ez remote true` keeps the screen on, and
`adb shell am broadcast -a com.huybik.speechlive.start` (or `.stop`) starts and stops listening
as taps on the microphone button would.
