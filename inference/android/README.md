# Speech Live for Android

Live speech translation between Vietnamese and English on a Snapdragon phone, with no network
once the model is on it: the two-way 3B (`release/twoway_grpo1400`, 8-bit weights, 16-bit
activations) and the Mimi codec run on the phone's NPU (Hexagon HTP) through ONNX Runtime's QNN
execution provider. It is the Android counterpart of Speech Live for iPhone (onevoice-ai-challenge's
`apps/ios`): the same turns, voice gate, level stage, input filter, screens and session log.

```text
app/src/main/cpp/          the engine: 9 QNN graphs a frame (engine.h), its JNI bridge
  engine.h, hz_config.h    copied from onevoice-ai-challenge's snapdragon/ (An Quach, commit abea4df)
app/src/main/java/…/       the app (Kotlin, Jetpack Compose)
  Interpreter.kt           the turn loop on its own thread: gate open → steps, gate closed → end of
                           input and silence until the translation ends, then a fresh session
  VoiceGate.kt             Silero VAD v6 (assets/silero_vad_v6_16k.safetensors) and the gate
  Audio.kt                 the level stage, the 7.6 kHz input filter, WAV writing, file decoding
  AudioIO.kt               microphone and speaker as a voice call (echo removal), the playback lead
  ModelStore.kt            the models per chip, their download from Hugging Face
  LiveSession.kt, ui/      the screen state and the screens
```

## Models

A model is one chip's 9 compiled graphs plus the host files every chip shares (embedding tables,
vocabulary, the precomputed stream start), 3.5 GB. The app reads `Build.SOC_MODEL`, offers the
models built for that chip in its setup screen and **Settings › Model**, and downloads them into
`Android/data/com.huybik.speechlive/files/models/<name>`; a model folder copied there over USB
shows up too.

| Chip | `Build.SOC_MODEL` | Graphs | Host files |
|---|---|---|---|
| Snapdragon 8 Gen 1 | SM8450 | `huybik/hibiki-zero-vi-full-sft` `release/twoway_grpo1400_qnn/8-gen1` | `release/twoway_grpo1400_qnn/host` |
| Snapdragon 8 Gen 3 | SM8650 | `anquachdev/connect-hibiki-zero-vi` `snapdragon/8-gen3` | `snapdragon/host` |
| Snapdragon 8 Elite | SM8750 | `anquachdev/connect-hibiki-zero-vi` `snapdragon/8-elite` | `snapdragon/host` |
| Snapdragon 8 Elite Gen 5 | SM8850 | `anquachdev/connect-hibiki-zero-vi` `snapdragon/8-elite-gen5` | `snapdragon/host` |

The graphs come from onevoice-ai-challenge's build ([scripts/README.md](https://github.com/anthoai97/onevoice-ai-challenge/blob/main/scripts/README.md#build-the-8-bit-phone-graphs),
commit `abea4df`), unchanged: the 3B exported to ONNX in 7 graphs (5 temporal parts, 2 depformer
chunks for the first 8 audio codebooks) and Mimi's encoder (16 codebooks) and decoder (8),
calibrated on 9 real Vietnamese and English clips, quantized to w8a16 and compiled on
[Qualcomm AI Hub](https://workbench.aihub.qualcomm.com/) with QAIRT 2.50. A new chip needs only
its compile: the AI Hub device (`qai-hub list-devices`) and an output folder, for example the
8 Gen 1's:

```sh
python scripts/aihub_profile.py --graphs mimi_encoder_cb16 mimi_decoder_cb8 --precision fp16 \
  --devices "Samsung Galaxy S22 (Family)"
python scripts/aihub_phone_build.py --device "Samsung Galaxy S22 (Family)" --out build/phone_8gen1
```

Upload `build/phone_<chip>/` to the Hub beside the others and add its row to
`ModelStore.releases`.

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

On the phone, open **Speech Live**, tap **Download the Model**, then the microphone button, and
speak Vietnamese or English. The direction comes from each turn's speech. The music button
translates a recording instead; a long press on a turn copies or shares it. **Settings** holds the same switches as on the iPhone: speak
translations aloud, the models, save session audio (two WAV files a session in
`Android/data/com.huybik.speechlive/files/Sessions`), and performance details (the model's time
per 80 ms frame, how far behind it is, the phone's thermal status and memory; a `.jsonl` of
measurements a session in the same folder).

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
