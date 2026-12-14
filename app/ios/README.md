# Speech Live for iPhone

The app translates your speech between Vietnamese and English on the iPhone, with no network. It runs the 1.39B phone model ([`release/student_grpo2000_mlx_q6`](https://huggingface.co/huybik/hibiki-zero-vi-full-sft/tree/main/release/student_grpo2000_mlx_q6), 6-bit) with MLX on the phone's GPU, and the Mimi codec on the CPU and the Neural Engine. On an iPhone 13 Pro Max, the model takes 61 ms for each 80 ms frame, with a 1.8 GB footprint. How the model was made: onevoice-ai-challenge's [mobile-model-training.md](https://github.com/anthoai97/onevoice-ai-challenge/blob/c596c0f/docs/mobile-model-training.md).

## Install

You need a Mac with Xcode (we build with Xcode 27), an Apple ID signed in to Xcode (a free one works), and an iPhone with iOS 18 or later and 6 GB of RAM or more, such as an iPhone 13 Pro Max.

1. Open `app/ios/SpeechLive.xcodeproj` in Xcode. Xcode downloads the MLX Swift package.
2. Select the **SpeechLive** target, then **Signing & Capabilities**:
	- In **Team**, select your team.
	- In **Bundle Identifier**, enter an identifier of your own, for example `com.<your name>.speechlive`.
3. Connect the iPhone with a cable and select it as the run destination. On the iPhone, turn on **Settings › Privacy & Security › Developer Mode** if iOS asks for it.
4. Click **Run**. On the first install, trust your team on the iPhone in **Settings › General › VPN & Device Management**, then open the app again.

### On a Mac

The same app runs on an Apple silicon Mac with macOS 15 or later, so you can test it without the iPhone. Select **My Mac** as the run destination and click **Run**, or build it from a terminal:

```bash
xcodebuild -project app/ios/SpeechLive.xcodeproj -scheme SpeechLive -destination 'platform=macOS' \
  -configuration Release DEVELOPMENT_TEAM=<your team> -allowProvisioningUpdates build
```

On the Mac, the models and sessions are in `~/Documents/Speech Live`, in place of the iPhone's Files folder. The Mac's default microphone and speaker take the audio, with Apple's voice processing on, as on the iPhone's speaker.

## Download the model

The app downloads the model once, from Hugging Face, with no sign-in. Do this before you go offline.

1. Open Speech Live and tap a model to download it. Keep the app open until the download finishes. Wi-Fi is best.
2. When the download finishes, the app loads the model and shows the microphone button. The model stays on the iPhone, so the app works with no network from now on.

**Settings › Model** lists the phone models it finds on the Hub: every folder in [`release/`](https://huggingface.co/huybik/hibiki-zero-vi-full-sft/tree/main/release) with a `config.json` and Mimi's compiled decoder (`mimi-decoder.mlmodelc`), so a model pushed there appears without an app update. Today that is `student_heads_coreml6`, `student_slices_coreml6` and `twoway_grpo1400_coreml6` on the Neural Engine, and `student_grpo2000_mlx_q6` and `twoway_grpo1400_mlx_q6` on the GPU. `student_slices_coreml6` ([`release/student_slices_coreml6`](https://huggingface.co/huybik/hibiki-zero-vi-full-sft/tree/main/release/student_slices_coreml6)) has the same trunk with small depformer slices in place of the parallel heads ([slices-runs.md](https://github.com/huybik/hibiki-zero-mlx/blob/main/docs/agent-memory/slices-runs.md)). `twoway_grpo1400_coreml6` ([`release/twoway_grpo1400_coreml6`](https://huggingface.co/huybik/hibiki-zero-vi-full-sft/tree/main/release/twoway_grpo1400_coreml6)) is the full 3B model the students learn from, 3.2 GB, for newer iPhones: the iPhone 13 Pro Max loads it, but takes about 123 ms for each 80 ms of audio, too slow for live use ([lm-npu.md](https://github.com/huybik/hibiki-zero-mlx/blob/main/docs/agent-memory/lm-npu.md#the-3b)). Tap a model that is not on the iPhone to download it, tap a model on the iPhone to use it, and tap its trash button to remove it.

## Use the app

1. Turn on Airplane Mode if you want to show that no network is used.
2. Tap the microphone button and speak Vietnamese or English. The app takes the direction from the speech: Vietnamese comes out in English, and English comes out in Vietnamese. A model with a direction switch translates the way the switch above the conversation says (**Tiếng Việt → English** or **English → Tiếng Việt**), from the next turn on. The translation plays aloud and appears on the screen a few seconds after you speak.
3. Tap the microphone button again to stop.

With headphones connected (wired, AirPods or other Bluetooth headphones), the iPhone's microphone listens and the translation plays in the headphones. The screen shows this under the microphone button, for example `iPhone mic → AirPods Pro`.

The recordings button, right of the microphone button, lists the saved sessions, newest first, each titled by the first words of its translation. Open one to read its translation, play its voice or its translation, **Share** its two WAV files, **Save** them to a folder in Files, or **Delete** it. To translate a recording instead of the microphone, tap **Translate an audio file** there and choose an audio file.

In **Settings** (the gear button):

- **Speak translations aloud** turns the translated speech on or off. The microphone ignores the phone's own voice, so the translation can play on the speaker while you talk.
- **Save session audio** (on by default) saves each session as two WAV files, 24 kHz mono, in **Files › On My iPhone › Speech Live › Sessions**: `<time> voice.wav` holds what the microphone heard (or the recording you chose), and `<time> translation.wav` holds the translation as the phone played it (silence while it is muted). Both start when the session starts and run on one timeline to the same length, so they can be mixed under a video of the session. `<time> translation.txt` holds the text of each turn, a line per turn.
- **Show performance details** (on by default) shows the time the model takes for each 80 ms of speech, how far it is behind, the phone's temperature, and the app's memory. While it is on, each session's measurements are saved in the same folder, as `<time>.jsonl`.

## Code

| Folder | What it holds |
|---|---|
| `SpeechLive/` | The SwiftUI app: model download (`ModelStore.swift`), microphone, speaker with echo cancellation, and headphones (`AudioIO.swift`), the Silero VAD voice gate (`VoiceGate.swift`), and the translation loop (`Interpreter.swift`, `LiveSession.swift`). |
| `HibikiCore/` | A Swift package with the model in Core ML (or MLX Swift for an MLX model folder), the Mimi codec in MLX Swift and Core ML, and the tokenizer, adapted from [moshi-swift](https://github.com/kyutai-labs/moshi-swift). |

`SpeechLive/silero_vad_v6_16k.safetensors` holds the Silero VAD v6 weights. [`app/vad/export_silero.py`](../vad/export_silero.py) exports them from the `silero-vad` Python package.
