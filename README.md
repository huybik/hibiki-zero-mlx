# Live Speech

Hibiki-Zero speech translation, Vietnamese ↔ English, from training to the phone apps:

- inference on Apple Silicon: MLX in Python (upstream's 3B for FR/ES/PT/DE → English, or any
  staged checkpoint, quantized or BF16) and a Swift runtime for the phone students, whose LM runs
  as Core ML on the Neural Engine;
- training in PyTorch on one CUDA GPU: full-model SFT and GRPO of the 3B for Vietnamese ↔
  English in one two-way model, and the phone students cut from it;
- Speech Live, the live translation app: for iPhone and Mac ([`app/ios`](app/ios/README.md)) and
  for Android on Snapdragon NPUs ([`app/android`](app/android/README.md)).

Upstream: [kyutai-labs/hibiki-zero](https://github.com/kyutai-labs/hibiki-zero) ·
[paper](https://arxiv.org/abs/2602.11072) · weights license CC BY-NC-SA 4.0.

## Layout

Three roots, each a `core/` its features share and one folder per feature. A feature imports
only itself and the core folders (`lint-imports` checks it), and Python runs from the repo root as
`python -m <root>.<feature>.<module>`.

```text
inference/            Apple Silicon
  core/               the MLX runtime: model loading, file mode (CPU Mimi codec overlapped with the GPU
                      LM), mic mode, level stage, voice gate, echo canceller, direction primers
    lm/               the LM: vendored moshi_mlx with the Hibiki-Zero deltas
    assets/           leon.wav (French gate clip), the direction primers
  translate/          file and microphone translation CLI (MLX)
  convert/            quantized/BF16 staging of a PyTorch checkpoint
  gate/               the quantization gate and the stage benchmark
  coreml/             a phone student's LM and Mimi as Core ML models
  macos/              native SwiftUI file and microphone test app
  swift/              Swift runtime for the phone students (Core ML LM): CLI, iOS bench app
app/                  Speech Live
  ios/                the iPhone and Mac app (SwiftUI; the LM in Core ML or MLX)
  android/            the Android app (Kotlin, a C++ engine on the Snapdragon NPU)
  vad/                the apps' Silero VAD weights
training/             CUDA · PyTorch
  core/               paths, Hub commits; audio/ decoding, augmentation and measures; model/ the LM,
                      its students' parts, the direction toggle, losses and kernels; data/ cache
                      manifests, rows, streams, word timing, the tranche repos; run/ checkpoints and
                      HF recovery; scoring/ evaluation rows, generation, metrics, voice scores
  launch/             h100.sh (pinned GPU setup, preflight, SFT and GRPO runs, resume), the box's
                      launchers (box/), Modal and HF Jobs (cloud/)
  en_vi_dataset/      the EN-VI dataset: its publisher and the Mac's MLX VieNeu TTS
  tranche/            the real-Vietnamese tranche: ingest, cleaning, ASR check, translation, TTS; eval sets
  cache/              grounded Mimi + CTC caches (one engine, MLX or CUDA), their publishing, noisy copies
  curation/           the rows each direction leaves out
  vi_tokenizer/       the Vietnamese tokenizer swap for two-way text
  sft/                full-model SFT
  grpo/               GRPO after SFT
  eval/               free-running evaluation and paired bootstrap
  student/            the phone students cut from the two-way model, snapped onto their palettization
docs/                 the pod guide, the technical report, the vision, agent notes
weights → …           upstream and staged models (gitignored, shared by both paths)
data/  runs/          caches and training runs (gitignored)
translations/         inference outputs (gitignored)
```

## Inference

```bash
pip install -e .
```

Download the 3B checkpoint and stage it as q4 into `weights/hibiki-zero-3b-q4`, the model
`--model 3b` runs:

```bash
hf download kyutai/hibiki-zero-3b-pytorch-bf16 \
  config.json \
  "hibiki-pytorch-77f82164@110.safetensors" \
  "mimi-pytorch-e351c8d8@125.safetensors" \
  tokenizer_spm_48k_multi6_2.model \
  --local-dir weights
python -m inference.convert.convert_mlx --bits 4 \
  --checkpoint "weights/hibiki-pytorch-77f82164@110.safetensors" --config weights/config.json \
  --mimi "weights/mimi-pytorch-e351c8d8@125.safetensors" --out-dir weights/hibiki-zero-3b-q4
```

A fine-tuned checkpoint stages the same way into a directory of its own, quantized
(`--bits 4` or `--bits 6`) or, without `--bits`, BF16. `--bits` is the transformer linears' bits
(group size 32 at 4, 64 at 6); the embeddings, the text head and the depformer's input and output
projections take 8 bits, group size 32. The two-way model ships at 6 bits: 3.28 GB, within noise
of BF16's chrF on FLEURS dev both ways, where 4 bits (2.65 GB) loses ~4 on Vietnamese→English;
BF16 is 7.7 GB. The model's `config.json` records the quantization per layer (`quantization`)
and how to sample (`lm_gen_config`).

Run file or microphone translation:

```bash
python -m inference.translate.main inference/core/assets/leon.wav
python -m inference.translate.main --mic
```

`--model` accepts `3b` or a staged model directory. File mode feeds the source as training's
evaluation does: the clip, the source EOS, then up to 20 s of silence, stopping at the model's
text EOS once it has heard the source EOS (an EOS before that stops nothing, so a long file is
translated to its end), or once the model has said nothing for 5 s after the source ended.
Both modes pass the source through a voice gate (Silero VAD): the model hears silence until
someone speaks and wherever no one does, so noise alone is never translated. Mic mode also
cancels the speakers' echo (WebRTC's echo canceller), so the model does not hear its own
translation and translate it again: the Mac's own speakers need no headphones, but a Bluetooth or
AirPlay speaker may delay its echo past the canceller's ~450 ms reach.
`--speaking vi|en` (both modes) says which language is spoken: the two-way model guesses the
direction from the voice and gets some voices wrong, so the stream then starts with a short
unheard primer in that language, which sets the direction (no accuracy cost measured where the
guess was right).

Build and open the native macOS test app:

```bash
./inference/macos/HibikiTestApp/build.sh
open "inference/macos/HibikiTestApp/build/Hibiki Test.app"
```

The SwiftUI app provides model and audio pickers, the spoken language (Auto, or `--speaking`),
file translation (with stop) and playback, live microphone start/stop, the translated text, and
the backend log. It runs its own checkout's
`python -m inference.translate.main` with the conda Python at `/opt/homebrew/Caskroom/miniconda/base/bin/python`,
and opens on the model last chosen, else the shipping two-way bundle where this puts it,
`weights/release/twoway_grpo1400_mlx_q6`:

```bash
hf download huybik/hibiki-zero-vi-full-sft --include "release/twoway_grpo1400_mlx_q6/*" --local-dir weights
```

The inference tools run from the repo root as `python -m inference.<feature>.<tool>`:

- `convert.convert_mlx`: stage an exact PyTorch checkpoint as an MLX model directory, quantized
  (`--bits`) or BF16, with the tokenizer it is on.
- `gate.gate`: score a model directory on evaluation pairs through the runtime's file mode, as
  training scores its checkpoints.
- `gate.bench`: stage timing and silence-input gate.
- `coreml.export_lm_coreml` and `coreml.export_mimi_coreml`: a phone student's LM (`lm_step`) and
  Mimi's decoder (`mimi_step`) as Core ML models (`coreml`), for the
  [Swift runtime](inference/swift/README.md).

## Training

Training runs only on a Linux pod with one H100 or H200 of 80 GB or more (the phone student's
GRPO also on an RTX 5090), through the pinned CUDA 13.4 launcher:

```bash
./training/launch/h100.sh setup
./training/launch/h100.sh preflight
./training/launch/h100.sh run RUN_NAME --cache-dir data/cache/EN_SPEECH_TRAIN --val-cache-dir data/cache/VALIDATION
./training/launch/h100.sh run RUN_NAME   # continues it, e.g. after a preemption
./training/launch/h100.sh grpo RUN_NAME ...
```

Training modules run from the repository root as `python -m training.<feature>.<module>`.
`training.sft.train` is the SFT trainer: every parameter from a full-model weight, fp32
master weights and bf16 autocast on grounded caches, streams of one direction or both, and the
phone students' distillation and palettization; `training.grpo.grpo` is GRPO for the full
model. Checkpoints are exact full-model states; partial or adapter checkpoints are
rejected.

The training data is grounded caches of both directions: the English read-speech corpus
`en_speech` (Common Voice 27.0 EN + Libriheavy) with its Vietnamese translation and TTS, kept in
the EN-VI dataset (`training.en_vi_dataset.publish`), its noisy copies, and the
real-Vietnamese tranche. See the [pod guide](docs/finetune.md), [data
preparation](training/en_vi_dataset/README.md) and the [project context](CONTEXT.md).
