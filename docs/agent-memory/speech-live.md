# Speech Live

Read when touching Speech Live, the iPhone app in
[onevoice-ai-challenge](https://github.com/anthoai97/onevoice-ai-challenge) (`apps/ios/`), or judging
how the phone students behave in it: its voice gate, how a turn ends, headphones, its sampling and
level stage. Back to [CONTEXT.md](../../CONTEXT.md) · [The app](#the-app) · [Choices](#choices) ·
[Session files](#session-files) · [The screen's cost](#the-screens-cost) · [Voice gate](#voice-gate) · [Ending a turn](#ending-a-turn) · [Headphones](#headphones) ·
[Voice in a live turn](#voice-in-a-live-turn) · [Replay on the Mac](#replay-on-the-mac) · [On the Mac](#on-the-mac). Which student ships is in
[phone-student](phone-student.md#which-student-ships); the runtime it copies in
[swift-runtime](swift-runtime.md).

## The app

`apps/ios` copies the Core ML LM from `inference/swift` (PR #8, merged 2026-11-26, made the heads
release its download). Settings › Model lists every Hub folder in `release/` with a `config.json` and
`mimi-decoder.mlmodelc` (#15, merged 2026-12-04), so a release pushed there shows up without an app
update; a first run lists them too. It copied `LM.swift` and `NeuralLM.swift` as
they were before #219, since split into `HibikiConfig.swift`, `NeuralLM.swift` and
`NeuralLM+Host.swift`: a re-sync copies all three.
The headphones mode, the voice gate's room margin and the sentence stop below are #18 (merged
2026-12-04).

### Session files

Both apps (Android: [android-app](android-app.md)) save each session, while Save session audio is
on, in their Sessions folder: `<time> voice.wav` (the mic), `<time> translation.wav` (what the phone
played; silent while muted on the iPhone), both 24 kHz on one timeline, and `<time>
translation.txt` (each turn's text, a line as it ends), plus `<time>.jsonl` while Show performance
details is on; both switches are on by default. The judges asked for each field-test session's
input and output audio as separate files (OVAC round 3, 2026-12-05), so the tape button right of
the microphone opens Recordings (#21): every session, newest first, titled by its text; one opens
to its text, a player each for its voice and translation, Share, Save (iPhone: a Files folder;
Android: Download/Speech Live) and Delete (its four files, the voice last).
The Files app's Recents never lists an app's own folder, and Android hides it, so the judges reach
the files only through Recordings.

### The screen's cost

Each change of the screen costs the render server (`backboardd`) a pass over the whole screen,
~0.35 ms of GPU from cool and ~0.9 hot, however small the change, on the GPU the model uses (the
MLX student's LM, the Core ML release's Mimi encode). So the screen changes only when something
happens (#23, 2026-12-05): no wave strip (the user's call), the orb's halos take the voice's level
12.5 times a second while someone speaks and stand still otherwise, its ring turns in Core
Animation only while the model finishes a turn, and `hearing` follows the voice gate, one switch
at the first speech and one when the gate closes (the user's call; the gate's frame flag dropped
up to three times a second, and each switch animated the orb and status line at 60 fps).
Against the old screen (iPhone 13 Pro Max, the MLX student, `ab-vi2en.wav`, 2 runs each): main
thread 11.8 → 2.5% of a core, render server 19 → 7%, the screen's GPU 76 → 10–13 ms a second, the
model 55–56 ms a frame either way. Show performance details costs ~0.3% of a core. Continuous Core
Animation motion added render-server frames between the app's own (80–93 a second against 53),
and a mask adds a pass every frame. Raw data and scripts:
`/Volumes/data/hibiki-zero-evals/iphone/speechlive-motion/`; how to profile in
`~/agent-memory/notes/iphone.md`.

The loop (`SpeechLive/`): `AudioIO` (mic and speaker) → `Listener` and `VoiceGate` (Silero VAD) →
`Interpreter`, one turn per stretch of speech: a turn starts at the first frame the gate passes and
its input ends when the gate closes (1.6 s, `hang`, after the last speech); then the source EOS and
silence (the drain) until the model ends, and a fresh session for the next turn. `--file NAME` plays
Documents/NAME through the same gate and loop (`-model NAME` picks a model for that launch,
`-showDetails YES` saves the session's `.jsonl`); `--remote` takes start and stop from the Mac
(`devicectl device notification post --name com.huybik.speechlive.start` or `.stop`).

## Choices

Measured on the heads release on the iPhone 13 Pro Max:

- **Sampling as `lm_gen_config` says** (0.8 / top 250; the Mac app forces 0.4 / 25): 10 FLEURS dev
  sentences each way, 2 reps in ABBA order, chrF tied (0.8 − 0.4 per sentence +0.7 ± 8.4, 95% −2.8
  to +4.4); 0.8 ended 13 of 40 turns on its end of text against 6 and never left an EN→VI turn in
  English (0.4 did twice), but wrote more junk words. Files:
  `/Volumes/data/hibiki-zero-evals/mac/npu-agree/phone/speechlive-sampling-2026-11-25/`.
- **The −20 dBFS level stage stays**: at +14 dB ([the level-stage test](exposure-bias-runs.md#the-level-stage-test))
  EN→VI fell to 32.8 chrF over three runs against 38.6 (p ≈ 0.03), mostly mistranslation; VI→EN
  37.4 against 39.0. On 870 s of noise alone the gate opened once and wrote nothing (`level-d27d931/`).
- **Apple's voice processing** on the mic while the phone's speaker plays (`AudioIO`,
  `setVoiceProcessingEnabled`, gain control off; the depformer student, 2026-11-15): while only the
  phone spoke, the mic's median was −87 dBFS (the room −48, the clips −19), the gate opened on 2% of
  those frames and the phone's voice started no turn; a clip played over it came through 7 dB quieter
  and still opened the gate. Its cost to translation is unmeasured.

## Voice gate

Silero scores the levelled mic (threshold 0.5), and a frame counts as speech only where its raw peak
stands 12 dB over the room (`VoiceGate.margin`). The room follows the quietest frame peaks from
−40 dBFS: it rises at most 1.5 dB a second, 0.5 on frames that count as speech, and falls at most
6 dB a second. Without the margin, other people's voices held the gate open: Silero hears them as
speech, at any threshold. Each rate below was forced by a test the others failed; rerun all of them
(`variants.py`) before changing one.

- **Why** (2026-12-04, gate alone, 40 giga-heldout clips of 1.5–4 s at −8 dBFS peak, 2 s into a room
  and 10 s after): steady held-out OpenSLR 28 rooms at −60, −42, −32 and −24 dBFS (frame-peak
  median) never fooled the old gate (closes 1.64 s after the speech, no turn on the room alone);
  six other giga voices at −32 did: 21 room-only turns (69 s heard), the speaker's turn closing only
  when the track ended (p90 10 s). Threshold 0.95 still left 13; a 2-of-3-frames onset did nothing.
- **Margin 12 dB**: babble room-only turns 21 → 3, the speaker's turn closes p90 1.62 s; no clip lost
  at any level, nor with the speaker 12 dB quieter (−20 dBFS; babble then 6 room-only turns, the
  turn closing p90 1.52 s). 14 dB lost clips in the loudest room once a 2-frame onset joined it;
  8 and 10 left 23 and 7 babble turns. On the phone's 11 recorded mic sessions the turns stayed the
  same 15; one started 0.7 s later, at the loud onset, where the old gate had opened on −45 dBFS
  breath.
- **The fall limit**: voice processing leaves dips near −70 dBFS between sounds, so a room level
  that fell to them at once sat a median 29 dB under the room (frames −90 to −30 dBFS) in the
  phone's 11 mic sessions, 7 dB with the limit. One talker at the next table (other giga clips with
  0.3–1.5 s pauses over a −70 dBFS floor, frame peaks p50 −34, p90 −18 dBFS) held the speaker's turn
  open to the track's end without it (p50 10 s), 1.6 s with it; the steady rooms and babble were
  unchanged (babble room-only turns 3 → 0), the phone sessions kept their 15 turns. A talker that
  near still opens turns of their own either way (45 with the limit): the gate cannot tell them
  from the speaker by level. The dips are not single frames (runs of 14–20+ frames under the
  session median − 15 dB are common), so a filter over short dips cannot replace the limit.
- **The speech rise**: rising at the full 1.5 dB/s on the speaker's own frames, with the fall limit,
  the room climbed to −18 dBFS through 60 s monologues of the test clips with 0.2 s pauses and cut
  the speaker off after 29–38 s (42–60% of speech frames lost). Held still on speech instead, it
  never rose under babble that Silero calls speech: six voices at −20 dBFS (frame-peak median) held
  the gate open for a whole 79 s track, and clips in −24 dBFS babble closed p50 9.9 s after the
  speech. At 0.5 dB/s: monologues one turn (≤ 23% of speech frames lost, the hang bridging them,
  also over 3 minutes), babble-only tracks at −20/−24/−28 open 15.7/9.8/2.2 s at the start, clips
  in −24 dBFS babble close p50 4.4 s, the −32 babble, steady rooms, the far speaker and the phone's
  15 turns as before. 0.75 dB/s cut babble a little more but lost 39% of a noisy monologue's speech
  frames; a rolling 10th percentile of 5–10 s of peaks missed 36 of 40 far-speaker clips in the
  loud room. Babble louder than −28 dBFS still holds the gate at a session's start.
- **The final gate and turn ending with the model** (slices release, seed 1; app → final): quiet
  67.66 → 68.39, room 66.06 → 65.99, noisy 67.41 → 68.08, loud 64.93 → 65.39, babble 61.00 → 66.69
  (words per reference word 1.23 → 1.01, room-only words 5.0 → 0 a clip), all five 65.39 → 66.92;
  the next-table talker 41.57 → 56.39 (words per reference word 3.94 → 1.73; its phrases now make
  turns of their own, 17 words a clip, where they filled the speaker's). The phone's recordings (3
  seeds, 45 turns): slices 537 → 451 words (29 turns ended `sentence`), wide12k 541 → 499 (33).
  Wide12k, quiet and babble, margin and sentence stop without the fall limit: 68.38 → 70.17 and
  61.04 → 63.63, words after the speech's end 2.90 → 0.95 and 1.85 → 0.72 a clip. Files in
  `results/{base,final}_slices`, `talker_*`, `pairs_final_slices`, `phone_final_*`, `{app,new}_wide`.
- **The margin alone with the model** (slices release, seed 1, no fall limit yet): babble chrF 61.00 →
  65.64, words per reference word 1.23 → 1.04, words of room-only turns 5.0 → 0.7 a clip; quiet, room,
  noisy and loud moved ≤ 0.9 (one seed).

## Ending a turn

After the source EOS the drain stops at the model's text EOS, at 100 frames, after 62 frames once 12
pass without a word (the Mac app's rule), or, since 2026-12-04, once 12 frames pass without a word
after text that ends a sentence (`.?!`; logged `sentence`). The students finish a short turn's
translation 1.5–3.5 s after the speech and seldom write the EOS, then invent new sentences after a
pause ("…what are you doing? He backed. He asked me what you were about."): the user's report,
"nói câu tiếng việt ngắn nó k stop, nói lung tung tiếp". The Mac app's count of the drain from the
last speech, not the gate's close, changed nothing measurable.

- **The pause**: on the phone's recordings (3 seeds, 45 turns), a speaker's next sentence started
  0.5 and 0.9 s after a sentence's end (counted from the later of the end and the gate's close),
  invented ones 1.0–2.8 s. 12 frames (0.96 s) cut 13 turns, each an invented tail as far as read; 6
  frames also cut those two real sentences; stopping at the sentence's end at once cut "Dr. | To
  Lam" and "14. | 0 billion".
- **Two sentences in one turn** (each clip, a 0.5 s pause, one of the 16 shortest; 3 seeds, 120
  turns): chrF 64.26 → 64.39 simulated, 3 turns cut, each an invented tail; 64.39 in the loop with
  the final gate (words per reference word 1.02), so no real second sentence lost.
- The simulation and the loop agree: the sentence stop simulated on the margin-12 run and the same
  rules run in the loop both scored 66.59 chrF over the five conditions.
- **What it cannot stop**: an invented sentence begun within 12 frames of a real one. The wide12k
  student often does (on the 10.04 recording "…doing? +5 frames He returned, just over five
  minutes…"); on the phone it wrote "Hello, are you fine? What are you doing? Thank you for coming
  here." and stopped `quiet` at 72 frames. Two scaled stops were simulated and dropped: stopping 3
  frames after a sentence once the turn has r words per second of speech cut a real sentence ("What
  are you like today?", the 22.45 recording's "hôm nay bạn cảm thấy thế nào", at r 2.5 and 3) for
  ≤ 30 words in all; stopping 3 frames after a sentence that ends 2–3.5 s after the last speech cut
  ≤ 13 words. Only a student that writes its EOS ends these turns.

## Headphones

With headphones on (wired, or Bluetooth as A2DP; `.allowBluetoothA2DP`, never HFP), the translation
plays in them and the iPhone's microphone listens (`setPreferredInput` the built-in mic, so a wired
headset's mic is passed over); voice processing is off there, with no echo to remove, and on again
when the route returns to the speaker. `AudioIO` restarts the engine on a route change only when
voice processing no longer fits the route (a check on the input too could loop, a route refusing the
iPhone mic restarting it on every notification), and on `AVAudioEngineConfigurationChange` only if
the engine is stopped, so one device change restarts once. Headphones taken off mute the player on
the notification's own thread until the restart turns voice processing back on; buffers a restart
flushes do not count as played (`generation`). After Stop the microphone stays off through restarts.
A restart stops the player node as well as the engine: the engine's stop leaves the node reporting
it plays, so its `play()` did nothing and the translation stayed silent (reproduced on the Mac).
Buffers are scheduled outside `lock`, since the node's stop waits on render callbacks that take it
(a deadlock with the interpreter thread scheduling under it, also reproduced).

Not yet run with headphones on the phone (2026-12-04). Known gaps: a Bluetooth speaker or car
stereo plays as A2DP too, so it counts as headphones and voice processing goes off while it plays
aloud; USB-C earbuds (`.usbAudio`) are not detected; a buffer scheduled during a restart plays
uncounted, so the end of a session can close up to a lead early.

## Voice in a live turn

The user heard the voice less like theirs live than from a recorded file (2026-12-05) and asked
whether the model hears enough of them before it speaks. The depformer student (MLX 6 bits, what
ran live) on 9 of the user's mic recordings (that day's 2 live sessions, 5 Mac clips, 2 phone
sessions), seeds 1–3, speaker_sim against each recording (`voice_context.py`, outputs to listen
to in `listen/`, `/Volumes/data/hibiki-zero-evals/mac/live-voice-2026-12-05/`):

- **More of the speaker first is not a lever.** A turn starts to speak ~2.1 s after it opens (the
  live session's 3 turns). Each turn after 8 s of the user's own speech from the other recordings,
  its output dropped (`primer.prime`), against the turn alone: +0.013 (SE 0.016, 4 of 9 up); the
  whole recording as one stream against the app's turns: +0.029 (SE 0.018, 6 of 9 up).
- **The 7.6 kHz low-pass is needed**: without it the whole recordings came out in Vietnamese in 20
  of 27 runs (with it 6, the app's turns 4), speaker_sim −0.036 (SE 0.017).
- **The phone's output is the model's**: the live `translation.wav` (what the app hands the player)
  scored 0.18 and 0.30, the Mac's turns of the same input 0.26 and 0.27.
- Not measured: what the phone's speaker plays. Live without headphones voice processing is on
  (`AudioIO`), and AVAudioEngine runs it on the output as well as the input; `--file` sessions and
  headphones play without it, and `translation.wav` is taken before it.

The user then heard a different voice in every run, "sometimes it match my voice, sometimes not"
(2026-12-12), and proposed a few seconds of their voice captured in the app first, then a voice
kept apart from the translation sessions. The same 9 recordings as the app runs them (no primer),
seeds 1–5 (45 runs a row; `voice_enroll.py`, `voice_teacher.py`, `voice_student_stranger.py`,
outputs in `wav/`, `/Volumes/data/hibiki-zero-evals/mac/voice-temp-enroll-2026-12-12/`). Before
each turn: a 5 s enrollment of the user (the other recordings, `primer.prime`); its best of 8 draws
replayed; or the stock VI primer, a FLEURS speaker's voice:

| Model, audio temperature, before each turn | speaker_sim | Seed sd in a recording | Runs < 0.2 | HNR dB |
|---|---|---|---|---|
| Student, 0.8 (shipped), nothing | 0.279 | 0.066 | 13% | 6.5 |
| Student, 0.6 / 0.4, nothing | 0.272 / 0.258 | 0.072 / 0.057 | 20% / 24% | 6.9 / 7.6 |
| Student, 0.8, the enrollment | 0.291 | 0.063 | 11% | 6.0 |
| Student, 0.8, the enrollment's best draw | 0.279 | 0.082 | 18% | 6.7 |
| Student, 0.8, a stranger's voice | 0.220 | 0.100 | 44% | 7.1 |
| 3B teacher (`twoway_grpo1400_mlx_q6`), 0.8, nothing | 0.401 | 0.060 | 0% | 7.7 |
| Teacher, the enrollment (7 of 45 runs silent) | 0.383 | 0.062 | 0% | 7.2 |
| Teacher, the enrollment's best draw | 0.409 | 0.046 | 0% | 7.7 |
| Teacher, a stranger's voice | 0.186 | 0.074 | 53% | 7.6 |

- **The voice is a draw a sentence.** A recording's 5 seeds spread sd ~0.06, about twice the
  spread between recordings (0.028 student, 0.041 teacher), and no sampling lever narrows it: a
  lower temperature traded likeness for clarity (0.4: −0.020, SE 0.018, HNR +1.05 dB). The student's
  enrollment gave +0.012 (SE 0.012, 7 of 9 up), as the 8 s above did.
- **The student is what loses the voice.** The teacher on the same turns: +0.122 (SE 0.016, 9 of 9
  up), no run under 0.2 (lowest 0.226), HNR +1.2 dB, the same seed spread. The lever is the
  student's audio head, judged on these clips against the teacher
  ([04_phone_student](../upstream_3b_plan/04_phone_student.md)'s Stage 1 voice gate), or the 3B on
  the phone ([lm-npu](lm-npu.md#the-3b)).
- **The teacher keeps the voice it heard before; the student a little.** A stranger's voice first:
  teacher −0.214 (SE 0.013, 0 of 9 up), student −0.059 (SE 0.018, 2 of 9 up). The user's own voice
  first adds little, the turn's speech carrying it already: on the student none (the enrollment's
  best draw, replayed exactly, +0.001, SE 0.011, though its 8 draws ranged 0.10–0.38); on the
  teacher that best draw kept the mean (+0.009, SE 0.013) and narrowed the spread (sd −0.014, SE
  0.008, 7 of 9 narrower; lowest run 0.282), and Vietnamese text in 2% of runs against 24% (a primer sets VI→EN). A plain
  enrollment can break turns: one seed's draw ended "too late." and left 7 turns silent. One
  enrollment clip (c1's speech, c2's for c1) so far.
- A primer is a stranger's voice: the November voice tests primed `speaking="vi"`, which is why
  the teacher scored under the depformer student there ([slices-runs](slices-runs.md#voice)).
- `Lm.warmup` samples, so a seed set before it does not replay a primer: the first best-of-4 run's
  rows (`voice_enroll_v1.jsonl`) never replayed their draw and are not counted.

## Replay on the Mac

A scratch SwiftPM tool linking the app's `HibikiCore` and a copy of its `VoiceGate` runs the gate and
`Interpreter`'s turn loop over WAVs and prints each turn's pieces with their frame (`--gate-only`,
`--margin`, `--fall-db`, `--room-hold`, `--speech-rise-db`, `--sentence-stop`, `--drain-from speech`;
the app's gate is `--margin 12 --fall-db 0.48 --room-hold --speech-rise-db 0.5`). Python drivers
build the noisy, talker, loud-babble and monologue tracks, score chrF against giga-heldout's English
(`evaluate.py`, which reuses a `results/NAME.jsonl` that exists: delete it after changing the gate),
and compare gate variants on every track (`variants.py`). Scripts, inputs and results:
`/Volumes/data/hibiki-zero-evals/mac/speechlive-gate-2026-12-04/`. A rule that stops a turn earlier
only drops the text written after its stop, so cutting recorded pieces simulates it exactly.

## On the Mac

The same target builds for macOS 15 (`SDKROOT = auto`, `SUPPORTED_PLATFORMS` iOS and macOS; user, 2026-12-06:
"refactor macos to make it same to the phone app so i dont need to test on my phone"), so the phone's loop, gate,
Core ML LM and screen run on the Mac: `xcodebuild … -destination 'platform=macOS'` (README). What differs is in
`Platform.swift` (models and sessions in `~/Documents/Speech Live`, keeping awake, copy, the privacy pane) and behind
`#if os(iOS)`: the audio session, headphones, interruptions, leaving the foreground (the Mac keeps the session and
the model) and the memory warning; the Mac always uses voice processing on its default devices, other apps' sound
not ducked, in one window, and quitting mid-session keeps the turn in progress (`cancel`). Launch arguments work as
on the phone (`-model NAME`, `--file NAME` from that folder, `-speakAloud NO`).
A model with the direction table shows a switch above the conversation (`LiveSession.direction`, kept in user
defaults); `Interpreter` sets it at each turn's start, and the session log records it per turn.
- #23's orb layers have an `NSView` twin. The window restores no saved state (`.restorationBehavior(.disabled)`):
  macOS saves it under the content's type, and after a build that changed it the app ran with no window. Opened by
  Finder or `open`, the app asks once for `~/Documents` and waits on that prompt, even under a locked screen.
- M4 Pro, app `--file` of a FLEURS dev VI clip, screen on, two runs each (2026-12-06): #23 took the main thread from
  32-34% to 10-13% of a core, the model unchanged at 47-51 ms a frame p50 (Core ML on the Neural Engine). The shipped 3B
  and `grpo_upstream` update 1,000 run alike (48 and 48-49 ms). One run with the display off gave 37.
- `grpo_upstream` update 1,000 at 6 bits (`weights/upstream_grpo1000/ane6`, 3.0 GB; export 31 min, peak 9.3 GB): two
  FLEURS dev clips each way through `hibiki --direction`, the app's turn loop (the replay tool on its HibikiCore) and the
  app, seed 1: each speaks the toggled language, its own direction a translation, the other said back (English
  cleanly, Vietnamese garbled, as `fleurs-vi/dev/repeat`'s 54 chrF has it). Raw:
  `/Volumes/data/hibiki-zero-evals/mac/coreml-direction-2026-12-06/`.
