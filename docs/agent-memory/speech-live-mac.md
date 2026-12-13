# Speech Live on the Mac

Read when touching Speech Live's macOS build (onevoice-ai-challenge `apps/ios/`, `AudioDevices.swift` and the
`#if os(macOS)` paths), its audio devices on the Mac, or replaying its gate and turn loop over WAVs on the Mac.
Back to [CONTEXT.md](../../CONTEXT.md) · [Replay on the Mac](#replay-on-the-mac) · [On the Mac](#on-the-mac). The app
itself, its gate and turn ending: [speech-live](speech-live.md).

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
the model) and the memory warning; in one window, and quitting mid-session keeps the turn in progress (`cancel`).
Launch arguments work as on the phone (`-model NAME`, `--file NAME` from that folder, `-speakAloud NO`, and the Mac's
`-microphone UID -speaker UID`); `--remote` goes last: it takes the next argument as its value, and a stray word after
it (`--remote -speakAloud NO`) is a file to open, so the app opens no window.
A model with the direction table, Core ML or MLX (`HibikiLM`'s `direction` table, `FrameLM.directionIndex`), shows a
switch above the conversation (`LiveSession.direction`, kept in user defaults); `Interpreter` sets it at each turn's
start, and the session log records it per turn.
- **Audio** (`AudioDevices.swift`; user, 2026-12-12: "select input output sources (like input headset, output mac
  speaker)", "should able to use builtin mic and builtin speaker, along with heaset mic -> builtin speaker"; 2026-12-13:
  "make it a dropdown to replace the speaker button"): the dock's speaker button is a menu, as a call app's audio
  menu, of speaking aloud, the microphone and the speaker (`AudioDevice.uid` in user defaults `microphone` and
  `speaker`, "" the system's default; a chosen one not connected refuses to start, with a notice). `DeviceList` keeps
  the lists current through Core Audio listeners. While a voice processing unit exists, Core Audio adds devices to
  the process: a `VPAUAggregateAudioDevice-0x…` and, on every output device, an echo-reference input stream with the
  output's channels (terminal type `spkr` or `hdph`, 0 on the built-in speakers; real mics are `micr`, the built-in
  one 513). Neither opens as a microphone (-10851, 'bfmt'), so `AudioDevices` leaves both out. A choice while a session runs moves it (`AudioIO.use`): the old
  units stop, handing on their last buffers, and new ones start on the same engine, the player's queue waiting; the
  voice gate's room starts over (`VoiceGate.newMicrophone`): the built-in mic's room, kept through BlackHole's digital
  silence, let 27 of a clip's 78 speech frames through after a switch (77 with the reset). The engine renders the translation
  in its manual rendering mode and `DeviceAudio`'s Core Audio units play and listen: Apple's voice processing unit
  with both devices set before it initializes, both its sides at 24 kHz mono (it refuses an output rate other than its
  input's), AGC off, other apps' sound not ducked; with headphones as the speaker (Bluetooth, or the jack's `hdpn`
  data source) no voice processing: a plain output unit, and a plain input unit at the device's own rate (one
  converting the rate gave twice the frames). The speaker's buffers go to the session audio from the render callback
  with their host time (the mixer's tap has none in manual rendering). A device the session uses going away stops it
  (`kAudioHardwarePropertyDevices` through `AudioObjectAddPropertyListener`: the block listener is never removed,
  as Swift hands Core Audio a new block on each call), as does a microphone with no buffer for 6 s (a Bluetooth
  mic changing profile can take a few). A lost buffer still advances its side's sample time, so the session audio
  keeps the gap.
- **Echo voice processing leaves** (`EchoSuppressor.swift`, after it, only where it runs; user, 2026-12-13: "vad
  doesn't seem to work and the recent session it continue after i have stoped speaking"): with a Bluetooth headset's
  mic (Baseus Bowie WM02) and the built-in speakers, voice processing removed none of the translation's echo: in the
  session audio it came 0.27 s late at the speaker's own level (a one-tap fit explained 50-79% of the mic's energy),
  the gate heard it as speech and the turn ran to the stop, the model translating its own English. The two clocks
  differ (the delay steps between 269 and 279 ms; a band's best lag flips the sign of its correlation within seconds), and a waveform
  canceller (frequency-domain NLMS) diverged on it. The suppressor works on magnitudes: per 20 ms hop, a per-bin
  regression of the mic's magnitudes on the speaker's over ~3 s, each delay (≤ 0.6 s) learning only from windows where
  the speaker sounded (−60 dBFS; the model's silence is −72), regularised (+0.1·E[x²]) and capped at 4, at the delay
  that explains most, ±60 ms. Nothing changes until ~1 s of the speaker is learnt; then bins the predicted echo
  dominates go down (−30 dB floor, the echo taken as 6 times stronger: at 2 the gate still heard it to 34.9 s), and an
  80 ms frame left with under −18 dB of the predicted echo (above −45 dBFS) becomes silence, as what remains still
  sounds like speech to Silero. Learning from every window, with no warm-up, it took the user's voice for echo where
  the speaker had played little (before the first translation, at a translation's start, after a device switch) and
  silenced 12-13 frames of clean speech per case; now 0-1. On the two recorded sessions the gate's last speech moved
  41.0 → 26.4 s (Whisper's last word 26.4 s) and 10.4 → 6.6 s (the user said only "Xin chào"; the first second of
  the first translation passes while it learns); file sessions playing the translation (a speaker with no echo)
  silenced no frame and turned none 6 dB down (a session with the speaker silent only moves its gate a hop, 20 ms,
  late); a non-finite mic sample passes as it came and stays out of the averages (in them, it brought the echo back
  for the session); Whisper reads the user's Vietnamese as before; 1 ms per frame. Not yet run live (2026-12-13). Replay: scratch SwiftPM tools linking
  the app's `EchoSuppressor` and `VoiceGate` over a mic and translation WAV pair, and the review's scenarios
  (clean speech under an unrelated translation's onset, a new suppressor mid-translation).
- Why not AVAudioEngine's voice processing (2026-12-12, M4 Pro): it takes the system's default devices only. Chosen
  devices set before it exists are refused; set on its unit afterwards, uninitialized, only a Bluetooth mic with the
  built-in speakers gave sound (the built-in pair, either with Bluetooth out, and Bluetooth both ways gave none, the
  devices not running). Its input node keeps the old device's client format (16 kHz from a Bluetooth headset). A
  private aggregate device without voice processing gave sound for one pair of four. The raw unit gave sound on all
  four.
- On the Mac, voice processing removes everything the Mac plays, other apps' sound and BlackHole's loopback included,
  so a test clip played from the Mac never reaches the model: test voice processing with a voice from outside, and the
  rest with BlackHole as the microphone. A loud test tone on the built-in speakers reached the built-in mic at RMS 0.68
  without voice processing and 0.0007 with it; a Bluetooth headset's mic with the built-in speakers fell from 0.6 to
  0.02–0.2 and did not settle within 8 s.
- **Settings:** no audio devices (the speaker button's menu has them); `.formStyle(.grouped)` in a 420×720 sheet; macOS's default `.columns` form outgrew the 440-pt window,
  the sheet clipped and the About labels cut. Rows are borderless buttons (a release row's default bordered button
  drew a box inside the row).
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
