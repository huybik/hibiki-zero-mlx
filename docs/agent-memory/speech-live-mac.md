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
  speaker)", "should able to use builtin mic and builtin speaker, along with heaset mic -> builtin speaker"): Settings
  › Audio picks the microphone and the speaker (`AudioDevice.uid` in user defaults `microphone` and `speaker`, "" the
  system's default; a chosen one not connected refuses to start, with a notice). The engine renders the translation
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
- **Settings:** `.formStyle(.grouped)` in a 420×720 sheet; macOS's default `.columns` form outgrew the 440-pt window,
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
