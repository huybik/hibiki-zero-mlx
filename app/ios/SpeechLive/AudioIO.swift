import Accelerate
import AVFoundation

/// One session's audio: the microphone in, as 80 ms frames at 24 kHz, and the translated speech
/// out, through one engine. The iPhone's own microphone always listens. With headphones on
/// (wired or Bluetooth), the translation plays in them: Bluetooth ones play as A2DP, never as a
/// headset with its own microphone, and a wired headset's microphone is passed over. On the
/// phone's speaker, Apple's voice processing removes the translation's echo from what the
/// microphone hears, so the phone can speak out loud while it listens; headphones leave no echo
/// to remove, so it is off. On the Mac, the engine renders the translation for `DeviceAudio`,
/// which plays it on the speaker chosen in the speaker button's menu and listens on the chosen microphone (the
/// system's defaults where none is chosen), with voice processing unless the speaker is headphones,
/// and `EchoSuppressor` after it for the echo voice processing leaves in (with a Bluetooth headset's
/// microphone and the Mac's speakers, all of it).
///
/// The translation is held until `lead` of it is ready, then plays without gaps. If the model
/// falls behind real time and the speaker runs dry inside a turn, the lead doubles, so a slow
/// device plays longer stretches instead of word by word.
final class AudioIO {
    static let rate = 24_000.0
    private static let firstLead = Int(0.32 * rate)
    private static let maxLead = Int(6 * rate)

    /// Each 1920-sample microphone frame, on the engine's tap thread (on the Mac, `DeviceAudio`'s queue).
    var onFrame: (([Float]) -> Void)?
    /// A call or another app took the audio, or a new route failed to start (on the Mac, a device
    /// went away or gave no sound); on the main queue.
    var onInterrupted: ((String) -> Void)?
    /// Receives what the microphone hears and what the speaker plays.
    var sessionAudio: SessionAudio?

    private let microphone: Bool
    #if os(macOS)
    private var route: AudioRoute
    private var devices: DeviceAudio?
    #endif
    private let engine = AVAudioEngine()
    private let player = AVAudioPlayerNode()
    private let format = AVAudioFormat(standardFormatWithSampleRate: rate, channels: 1)!
    private var converter: AVAudioConverter?
    private var outputConverter: AVAudioConverter?  // the speaker's audio to 24 kHz mono, for `sessionAudio` and `echo`
    private var inputNext: AVAudioFramePosition?  // the sample time a microphone buffer follows on at
    private var outputNext: AVAudioFramePosition?  // and a speaker buffer
    private var echo: EchoSuppressor?  // on the Mac, with voice processing
    private var inputPosition = 0  // on the session audio's timeline, at 24 kHz: after the newest microphone sample
    private var outputPosition = 0  // and the newest speaker sample
    private var samples: [Float] = []  // microphone audio short of a frame
    private var observers: [NSObjectProtocol] = []
    /// The microphone is on: from `start` to `stopMicrophone`.
    private(set) var listening = false

    private let lock = NSLock()
    private var speaking = true
    private var waiting: [Float] = []  // translated audio held until the lead fills
    private var scheduled = 0  // samples handed to the player
    private var rendered = 0  // samples it has rendered; the speaker plays them an output latency later
    private var lead = firstLead
    private var turnStarted = false  // this turn's audio has begun playing
    private var stalls = 0
    private var outputPeak: Float = 0
    private var generation = 0  // restarts of the player; a buffer's render counts only in its own

    #if os(iOS)
    init(microphone: Bool) {
        self.microphone = microphone
    }
    #else
    init(microphone: Bool, route: AudioRoute) {
        self.microphone = microphone
        self.route = route
    }
    #endif

    func start(speaking: Bool) throws {
        self.speaking = speaking
        #if os(iOS)
        let center = NotificationCenter.default
        observers.append(
            center.addObserver(forName: .AVAudioEngineConfigurationChange, object: engine, queue: .main) {
                [weak self] _ in
                // Stopped by the change; already running if a route change restarted it first.
                guard let self, !self.engine.isRunning else { return }
                self.restart()
            })
        let session = AVAudioSession.sharedInstance()
        if microphone {
            try session.setCategory(
                .playAndRecord, mode: .default, options: [.defaultToSpeaker, .allowBluetoothA2DP])
        } else {
            try session.setCategory(.playback, mode: .default)
        }
        try session.setActive(true)

        // Headphones put on or taken off: the engine may go on without a configuration change, so
        // the microphone's setup follows the route here too. Taken off, the speaker is hushed at
        // once, before voice processing is back on to keep the translation out of the microphone.
        observers.append(
            center.addObserver(forName: AVAudioSession.routeChangeNotification, object: session, queue: nil) {
                [weak self] note in
                let reason = note.userInfo?[AVAudioSessionRouteChangeReasonKey] as? UInt
                if reason == AVAudioSession.RouteChangeReason.oldDeviceUnavailable.rawValue { self?.player.volume = 0 }
                DispatchQueue.main.async {
                    guard let self else { return }
                    if self.listening && !self.processingFitsRoute { self.restart() }
                    self.player.volume = self.lock.withLock { self.speaking } ? 1 : 0
                }
            })
        observers.append(
            center.addObserver(forName: AVAudioSession.interruptionNotification, object: session, queue: .main) {
                [weak self] note in
                let kind = (note.userInfo?[AVAudioSessionInterruptionTypeKey] as? UInt)
                    .flatMap(AVAudioSession.InterruptionType.init)
                if kind == .began { self?.onInterrupted?("Stopped: another app took the audio.") }
            })
        #else
        try engine.enableManualRenderingMode(.realtime, format: format, maximumFrameCount: 4096)
        #endif

        engine.attach(player)
        engine.connect(player, to: engine.mainMixerNode, format: format)
        #if os(iOS)
        installSpeaker()
        if microphone { try installMicrophone() }
        #endif
        engine.prepare()
        try engine.start()
        player.volume = speaking ? 1 : 0
        player.play()
        #if os(macOS)
        try startDevices(microphone: microphone)
        #endif
    }

    /// Stops listening; the translation already queued keeps playing.
    func stopMicrophone() {
        guard listening else { return }
        listening = false
        #if os(iOS)
        engine.inputNode.removeTap(onBus: 0)
        #else
        devices?.stopMicrophone()
        #endif
    }

    func stop() {
        observers.forEach(NotificationCenter.default.removeObserver)
        observers = []
        #if os(macOS)
        devices?.stop()  // before the player: the units pull from the engine
        devices = nil
        #endif
        player.stop()
        engine.mainMixerNode.removeTap(onBus: 0)
        stopMicrophone()
        engine.stop()
        #if os(iOS)
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
        #endif
    }

    func setSpeaking(_ on: Bool) {
        lock.withLock { speaking = on }
        player.volume = on ? 1 : 0
    }

    /// Seconds of translated speech not yet played.
    var queuedSeconds: Double {
        lock.withLock { Double(scheduled - rendered + waiting.count) / Self.rate }
    }

    /// The seconds of translation the player waits for before it plays, and how many times the
    /// speaker ran dry inside a turn.
    var playback: (lead: Double, stalls: Int) {
        lock.withLock { (Double(lead) / Self.rate, stalls) }
    }

    /// The loudest sample the speaker played since the last call.
    func takeOutputPeak() -> Float {
        lock.withLock {
            defer { outputPeak = 0 }
            return outputPeak
        }
    }

    /// Translated audio at 24 kHz, in order, from one thread at a time.
    func play(_ pcm: [Float]) {
        guard !pcm.isEmpty else { return }
        let ready: [Float]? = lock.withLock {
            guard speaking else { return nil }
            if waiting.isEmpty && scheduled > rendered { return pcm }
            if waiting.isEmpty && turnStarted {  // ran dry inside a turn: the model is slower than speech
                lead = min(lead * 2, Self.maxLead)
                stalls += 1
            }
            waiting += pcm
            guard waiting.count >= lead else { return nil }
            defer {
                waiting = []
                turnStarted = true
            }
            return waiting
        }
        if let ready { schedule(ready) }
    }

    /// The turn's translation is complete: play what is held.
    func endTurn() {
        let held: [Float] = lock.withLock {
            defer {
                waiting = []
                turnStarted = false
            }
            return waiting
        }
        if !held.isEmpty { schedule(held) }
    }

    /// Call without `lock` held: the player waits on the engine, which a restart holds while the
    /// render callbacks, which take `lock`, finish.
    private func schedule(_ pcm: [Float]) {
        guard let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(pcm.count))
        else { return }
        buffer.frameLength = AVAudioFrameCount(pcm.count)
        pcm.withUnsafeBufferPointer { buffer.floatChannelData![0].update(from: $0.baseAddress!, count: pcm.count) }
        let generation = lock.withLock {
            scheduled += pcm.count
            return generation
        }
        player.scheduleBuffer(buffer, completionCallbackType: .dataRendered) { [weak self] _ in
            guard let self else { return }
            self.lock.withLock { if self.generation == generation { self.rendered += pcm.count } }
        }
    }

    /// What the speaker plays: its peak for the level bars, its audio for `sessionAudio` and `echo`.
    private func played(_ buffer: AVAudioPCMBuffer, at time: AVAudioTime) {
        let level = peak(buffer)
        lock.withLock { outputPeak = max(outputPeak, level) }
        guard sessionAudio != nil || echo != nil else { return }
        guard let pcm = samples24k(buffer, converter: &outputConverter) else { return }
        let place = placement(buffer, at: time, next: &outputNext)
        if let place { outputPosition = Int((place * Self.rate).rounded()) }
        echo?.played(pcm, at: outputPosition)
        outputPosition += pcm.count
        sessionAudio?.translation(pcm, at: place)
    }

    #if os(iOS)
    private func installSpeaker() {
        outputNext = nil
        engine.mainMixerNode.installTap(onBus: 0, bufferSize: 1024, format: nil) { [weak self] buffer, time in
            self?.played(buffer, at: time)
        }
    }

    /// The headphones the route plays to, if any.
    static func headphones(in route: AVAudioSessionRouteDescription) -> AVAudioSessionPortDescription? {
        route.outputs.first { [.headphones, .bluetoothA2DP, .bluetoothLE].contains($0.portType) }
    }

    /// Voice processing is on exactly when no headphones play. Headphones put on or taken off
    /// change this, and the restart sets the iPhone's microphone again, which a wired headset
    /// took; a restart always makes it true, so restarts cannot follow one another.
    private var processingFitsRoute: Bool {
        engine.inputNode.isVoiceProcessingEnabled
            == (Self.headphones(in: AVAudioSession.sharedInstance().currentRoute) == nil)
    }

    /// Call with the engine stopped: voice processing changes only then.
    private func installMicrophone() throws {
        let session = AVAudioSession.sharedInstance()
        if let phone = session.availableInputs?.first(where: { $0.portType == .builtInMic }) {
            try session.setPreferredInput(phone)
        }
        let processing = Self.headphones(in: session.currentRoute) == nil
        let input = engine.inputNode
        if input.isVoiceProcessingEnabled != processing { try input.setVoiceProcessingEnabled(processing) }
        if processing { input.isVoiceProcessingAGCEnabled = false }  // the model's own level stage sets the level
        let source = input.outputFormat(forBus: 0)
        guard source.sampleRate > 0, let converter = AVAudioConverter(from: source, to: format) else {
            throw AudioError.noMicrophone
        }
        self.converter = converter
        samples = []
        inputNext = nil
        input.installTap(onBus: 0, bufferSize: 2048, format: source) { [weak self] buffer, time in
            self?.capture(buffer, at: time)
        }
        listening = true
    }
    #endif

    private func capture(_ buffer: AVAudioPCMBuffer, at time: AVAudioTime) {
        guard let pcm = samples24k(buffer, converter: &converter) else { return }
        let place = placement(buffer, at: time, next: &inputNext)
        if let place { inputPosition = Int((place * Self.rate).rounded()) }
        inputPosition += pcm.count
        samples += pcm
        var start = 0
        while samples.count - start >= 1920 {
            let frame = Array(samples[start..<(start + 1920)])
            onFrame?(echo.map { $0(frame, at: inputPosition - samples.count + start) } ?? frame)
            start += 1920
        }
        samples.removeFirst(start)
        sessionAudio?.voice(pcm, at: place)
    }

    /// Reads mono 24 kHz Float32 samples directly when `buffer` already matches `format`,
    /// avoiding `AVAudioConverter` overhead on the common macOS path.
    private func samples24k(_ buffer: AVAudioPCMBuffer, converter: inout AVAudioConverter?) -> [Float]? {
        let fmt = buffer.format
        if fmt.sampleRate == Self.rate, fmt.channelCount == 1, fmt.commonFormat == .pcmFormatFloat32,
            let data = buffer.floatChannelData
        {
            let count = Int(buffer.frameLength)
            guard count > 0 else { return nil }
            return Array(UnsafeBufferPointer(start: data[0], count: count))
        }
        if converter?.inputFormat != fmt { converter = AVAudioConverter(from: fmt, to: format) }
        guard let converter else { return nil }
        return resample(buffer, with: converter)
    }

    #if os(iOS)
    /// A new route (headphones) stops the engine, or needs the microphone set up again:
    /// start it again on the new devices.
    private func restart() {
        engine.stop()
        player.stop()  // the engine's stop leaves it playing, and its `play` would do nothing
        engine.mainMixerNode.removeTap(onBus: 0)
        installSpeaker()
        if listening {  // after `stopMicrophone`, the microphone stays off
            engine.inputNode.removeTap(onBus: 0)
            listening = false
            do {
                try installMicrophone()
            } catch {
                onInterrupted?("Stopped: the microphone could not start on the new audio device.")
                return
            }
        }
        lock.withLock {
            generation += 1  // the stopped player's buffers are gone, rendered or not
            scheduled = 0
            rendered = 0
            waiting = []
            turnStarted = false
        }
        do {
            try engine.start()
            player.play()
        } catch {
            onInterrupted?("Stopped: the audio device changed.")
        }
    }
    #else
    /// Moves to `route` while the session runs: the translation waits in the player meanwhile,
    /// and the session audio keeps its timeline, with the switch's gap.
    func use(_ route: AudioRoute) throws {
        devices?.stop()  // hands on its last buffers first
        devices = nil
        self.route = route
        try startDevices(microphone: listening)
    }

    /// Starts the units that play the engine's audio and hand on the microphone's.
    private func startDevices(microphone: Bool) throws {
        samples = []
        inputNext = nil
        outputNext = nil
        converter = nil
        let devices = try DeviceAudio(
            route: route, microphone: microphone, format: format, render: engine.manualRenderingBlock,
            onInput: { [weak self] in self?.capture($0, at: $1) },
            onOutput: { [weak self] in self?.played($0, at: $1) },
            onFailure: { [weak self] in self?.onInterrupted?($0) })
        self.devices = devices
        echo = devices.processing ? EchoSuppressor() : nil  // a new echo to learn
        do {
            try devices.start()
        } catch {
            self.devices = nil
            echo = nil
            listening = false
            throw error
        }
        listening = microphone
    }
    #endif
}

enum AudioError: LocalizedError {
    case noMicrophone
    case noSpeaker
    var errorDescription: String? {
        switch self {
        case .noMicrophone: "No microphone is available."
        case .noSpeaker: "No speaker is available."
        }
    }
}

/// Where `SessionAudio` puts a tap's `buffer`: nil when it follows on from the buffer before
/// (`next`, the sample time after that one), else the host time of its first sample, in
/// `SessionLog.now()` seconds. Moves `next` past it.
private func placement(_ buffer: AVAudioPCMBuffer, at time: AVAudioTime, next: inout AVAudioFramePosition?) -> Double? {
    let follows = time.isSampleTimeValid && time.sampleTime == next
    next = time.isSampleTimeValid ? time.sampleTime + AVAudioFramePosition(buffer.frameLength) : nil
    if follows { return nil }
    guard time.isHostTimeValid else {
        console("an audio buffer came without a host time: the session audio goes on without a gap")
        return nil
    }
    return AVAudioTime.seconds(forHostTime: time.hostTime)
}

/// `buffer` as mono 24 kHz samples; `converter` keeps its state from one buffer to the next.
private func resample(_ buffer: AVAudioPCMBuffer, with converter: AVAudioConverter) -> [Float]? {
    let capacity = AVAudioFrameCount(Double(buffer.frameLength) * AudioIO.rate / buffer.format.sampleRate) + 64
    guard let out = AVAudioPCMBuffer(pcmFormat: converter.outputFormat, frameCapacity: capacity) else { return nil }
    var fed = false
    var error: NSError?
    converter.convert(to: out, error: &error) { _, status in
        if fed {
            status.pointee = .noDataNow
            return nil
        }
        fed = true
        status.pointee = .haveData
        return buffer
    }
    guard error == nil, out.frameLength > 0 else { return nil }
    return Array(UnsafeBufferPointer(start: out.floatChannelData![0], count: Int(out.frameLength)))
}

private func peak(_ buffer: AVAudioPCMBuffer) -> Float {
    guard let data = buffer.floatChannelData, buffer.frameLength > 0 else { return 0 }
    var maxMag: Float = 0
    vDSP_maxmgv(data[0], 1, &maxMag, vDSP_Length(buffer.frameLength))
    return maxMag
}
