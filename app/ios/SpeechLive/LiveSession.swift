import AVFoundation
import HibikiCore
import NaturalLanguage
import Observation

/// What the screen shows, and the session behind it: the microphone (or a file) through the
/// voice gate into the interpreter, and the translation out to the speaker and the turn cards.
@MainActor @Observable
final class LiveSession {
    enum Phase: Equatable {
        case noModel
        case loading
        case ready
        case running
        case finishing
        case failed(String)
    }

    struct Turn: Identifiable, Equatable {
        let id: Int
        var text = ""
        var live = true
        /// The language the model answered in; the speaker spoke the other one.
        var output: NLLanguage?
    }

    private(set) var phase: Phase = .noModel
    private(set) var modelName: String?
    private(set) var fileName: String?
    /// Someone speaks: the voice gate is open, from the first speech until it closes 1.6 s after
    /// the last. Its frame-by-frame speech flag drops in each pause between words, up to three
    /// times a second, and each change animates the orb and the status line.
    private(set) var hearing = false
    private(set) var turnActive = false
    private(set) var turns: [Turn] = []
    /// The microphone's newest level, 0–1, for the orb's halos.
    private(set) var micLevel: Float = 0
    private(set) var stats: Interpreter.Stats?
    private(set) var thermal = ProcessInfo.processInfo.thermalState
    private(set) var footprintMB = 0.0
    /// The headphones the translation plays in, while the iPhone's microphone listens; nil on the
    /// phone's speaker, and on the Mac.
    #if os(iOS)
    private(set) var headphones = AudioIO.headphones(in: AVAudioSession.sharedInstance().currentRoute)?.portName
    #else
    let headphones: String? = nil
    let devices = DeviceList()
    /// The microphone and speaker chosen in the speaker button's menu, by `AudioDevice.uid`; "" for the system's
    /// default. A running session moves to a new choice.
    var microphoneUID: String {
        didSet {
            UserDefaults.standard.set(microphoneUID, forKey: "microphone")
            if microphoneUID != oldValue, audio?.listening == true { reroute() }
        }
    }
    var speakerUID: String {
        didSet {
            UserDefaults.standard.set(speakerUID, forKey: "speaker")
            if speakerUID != oldValue { reroute() }
        }
    }
    #endif
    /// The loaded model's direction table ("vi-en", "en-vi"); empty for a model that takes the
    /// direction from the speech.
    private(set) var directions: [String] = []
    /// The way a model with the direction table translates, from the next turn on.
    var direction: String {
        didSet {
            UserDefaults.standard.set(direction, forKey: "direction")
            interpreter.setDirection(direction)
        }
    }
    var notice: String?
    var microphoneDenied = false
    var speakAloud: Bool {
        didSet {
            UserDefaults.standard.set(speakAloud, forKey: "speakAloud")
            speaker.withLock { $0?.setSpeaking(speakAloud) }
        }
    }
    /// Keeps the screen on between sessions too, for runs from the Mac.
    var stayAwake = false
    var showDetails: Bool {
        didSet { UserDefaults.standard.set(showDetails, forKey: "showDetails") }
    }
    var saveAudio: Bool {
        didSet { UserDefaults.standard.set(saveAudio, forKey: "saveAudio") }
    }

    var isActive: Bool { phase == .running || phase == .finishing }
    /// Seconds of speech heard but not yet translated.
    var behindSeconds: Double { Double(stats?.backlog ?? 0) * 0.08 }

    private var interpreter: Interpreter!
    private let listener: Listener
    private let speaker = Locked<AudioIO?>(nil)
    private var audio: AudioIO?
    private var feeder: DispatchSourceTimer?
    private var levelTask: Task<Void, Never>?
    private var nextTurn = 0
    private var sessionLog: SessionLog?
    private var sessionAudio: SessionAudio?
    /// The model to have in memory: the selected one, none while the app is in the background.
    /// `load` sets it, and applies it once no session runs and no load is under way.
    private var wanted: ModelStore.Model?

    init() {
        UserDefaults.standard.register(
            defaults: [
                "speakAloud": true, "saveAudio": true, "showDetails": true, "direction": "vi-en", "microphone": "",
                "speaker": "",
            ])
        #if os(macOS)
        microphoneUID = UserDefaults.standard.string(forKey: "microphone")!
        speakerUID = UserDefaults.standard.string(forKey: "speaker")!
        #endif
        direction = UserDefaults.standard.string(forKey: "direction")!
        speakAloud = UserDefaults.standard.bool(forKey: "speakAloud")
        showDetails = UserDefaults.standard.bool(forKey: "showDetails")
        saveAudio = UserDefaults.standard.bool(forKey: "saveAudio")
        let weights = Bundle.main.url(forResource: "silero_vad_v6_16k", withExtension: "safetensors")!
        listener = Listener(gate: try! VoiceGate(weights: weights))
        let speaker = speaker
        interpreter = Interpreter(
            onEvent: { [weak self] event in
                DispatchQueue.main.async { MainActor.assumeIsolated { self?.handle(event) } }
            },
            onAudio: { pcm in speaker.withLock { $0?.play(pcm) } },
            onTurnAudioEnd: { speaker.withLock { $0?.endTurn() } })
        listener.interpreter = interpreter
        interpreter.setDirection(direction)
        #if os(iOS)
        NotificationCenter.default.addObserver(
            forName: AVAudioSession.routeChangeNotification, object: nil, queue: .main
        ) { [weak self] _ in
            let name = AudioIO.headphones(in: AVAudioSession.sharedInstance().currentRoute)?.portName
            MainActor.assumeIsolated { if self?.headphones != name { self?.headphones = name } }
        }
        #endif
    }

    /// A direction as the screen names it.
    static func name(of direction: String) -> String {
        ["vi-en": "Tiếng Việt → English", "en-vi": "English → Tiếng Việt"][direction] ?? direction
    }

    // MARK: Model

    /// Loads `model`, or frees the model in memory for nil: now, or when the session or the load
    /// under way ends (`finishPlaying`, `handle`).
    func load(_ model: ModelStore.Model?) {
        wanted = model
        guard !isActive, phase != .loading else { return }
        guard let model else {
            phase = .noModel
            modelName = nil
            directions = []
            interpreter.load(nil)
            return
        }
        let isFailed = if case .failed = phase { true } else { false }
        guard model.name != modelName || phase == .noModel || isFailed else { return }
        modelName = model.name
        directions = []
        phase = .loading
        interpreter.load(model.url)
    }

    // MARK: Session

    func toggle() {
        switch phase {
        case .ready: Task { await startMicrophone() }
        case .running: stop()
        default: break
        }
    }

    private func startMicrophone() async {
        guard await AVAudioApplication.requestRecordPermission() else {
            console("microphone access denied")
            microphoneDenied = true
            return
        }
        guard phase == .ready else { return }
        #if os(iOS)
        begin(AudioIO(microphone: true), file: nil)
        #else
        guard let route = chosenRoute(microphone: true) else { return }
        begin(AudioIO(microphone: true, route: route), file: nil)
        #endif
    }

    #if os(macOS)
    /// The devices chosen in the speaker button's menu, or nil with a notice when one the session needs is not
    /// connected.
    private func chosenRoute(microphone needed: Bool) -> AudioRoute? {
        let microphone = AudioDevices.inputs().first { $0.uid == microphoneUID }
        let speaker = AudioDevices.outputs().first { $0.uid == speakerUID }
        if needed, !microphoneUID.isEmpty, microphone == nil {
            notice = "The chosen microphone is not connected."
            return nil
        }
        if !speakerUID.isEmpty, speaker == nil {
            notice = "The chosen speaker is not connected."
            return nil
        }
        return AudioRoute(microphone: microphone, speaker: speaker)
    }

    /// The running session moves to the devices now chosen.
    private func reroute() {
        guard isActive, let audio, let route = chosenRoute(microphone: audio.listening) else { return }
        if audio.listening { listener.newMicrophone() }  // before the new microphone's first frame
        do {
            try audio.use(route)
        } catch {
            notice = "Stopped: the audio could not move to that device: \(error.localizedDescription)"
            cancel()
        }
    }
    #endif

    /// Plays a recording into the session at real-time pace, as if someone spoke it.
    func translate(file url: URL) {
        guard phase == .ready else { return }
        let access = url.startAccessingSecurityScopedResource()
        defer { if access { url.stopAccessingSecurityScopedResource() } }
        let pcm: [Float]
        do {
            pcm = try Audio.read(url)
        } catch {
            notice = "That file could not be read as audio."
            return
        }
        #if os(iOS)
        begin(AudioIO(microphone: false), file: url.lastPathComponent)
        #else
        guard let route = chosenRoute(microphone: false) else { return }
        begin(AudioIO(microphone: false, route: route), file: url.lastPathComponent)
        #endif
        guard phase == .running else { return }
        let frames = pcm.count / Audio.frameSize
        var index = 0
        let timer = DispatchSource.makeTimerSource(queue: DispatchQueue(label: "file", qos: .userInitiated))
        timer.schedule(deadline: .now() + .milliseconds(80), repeating: .milliseconds(80), leeway: .milliseconds(2))
        timer.setEventHandler { [listener, sessionAudio, weak self] in
            guard index < frames else {
                timer.cancel()
                DispatchQueue.main.async { MainActor.assumeIsolated { self?.stop() } }
                return
            }
            let frame = Array(pcm[(index * Audio.frameSize)..<((index + 1) * Audio.frameSize)])
            // The first is heard now, so spoken over the last 80 ms, as a microphone frame is; the
            // rest follow on.
            sessionAudio?.voice(frame, at: index == 0 ? SessionLog.now() - Double(Audio.frameSize) / AudioIO.rate : nil)
            listener.hear(frame)
            index += 1
        }
        feeder = timer
        timer.resume()
    }

    private func begin(_ audio: AudioIO, file: String?) {
        let name = SessionLog.newName()
        if showDetails {
            do {
                sessionLog = try SessionLog(
                    name: name, model: modelName ?? "", source: file ?? "microphone", speaking: speakAloud)
            } catch {
                notice = "The session's measurements could not be saved: \(error.localizedDescription)"
            }
        }
        if saveAudio {
            do {
                sessionAudio = try SessionAudio(name: name)
            } catch {
                notice = "The session's audio could not be saved: \(error.localizedDescription)"
            }
        }
        listener.reset()
        interpreter.beginSession(log: sessionLog)
        audio.sessionAudio = sessionAudio
        audio.onFrame = { [listener] pcm in listener.hear(pcm) }
        audio.onInterrupted = { [weak self] message in
            MainActor.assumeIsolated {
                self?.notice = message
                self?.cancel()
            }
        }
        do {
            try audio.start(speaking: speakAloud)
        } catch {
            audio.stop()
            interpreter.cancel()
            sessionLog?.discard()
            sessionLog = nil
            sessionAudio?.discard()
            sessionAudio = nil
            phase = .finishing  // `sessionEnded` returns to ready
            notice = "The audio could not start: \(error.localizedDescription)"
            return
        }
        self.audio = audio
        speaker.withLock { $0 = audio }
        fileName = file
        phase = .running
        startLevels()
    }

    /// Stops listening; the turn in progress is translated to its end.
    func stop() {
        guard phase == .running else { return }
        phase = .finishing
        feeder?.cancel()
        feeder = nil
        audio?.stopMicrophone()
        listener.finish()
    }

    /// Ends at once, dropping the turn in progress: iOS refuses GPU work in the background.
    func cancel() {
        guard isActive else { return }
        feeder?.cancel()
        feeder = nil
        // The turn in progress ends after the files close, so its text is saved now.
        if let turn = turns.last, turn.live {
            let text = turn.text.trimmingCharacters(in: .whitespacesAndNewlines)
            if !text.isEmpty { sessionAudio?.text(text) }
        }
        closeAudio()
        interpreter.cancel()
        phase = .finishing
    }

    /// Ends the session at once and frees the model, which iOS would keep in memory while the
    /// app waits in the background; `load` brings it back on return.
    func leaveForeground() {
        if isActive {
            cancel()
            notice = "Translation stops when Speech Live leaves the screen."
        }
        load(nil)
    }

    func clear() {
        turns.removeAll { !$0.live }
    }

    private func closeAudio() {
        speaker.withLock { $0 = nil }
        audio?.stop()
        audio = nil
        if let failure = sessionAudio?.close() { notice = failure }
        sessionAudio = nil
    }

    // MARK: Events

    private func handle(_ event: Interpreter.Event) {
        switch event {
        case .loaded(let name, let directions):
            guard name == modelName else { return }
            self.directions = directions
            if !directions.isEmpty, !directions.contains(direction) { direction = directions[0] }
            console(
                "loaded \(name); footprint \(Int(SessionLog.footprintMB())) MB, \(Int(SessionLog.availableMB())) MB left")
            phase = .ready
            load(wanted)
        case .failed(let message):
            guard phase == .loading else {
                notice = message
                return
            }
            phase = .failed(message)
            if wanted?.name != modelName { load(wanted) }
        case .turnStarted:
            console("turn started")
            turns.append(Turn(id: nextTurn))
            nextTurn += 1
            turnActive = true
        case .text(let text):
            guard let last = turns.indices.last else { return }
            turns[last].text += text
            // A piece with a space starts a word: name the language again as each word comes.
            if text.contains(" ") { nameLanguage(of: last) }
        case .turnEnded:
            turnActive = false
            guard let last = turns.indices.last else { return }
            turns[last].live = false
            turns[last].text = turns[last].text.trimmingCharacters(in: .whitespacesAndNewlines)
            nameLanguage(of: last)
            console("turn: \(turns[last].text)")
            if turns[last].text.isEmpty {
                turns.remove(at: last)  // a sound the model did not translate
            } else {
                sessionAudio?.text(turns[last].text)
            }
        case .sessionEnded:
            guard isActive else { return }
            if let stats { console(String(format: "session ended; model %.0f ms per 80 ms frame", stats.msPerFrame)) }
            phase = .finishing
            Task { await finishPlaying() }
        case .stats(let stats):
            self.stats = stats
        }
    }

    /// A turn's language once it has two words.
    private func nameLanguage(of turn: Int) {
        guard turns[turn].text.split(separator: " ").count >= 2 else { return }
        let recognizer = NLLanguageRecognizer()
        recognizer.languageConstraints = [.english, .vietnamese]
        recognizer.processString(turns[turn].text)
        turns[turn].output = recognizer.dominantLanguage
    }

    /// Lets the last translation play out, then closes the audio and the session's files, and
    /// applies a `load` asked for during the session.
    private func finishPlaying() async {
        let deadline = Date().addingTimeInterval(30)
        while let audio, audio.queuedSeconds > 0.05, Date() < deadline {
            try? await Task.sleep(for: .milliseconds(100))
        }
        if let sessionLog { console("summary\n" + sessionLog.close()) }
        sessionLog = nil
        closeAudio()
        turnActive = false
        hearing = false
        phase = .ready
        load(wanted)
    }

    // MARK: Levels

    /// Samples the microphone and speaker levels 12.5 times a second while a session runs.
    private func startLevels() {
        levelTask?.cancel()
        levelTask = Task { [weak self] in
            while !Task.isCancelled, let self, isActive {
                let input = listener.takePeak()
                let output = audio?.takeOutputPeak() ?? 0
                micLevel = pow(min(input, 1), 0.6)  // read only while hearing
                // Set only on a change, so the views that show them update only then.
                let open = isActive && listener.isOpen
                if hearing != open { hearing = open }
                let state = ProcessInfo.processInfo.thermalState
                if thermal != state { thermal = state }
                let footprint = SessionLog.footprintMB()
                // Shown in tenths of a GB.
                if showDetails, (footprint / 102.4).rounded() != (footprintMB / 102.4).rounded() {
                    footprintMB = footprint
                }
                if let sessionLog {
                    let playback = audio?.playback ?? (lead: 0, stalls: 0)
                    let cpu = SessionLog.cpuSeconds()  // this task runs on the main thread
                    sessionLog.level(
                        SessionLog.Level(
                            t: sessionLog.time(SessionLog.now()), micDb: Double(20 * log10(max(input, 1e-6))),
                            speakerDb: Double(20 * log10(max(output, 1e-6))), speech: listener.isSpeech,
                            queuedS: audio?.queuedSeconds ?? 0, leadS: playback.lead, stalls: playback.stalls,
                            footprintMB: footprint, availableMB: SessionLog.availableMB(),
                            thermal: thermal.rawValue, cpuS: cpu.app, mainCpuS: cpu.thread))
                }
                try? await Task.sleep(for: .milliseconds(80))
            }
        }
    }
}

/// The voice gate between the audio thread (or the file feeder) and the interpreter.
final class Listener: @unchecked Sendable {
    weak var interpreter: Interpreter?
    private let gate: VoiceGate
    private let lock = NSLock()
    private var peak: Float = 0
    private var speech = false
    private var open = false

    init(gate: VoiceGate) {
        self.gate = gate
    }

    var isSpeech: Bool { lock.withLock { speech } }
    /// The gate let its newest frame through: speech, or a pause inside it.
    var isOpen: Bool { lock.withLock { open } }

    func takePeak() -> Float {
        lock.withLock {
            defer { peak = 0 }
            return peak
        }
    }

    func reset() {
        lock.withLock {
            gate.reset()
            speech = false
            open = false
            peak = 0
        }
    }

    func newMicrophone() {
        lock.withLock { gate.newMicrophone() }
    }

    func hear(_ pcm: [Float]) {
        let frames = lock.withLock {
            peak = max(peak, pcm.reduce(0) { max($0, abs($1)) })
            let frames = gate(pcm)
            speech = gate.speech
            if let last = frames.last { open = last.voiced }
            return frames
        }
        interpreter?.submit(frames, at: SessionLog.now())
    }

    /// The input ended: the frames the gate still holds, then the end of the session.
    func finish() {
        let frames = lock.withLock {
            speech = false
            return gate.flush()
        }
        interpreter?.endSession(after: frames, at: SessionLog.now())
    }
}

/// A value shared between threads.
final class Locked<Value>: @unchecked Sendable {
    private var value: Value
    private let lock = NSLock()

    init(_ value: Value) {
        self.value = value
    }

    func withLock<T>(_ body: (inout Value) -> T) -> T {
        lock.withLock { body(&value) }
    }
}
