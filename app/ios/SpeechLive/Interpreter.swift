import Foundation
import HibikiCore
#if os(iOS)
import UIKit
#endif

/// Runs the model on its own thread, one turn at a time, and only while someone speaks.
///
///     listening ──voiced frame──▶ hearing ──gate closes──▶ finishing ──model done──▶ listening
///     (no model work)             (one step a frame)        (end of input, then
///                                                            silence until done)
///
/// A turn starts at the first frame the voice gate lets through and ends when the gate closes
/// (1.6 s without speech). The model then hears the end-of-input marker and silence until it
/// finishes the translation, as the Mac app does after Stop, and the session starts fresh for
/// the next turn: each turn's direction comes from its own speech, so two people can take turns
/// in Vietnamese and English; a model with the direction table translates each turn the way the
/// user set at its start. Frames that arrive meanwhile wait in the inbox.
///
/// All MLX work happens on this thread: mlx-swift holds one lock across threads, and iOS stops
/// GPU work in the background, so the owner cancels when the app leaves the foreground.
final class Interpreter {
    enum Event {
        /// A model's folder name, and its direction table's entries (none: it takes the
        /// direction from the speech).
        case loaded(String, directions: [String])
        case failed(String)
        case turnStarted
        /// Text the model added to the current turn.
        case text(String)
        case turnEnded
        case sessionEnded
        case stats(Stats)
    }

    struct Stats {
        /// Mean model time per 80 ms frame over the last steps.
        var msPerFrame: Double
        /// Frames heard but not yet through the model.
        var backlog: Int
    }

    /// The Mac app's ending rule after the end of input: at most 8 s of silence, at least 5 s
    /// unless the model writes its end-of-text token, then stop after 1 s without a word. A
    /// translation that ends a sentence also stops after 1 s without a word: past that pause
    /// the students invent new sentences ("What are you doing? He backed. He asked me what you
    /// were about."). On the phone's own recordings, 3 seeds, this cut 13 of 45 turns, each
    /// after its translation; a next sentence of the speaker's started within 0.9 s.
    private static let maxDrain = 100
    private static let minDrain = 62
    private static let padStop = 12
    /// The model repeats itself on long input, so a turn ends after 90 s of speech.
    private static let maxTurnFrames = 1125
    private static let silence = [Float](repeating: 0, count: Audio.frameSize)

    private enum Message {
        /// A model's folder, or nil to free the model.
        case load(URL?)
        /// iOS asked for memory back.
        case releaseCache
        case begin(SessionLog?)
        /// A frame, and when it left the voice gate (`SessionLog.now()`).
        case frame(GatedFrame, at: Double)
        case endSession
        case cancel
    }

    private let onEvent: (Event) -> Void
    private let onAudio: ([Float]) -> Void
    private let onTurnAudioEnd: () -> Void
    private let inbox = Inbox<Message>()
    private let flags = NSLock()
    private var accepting = false  // frames are taken between beginSession and endSession
    private var cancelled = false
    private var direction: String?  // the way to translate the next turn, for a model with the table

    // Owned by the thread.
    private var translator: Translator?
    private var pad = 3
    private var inTurn = false
    private var heard = 0
    private var lowPass = LowPass()
    private var quiet = 0
    private var done = false
    private var times: [Double] = []
    private var steps = 0
    private var log: SessionLog?
    private var turn = TurnTimes()

    /// What the session log keeps of the turn in progress, in `SessionLog.now()` seconds.
    private struct TurnTimes {
        var start = 0.0
        var firstText: Double?
        var speechEnd: Double?
        var drained = 0
        var text = ""
    }

    /// The callbacks run on the interpreter thread.
    init(
        onEvent: @escaping (Event) -> Void, onAudio: @escaping ([Float]) -> Void,
        onTurnAudioEnd: @escaping () -> Void
    ) {
        self.onEvent = onEvent
        self.onAudio = onAudio
        self.onTurnAudioEnd = onTurnAudioEnd
        let thread = Thread { [weak self] in self?.run() }
        thread.name = "interpreter"
        thread.stackSize = 8 << 20
        thread.qualityOfService = .userInteractive
        thread.start()
        #if os(iOS)
        NotificationCenter.default.addObserver(
            forName: UIApplication.didReceiveMemoryWarningNotification, object: nil, queue: nil
        ) { [inbox] _ in inbox.put([.releaseCache]) }
        #endif
    }

    /// Loads the model in `directory` in place of the one in memory; nil only frees it.
    func load(_ directory: URL?) { inbox.put([.load(directory)]) }

    /// The way a model with the direction table translates from the next turn on ("vi-en").
    func setDirection(_ value: String) { flags.withLock { direction = value } }

    /// `log` receives each step and turn of the session.
    func beginSession(log: SessionLog?) {
        flags.withLock {
            accepting = true
            cancelled = false
            inbox.put([.begin(log)])
        }
    }

    /// Frames as they leave the voice gate, `at` that time (`SessionLog.now()`).
    func submit(_ frames: [GatedFrame], at time: Double) {
        guard flags.withLock({ accepting }), !frames.isEmpty else { return }
        inbox.put(frames.map { .frame($0, at: time) })
    }

    /// No more input: finish the turn in progress, then report `sessionEnded`.
    func endSession(after frames: [GatedFrame], at time: Double) {
        flags.withLock {
            guard accepting else { return }
            accepting = false
            inbox.put(frames.map { .frame($0, at: time) } + [.endSession])
        }
    }

    /// Drops the turn in progress and the frames not yet heard, then reports `sessionEnded`.
    func cancel() {
        flags.withLock {
            accepting = false
            cancelled = true
            inbox.cancelSession(replacingWith: .cancel) { message in
                switch message {
                case .begin, .frame, .endSession, .cancel: true
                case .load, .releaseCache: false
                }
            }
        }
    }

    private var isCancelled: Bool { flags.withLock { cancelled } }

    private func run() {
        while true {
            switch inbox.take() {
            case .load(let directory): loadModel(directory)
            case .releaseCache: if translator != nil { Translator.clearCache() }
            case .begin(let log): self.log = log
            case .frame(let frame, let time): hear(frame, at: time)
            case .endSession:
                finishTurn()
                guard !isCancelled else { continue }  // `cancel` reports the end
                log = nil
                onEvent(.sessionEnded)
            case .cancel:
                if inTurn {
                    translator?.reset()
                    endTurn(stop: "cancel")
                }
                flags.withLock { cancelled = false }
                log = nil
                onEvent(.sessionEnded)
            }
        }
    }

    private func loadModel(_ directory: URL?) {
        // Free the old model before loading the next, with the freed buffers MLX keeps for reuse.
        if translator != nil {
            translator = nil
            Translator.clearCache()
            console("freed the model; footprint \(Int(SessionLog.footprintMB())) MB")
        }
        guard let directory else { return }
        do {
            // Samples as the model's `lm_gen_config` says, as training's evaluation scored it. In a
            // pool: this thread drains none by itself, and a load runs on each return to the app.
            let loaded = try autoreleasepool { try Translator(directory: directory, cacheLimit: 256 << 20) }
            pad = loaded.vocabulary.pieces.firstIndex(of: "<pad>") ?? 3
            translator = loaded
            onEvent(.loaded(directory.lastPathComponent, directions: loaded.config.directions))
        } catch {
            onEvent(.failed("The model in \(directory.lastPathComponent) did not load: \(error)"))
        }
    }

    private func hear(_ frame: GatedFrame, at time: Double) {
        guard let translator else { return }
        if !inTurn {
            guard frame.voiced else { return }  // nobody speaks: the model rests
            if let wanted = flags.withLock({ direction }), translator.config.directions.contains(wanted) {
                translator.direction = wanted
            }
            inTurn = true
            heard = 0
            lowPass = LowPass()
            turn = TurnTimes(start: time)
            onEvent(.turnStarted)
        }
        guard frame.voiced, heard < Self.maxTurnFrames else {
            finishTurn()
            return
        }
        heard += 1
        if frame.speech { turn.speechEnd = time }
        step(heardAt: time) { try translator.step(lowPass(frame.pcm)) }
    }

    private func finishTurn() {
        guard inTurn, let translator else { return }
        quiet = 0
        done = false
        step { try translator.endInput() }
        var drained = 1
        let endsSentence = { ".?!".contains(self.turn.text.trimmingCharacters(in: .whitespacesAndNewlines).last ?? " ") }
        while inTurn && !isCancelled
            && !(done || drained >= Self.maxDrain || (quiet >= Self.padStop && (drained >= Self.minDrain || endsSentence())))
        {
            step { try translator.step(Self.silence) }
            drained += 1
        }
        guard inTurn, !isCancelled else { return }  // `cancel` resets the session
        turn.drained = drained
        if let tail = try? translator.flush() {
            onAudio(tail.pcm)
            addText(tail.text)
        }
        onTurnAudioEnd()
        translator.reset()
        endTurn(stop: done ? "eos" : drained >= Self.maxDrain ? "limit" : drained >= Self.minDrain ? "quiet" : "sentence")
    }

    private func endTurn(stop: String) {
        inTurn = false
        if let log {
            log.turn(
                SessionLog.Turn(
                    start: log.time(turn.start), firstText: turn.firstText.map(log.time),
                    speechEnd: turn.speechEnd.map(log.time), end: log.time(SessionLog.now()), heard: heard,
                    drained: turn.drained, stop: stop, direction: translator?.direction, text: turn.text))
        }
        onEvent(.turnEnded)
    }

    private func addText(_ text: String) {
        guard !text.isEmpty else { return }
        if turn.firstText == nil && !text.allSatisfy(\.isWhitespace) { turn.firstText = SessionLog.now() }
        turn.text += text
        onEvent(.text(text))
    }

    /// Runs one model step and passes on its text and audio. `heardAt` is when a heard frame
    /// left the gate; drain steps have none.
    private func step(heardAt: Double? = nil, _ run: () throws -> Translator.Output) {
        let out: Translator.Output
        do {
            out = try run()
        } catch {
            translator?.reset()
            onEvent(.failed("The translation stopped: \(error)"))
            onTurnAudioEnd()  // play what is held, or the session waits for it to end
            endTurn(stop: "error")
            return
        }
        if let log {
            let t = out.timing
            let mlx = Translator.mlxMemoryMB()
            let now = SessionLog.now()
            log.step(
                SessionLog.Step(
                    t: log.time(now), drain: heardAt == nil, lag: heardAt.map { now - $0 },
                    lmStartMs: 1000 * t.lmStart, decodeMs: 1000 * t.decode, encodeMs: 1000 * t.encode,
                    encodeWaitMs: 1000 * t.encodeWait, lmWaitMs: 1000 * t.lmWait, lmTrunkMs: 1000 * t.lmTrunk,
                    lmHeadsMs: 1000 * t.lmHeads, lmHostMs: 1000 * t.lmHost, backlog: inbox.count,
                    mlxActiveMB: mlx.active, mlxCacheMB: mlx.cache))
        }
        onAudio(out.pcm)
        addText(out.text)
        for token in out.textTokens {
            if token == translator?.vocabulary.eos {
                done = true
            } else if token > pad {
                done = false
                quiet = 0
            } else {
                quiet += 1
            }
        }
        times.append(out.timing.total)
        if times.count > 50 { times.removeFirst(times.count - 50) }
        steps += 1
        // 2.5 times a second, as the screen redraws for each, and at once as a turn starts: the
        // backlog sent last, in the drain before, would show as the new turn's.
        if steps % 5 == 0 || (heardAt != nil && heard == 1) {
            onEvent(
                .stats(
                    Stats(
                        msPerFrame: 1000 * times.reduce(0, +) / Double(times.count),
                        backlog: inbox.count)))
        }
    }
}

/// A blocking first-in, first-out queue between threads.
final class Inbox<Item> {
    private var items: [Item] = []
    private let condition = NSCondition()

    var count: Int { condition.withLock { items.count } }

    func put(_ new: [Item]) {
        condition.withLock {
            items += new
            condition.signal()
        }
    }

    func cancelSession(replacingWith replacement: Item, dropping shouldDrop: (Item) -> Bool) {
        condition.withLock {
            items.removeAll(where: shouldDrop)
            items.insert(replacement, at: 0)
            condition.signal()
        }
    }

    func take() -> Item {
        condition.lock()
        defer { condition.unlock() }
        while items.isEmpty { condition.wait() }
        return items.removeFirst()
    }
}
