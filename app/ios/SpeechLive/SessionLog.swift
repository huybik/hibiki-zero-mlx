import Foundation
import HibikiCore
import os

/// One session's measurements, kept while "Show performance details" is on, in
/// Documents/Sessions (Files › On My iPhone › Speech Live › Sessions), as `<time>.jsonl`: a JSON
/// line for each model step (`step`: its stage times, how far behind the microphone it ran, MLX
/// memory), each 80 ms of the screen's levels (`level`: microphone and speaker peaks, the gate,
/// the queued translation, footprint, memory left, temperature), each turn (`turn`), and the
/// session's `summary` last. The session's audio is `SessionAudio`'s.
///
/// Times are seconds since the session started. Safe to call from any thread.
final class SessionLog: @unchecked Sendable {
    struct Step: Encodable {
        var kind = "step"
        let t: Double
        /// A step after the end of the turn's input, when the model finishes the translation.
        let drain: Bool
        /// Seconds from the frame leaving the voice gate to the end of its step; none in drain.
        let lag: Double?
        let lmStartMs: Double
        let decodeMs: Double
        let encodeMs: Double
        let encodeWaitMs: Double
        let lmWaitMs: Double
        /// A Core ML LM's own time (`Translator.Timing.lmTrunk` and the rest; 0 for MLX).
        let lmTrunkMs: Double
        let lmHeadsMs: Double
        let lmHostMs: Double
        /// Frames heard and waiting for the model.
        let backlog: Int
        let mlxActiveMB: Double
        let mlxCacheMB: Double
        var totalMs: Double { lmStartMs + decodeMs + encodeMs + encodeWaitMs + lmWaitMs }
    }

    struct Level: Encodable {
        var kind = "level"
        let t: Double
        let micDb: Double
        let speakerDb: Double
        /// The newest microphone frame had speech (the voice gate's `speech`).
        let speech: Bool
        /// Translated speech not yet played, and how much the player waits for before it starts.
        let queuedS: Double
        let leadS: Double
        /// Times the speaker ran dry inside a turn so far.
        let stalls: Int
        let footprintMB: Double
        let availableMB: Double
        /// `ProcessInfo.ThermalState`: 0 nominal, 1 fair, 2 serious, 3 critical.
        let thermal: Int
        /// CPU seconds the app (all its threads) and its main thread have used since launch.
        let cpuS: Double
        let mainCpuS: Double
    }

    struct Turn: Encodable {
        var kind = "turn"
        let start: Double
        /// The first word of the translation.
        let firstText: Double?
        /// The end of the last frame with speech in it, as the gate let it out.
        let speechEnd: Double?
        let end: Double
        let heard: Int
        let drained: Int
        /// Why the model stopped: `eos` (its end-of-text token), `quiet`, `sentence` (1 s after it
        /// ended a sentence), `limit` or `cancel`.
        let stop: String
        /// The way the user set the model to translate ("vi-en"); none for a model that takes it
        /// from the speech.
        let direction: String?
        let text: String
    }

    static let folder = Platform.folder.appending(path: "Sessions")

    let start = SessionLog.now()
    private let lock = NSLock()
    private let url: URL
    private let handle: FileHandle
    private let encoder = JSONEncoder()
    private let header: String
    private var steps: [Step] = []
    private var turns: [Turn] = []
    private var levels: [Level] = []

    /// `name` is the session's (`newName()`); `source` is "microphone" or the file's name.
    init(name: String, model: String, source: String, speaking: Bool) throws {
        try FileManager.default.createDirectory(at: Self.folder, withIntermediateDirectories: true)
        let jsonl = Self.folder.appending(path: "\(name).jsonl")
        url = jsonl
        FileManager.default.createFile(atPath: jsonl.path, contents: nil)
        handle = try FileHandle(forWritingTo: jsonl)
        header = "\(name) · \(model) · \(source)\(speaking ? "" : " · muted")"
        write(["kind": "session", "name": name, "model": model, "source": source, "speaking": speaking ? "yes" : "no"])
    }

    /// A new session's name: the time it starts, as `2026-11-16 09.30.00.000`.
    static func newName() -> String { names.string(from: Date()) }

    /// Session names, the times they start.
    static let names = {
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")  // the same names whatever the phone's region
        formatter.dateFormat = "yyyy-MM-dd HH.mm.ss.SSS"
        return formatter
    }()

    /// Seconds of system uptime: the clock frames are stamped with, the host time of audio
    /// buffers (`AVAudioTime.seconds(forHostTime:)`) too.
    static func now() -> Double { Double(DispatchTime.now().uptimeNanoseconds) / 1e9 }

    func time(_ uptime: Double) -> Double { uptime - start }

    func step(_ step: Step) {
        lock.withLock { steps.append(step) }
        write(step)
    }

    func level(_ level: Level) {
        lock.withLock { levels.append(level) }
        write(level)
    }

    func turn(_ turn: Turn) {
        lock.withLock { turns.append(turn) }
        write(turn)
    }

    /// Writes the summary, closes the file and returns the summary to print.
    func close() -> String {
        let summary = lock.withLock { summarize() }
        write(["kind": "summary", "text": summary])
        lock.withLock { try? handle.close() }
        return summary
    }

    /// Closes and removes the log file, for a session whose audio never started.
    func discard() {
        lock.withLock { try? handle.close() }
        try? FileManager.default.removeItem(at: url)
    }

    private func write<T: Encodable>(_ record: T) {
        guard var line = try? encoder.encode(record) else { return }
        line.append(0x0A)
        lock.withLock { try? handle.write(contentsOf: line) }
    }

    /// The bench app's summary for a live session: model time per frame, how far behind the
    /// speaker it ran, how long each turn took to finish once the speech ended, memory, heat.
    private func summarize() -> String {
        func q(_ xs: [Double], _ p: Double) -> Double {
            let s = xs.sorted()
            return s.isEmpty ? .nan : s[min(s.count - 1, Int(p * Double(s.count)))]
        }
        func stats(_ xs: [Double], _ format: String) -> String {
            xs.isEmpty
                ? "none"
                : [0.5, 0.9, 1.0].map { String(format: format, q(xs, $0)) }.joined(separator: " / ")
        }
        let heard = steps.filter { !$0.drain }
        let coreML = steps.contains { $0.lmTrunkMs > 0 }
        let duration = levels.last?.t ?? steps.last?.t ?? 0
        let thermal = ["nominal", "fair", "serious", "critical"][min(levels.map(\.thermal).max() ?? 0, 3)]
        func cpu(_ seconds: KeyPath<Level, Double>) -> Double {
            guard let first = levels.first, let last = levels.last, last.t > first.t else { return .nan }
            return 100 * (last[keyPath: seconds] - first[keyPath: seconds]) / (last.t - first.t)
        }
        return [
            header,
            String(format: "%.0f s, %d turns, %d model steps (%d heard, %d drain)", duration, turns.count, steps.count,
                   heard.count, steps.count - heard.count),
            "model ms per 80 ms frame (p50 / p90 / max): " + stats(steps.map(\.totalMs), "%.0f")
                + "; LM wait " + stats(steps.map(\.lmWaitMs), "%.0f")
                + (coreML ? "; Core ML LM " + stats(steps.map { $0.lmTrunkMs + $0.lmHeadsMs + $0.lmHostMs }, "%.0f") : ""),
            "behind the microphone, s (p50 / p90 / max): " + stats(heard.compactMap(\.lag), "%.1f"),
            "first words after the turn starts, s: " + stats(turns.compactMap { t in t.firstText.map { $0 - t.start } }, "%.1f"),
            "done after the speech ends, s: " + stats(turns.compactMap { t in t.speechEnd.map { t.end - $0 } }, "%.1f"),
            String(format: "memory, MB: footprint max %.0f, left min %.0f, MLX active max %.0f, cache max %.0f",
                   levels.map(\.footprintMB).max() ?? 0, levels.map(\.availableMB).min() ?? 0,
                   steps.map(\.mlxActiveMB).max() ?? 0, steps.map(\.mlxCacheMB).max() ?? 0),
            String(format: "CPU, %% of one core: app %.0f, main thread %.0f", cpu(\.cpuS), cpu(\.mainCpuS)),
            "speaker stalls \(levels.last?.stalls ?? 0), thermal max \(thermal)",
        ].joined(separator: "\n")
    }

    /// CPU seconds used since launch by the whole app and by the calling thread.
    static func cpuSeconds() -> (app: Double, thread: Double) {
        var usage = rusage()
        getrusage(RUSAGE_SELF, &usage)
        let seconds = { (t: timeval) in Double(t.tv_sec) + Double(t.tv_usec) / 1e6 }
        var info = thread_basic_info()
        var count = mach_msg_type_number_t(MemoryLayout<thread_basic_info>.size / MemoryLayout<integer_t>.size)
        let status = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                thread_info(pthread_mach_thread_np(pthread_self()), thread_flavor_t(THREAD_BASIC_INFO), $0, &count)
            }
        }
        let time = { (t: time_value_t) in Double(t.seconds) + Double(t.microseconds) / 1e6 }
        let thread = status == KERN_SUCCESS ? time(info.user_time) + time(info.system_time) : 0
        return (seconds(usage.ru_utime) + seconds(usage.ru_stime), thread)
    }

    static func footprintMB() -> Double {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
        let status = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        return status == KERN_SUCCESS ? Double(info.phys_footprint) / 1_048_576 : 0
    }

    /// Memory the app may still allocate: before iOS ends it, or on the Mac, before it outgrows
    /// the machine's memory.
    static func availableMB() -> Double {
        #if os(iOS)
        Double(os_proc_available_memory()) / 1_048_576
        #else
        Double(ProcessInfo.processInfo.physicalMemory) / 1_048_576 - footprintMB()
        #endif
    }
}

/// One session's audio, while "Save session audio" is on: `<time> voice.wav`, what the
/// microphone heard before the voice gate (or the recording the session translated), and
/// `<time> translation.wav`, what the phone played. Both are 24 kHz mono on one timeline from the
/// session's start, and end at the same sample. Each piece of audio follows straight on from the
/// one before; the first, and the first after a break (a new route), lands at the time it was
/// heard or played, after silence. With them, `<time> translation.txt`: the text of each turn,
/// a line as the turn ends. Safe to call from any thread.
final class SessionAudio: @unchecked Sendable {
    private struct Track {
        var writer: Audio.Writer?  // nil once closed
        var samples = 0
    }

    private let name: String
    private let start = SessionLog.now()
    private let lock = NSLock()
    private var voiceTrack: Track
    private var translationTrack: Track
    private var textFile: FileHandle?  // nil once closed
    private var failure: (any Error)?  // a write failed: every file stops there

    /// `name` is the session's (`SessionLog.newName()`).
    init(name: String) throws {
        self.name = name
        try FileManager.default.createDirectory(at: SessionLog.folder, withIntermediateDirectories: true)
        voiceTrack = Track(writer: try Audio.Writer(SessionLog.folder.appending(path: "\(name) voice.wav")))
        translationTrack = Track(writer: try Audio.Writer(SessionLog.folder.appending(path: "\(name) translation.wav")))
        let text = SessionLog.folder.appending(path: "\(name) translation.txt")
        FileManager.default.createFile(atPath: text.path, contents: nil)
        textFile = try FileHandle(forWritingTo: text)
    }

    /// A finished turn's text.
    func text(_ line: String) {
        lock.withLock {
            guard let textFile, failure == nil else { return }
            do {
                try textFile.write(contentsOf: Data((line + "\n").utf8))
            } catch {
                failure = error
                console("the session text stopped: \(error)")
            }
        }
    }

    /// 24 kHz samples the microphone heard: straight after the last ones when `time` is nil, else
    /// from `time`, when the first was heard (`SessionLog.now()` seconds).
    func voice(_ pcm: [Float], at time: Double?) {
        lock.withLock { write(pcm, from: time.map(sample) ?? voiceTrack.samples, to: &voiceTrack) }
    }

    /// 24 kHz samples the phone played: straight after the last ones when `time` is nil, else
    /// from `time`, when the first was played (`SessionLog.now()` seconds).
    func translation(_ pcm: [Float], at time: Double?) {
        lock.withLock { write(pcm, from: time.map(sample) ?? translationTrack.samples, to: &translationTrack) }
    }

    /// Ends the shorter audio file with silence to the length of the longer, and closes the files.
    /// Returns why they stopped early, if a write failed.
    func close() -> String? {
        lock.withLock {
            let end = max(voiceTrack.samples, translationTrack.samples)
            write([], from: end, to: &voiceTrack)
            write([], from: end, to: &translationTrack)
            voiceTrack.writer = nil
            translationTrack.writer = nil
            try? textFile?.close()
            textFile = nil
            return failure.map { "The session's audio stopped early: \($0.localizedDescription)" }
        }
    }

    /// Closes the files and removes them, for a session whose audio never started.
    func discard() {
        _ = close()
        for file in ["voice.wav", "translation.wav", "translation.txt"] {
            try? FileManager.default.removeItem(at: SessionLog.folder.appending(path: "\(name) \(file)"))
        }
    }

    /// A saved session: its audio files, its translation's text (empty before the sessions saved
    /// it), when it started and how long it ran.
    struct Recording: Identifiable {
        let name: String
        let voice: URL
        let translation: URL
        let text: String
        let started: Date
        let seconds: Double
        var id: String { name }
    }

    /// The sessions saved with both files, newest first.
    static func recordings() throws -> [Recording] {
        let files = FileManager.default
        guard files.fileExists(atPath: SessionLog.folder.path) else { return [] }
        return try files.contentsOfDirectory(at: SessionLog.folder, includingPropertiesForKeys: [.fileSizeKey])
            .filter { $0.lastPathComponent.hasSuffix(" voice.wav") }
            .compactMap { voice in
                let name = String(voice.lastPathComponent.dropLast(" voice.wav".count))
                let translation = SessionLog.folder.appending(path: "\(name) translation.wav")
                guard let started = SessionLog.names.date(from: name), files.fileExists(atPath: translation.path) else {
                    return nil
                }
                let textFile = SessionLog.folder.appending(path: "\(name) translation.txt")
                var text = ""
                if files.fileExists(atPath: textFile.path) {
                    text = String(decoding: try Data(contentsOf: textFile), as: UTF8.self)
                        .split(separator: "\n").joined(separator: " ")
                }
                // 16-bit mono after a 44-byte header (`Audio.Writer`)
                let bytes = (try voice.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0
                return Recording(
                    name: name, voice: voice, translation: translation, text: text, started: started,
                    seconds: Double(max(0, bytes - 44)) / Double(2 * Audio.sampleRate))
            }
            .sorted { $0.started > $1.started }
    }

    /// Removes a saved session's files: its audio, its text and its measurements. The WAV files go
    /// last, since the list finds a session by them.
    static func delete(_ recording: Recording) throws {
        let name = recording.name
        for file in ["\(name) translation.txt", "\(name).jsonl", "\(name) translation.wav", "\(name) voice.wav"] {
            let url = SessionLog.folder.appending(path: file)
            if FileManager.default.fileExists(atPath: url.path) { try FileManager.default.removeItem(at: url) }
        }
    }

    private func sample(_ time: Double) -> Int { Int(((time - start) * Double(Audio.sampleRate)).rounded()) }

    private static let silenceChunk = [Float](repeating: 0, count: Audio.sampleRate)

    /// Writes `pcm` from sample `position`, after silence from the end of the track (straight
    /// after it when `position` is behind it). Call with `lock` held.
    private func write(_ pcm: [Float], from position: Int, to track: inout Track) {
        guard let writer = track.writer, failure == nil else { return }
        var silence = max(0, position - track.samples)
        do {
            while silence > 0 {
                let n = min(silence, Self.silenceChunk.count)
                try writer.append(n == Self.silenceChunk.count ? Self.silenceChunk : Array(Self.silenceChunk.prefix(n)))
                track.samples += n
                silence -= n
            }
            if !pcm.isEmpty {
                try writer.append(pcm)
                track.samples += pcm.count
            }
        } catch {
            failure = error
            console("the session audio stopped: \(error)")
        }
    }
}

/// A line on the console, with the time of day, for runs from the Mac (`devicectl … --console`).
func console(_ line: String) {
    let time = Date().formatted(.dateTime.hour(.twoDigits(amPM: .omitted)).minute().second().secondFraction(.fractional(3)))
    print("\(time) \(line)")
    fflush(stdout)
}
