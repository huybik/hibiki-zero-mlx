import Foundation

/// The LM of one frame, run between `start` and the wait it returns so the caller's CPU work
/// overlaps it: the MLX LM on the GPU (`HibikiLM`) or the parallel-heads student in Core ML
/// (`NeuralLM`). Each samples as its `config.json`'s `lm_gen_config` says.
protocol FrameLM: AnyObject {
    var cfg: HibikiConfig { get }
    /// Empties the KV cache for a new session.
    func reset()
    func seed(_ value: UInt64)
    /// The direction table's entry every frame adds, by index into `cfg.directions`; nil for a
    /// model without the table. Set it between sessions, on the thread that steps the model.
    var directionIndex: Int? { get set }
    /// Starts the step of a frame from the previous text token and the 32 delayed audio tokens.
    func start(text: Int, audio: [Int]) -> () throws -> LMStep
    /// Optional hook to pre-sum the next frame's source embeddings while the current step runs.
    func prepareNextSource(frame nextFrame: Int, source: [Int])
}

extension FrameLM {
    func prepareNextSource(frame nextFrame: Int, source: [Int]) {}
}

/// One frame's sampled tokens: the text token and the dep_q target codebooks.
struct LMStep {
    let text: Int
    let audio: [Int]
    /// The Core ML LM's own time on its worker (zero for the MLX LM).
    var busy = LMBusy()
}

/// Seconds a Core ML LM step spent in its main transformer, its heads, and on the host (the
/// embedding sums and the sampling).
struct LMBusy {
    var trunk = 0.0
    var heads = 0.0
    var host = 0.0
}

/// The delayed-stream state of one translation session, as `moshi_mlx.models.LmGen`.
///
/// Frame t feeds the model the previous text token and, for each of the 32 audio codebooks,
/// the token of frame t - 1 - delay. Source codes enter at their own frame; generated target
/// codes are stored at frame t - delay. Only the last `maxDelay + 2` frames are ever read or
/// written, so they live in a ring and a session can run indefinitely.
final class Generator {
    private static let ungenerated = -2

    let lm: FrameLM
    private let delays: [Int]
    private let maxDelay: Int
    private var ring: [[Int]]
    private(set) var frame = 0

    init(_ lm: FrameLM) {
        self.lm = lm
        delays = lm.cfg.audioDelays
        maxDelay = delays.max() ?? 0
        ring = Array(
            repeating: Array(repeating: Self.ungenerated, count: 1 + lm.cfg.nQ),
            count: maxDelay + 2)
    }

    func reset() {
        frame = 0
        for i in ring.indices { ring[i] = ring[i].map { _ in Self.ungenerated } }
        lm.reset()
    }

    private func slot(_ frame: Int) -> Int { frame % ring.count }

    private func read(_ frame: Int, _ field: Int) -> Int {
        let value = ring[slot(frame)][field]
        precondition(value != Self.ungenerated, "frame \(frame) field \(field) not generated")
        return value
    }

    /// LM step `frame`, running from `start` until `finish` waits for it.
    struct Pending {
        let frame: Int
        let wait: () throws -> LMStep
    }

    /// Builds LM step t (t = `frame`) from the tokens of frames before t and starts it. Frame
    /// t's own source codes are first read by step t + 1, so the caller can encode them while
    /// this runs.
    func start() -> Pending {
        let cfg = lm.cfg
        let t = frame
        ring[slot(t)] = ring[slot(t)].map { _ in Self.ungenerated }
        let textIn = t == 0 ? cfg.textInitToken : read(t - 1, 0)
        let audioIn = delays.enumerated().map { cb, delay in
            t - 1 - delay >= 0 ? read(t - 1 - delay, 1 + cb) : cfg.audioPaddingToken
        }
        return Pending(frame: t, wait: lm.start(text: textIn, audio: audioIn))
    }

    /// Stores frame t's source codes, waits for step t and stores its tokens. Returns the text
    /// token, the target codes now complete (frame t - maxDelay; nil while warming up or when
    /// any is padding) and the LM's own time.
    func finish(_ pending: Pending, source: [Int]) throws -> (text: Int, target: [Int]?, busy: LMBusy) {
        let cfg = lm.cfg
        let t = frame
        precondition(pending.frame == t, "finishing step \(pending.frame) at frame \(t)")
        precondition(source.count == cfg.nQ - cfg.depQ)
        for (j, code) in source.enumerated() { ring[slot(t)][1 + cfg.depQ + j] = code }
        // While step `t` is still running on the Neural Engine, pre-sum step `t + 1`'s source
        // embeddings, direction entry and RoPE tables on this driving thread.
        let nextT = t + 1
        let nextSource = (cfg.depQ..<cfg.nQ).map { cb in
            let srcFrame = nextT - 1 - delays[cb]
            return srcFrame >= 0 ? read(srcFrame, 1 + cb) : cfg.audioPaddingToken
        }
        lm.prepareNextSource(frame: nextT, source: nextSource)

        let step = try pending.wait()
        let (text, audio) = (step.text, step.audio)
        ring[slot(t)][0] = text
        for cb in 0..<cfg.depQ where t - delays[cb] >= 0 {
            ring[slot(t - delays[cb])][1 + cb] = audio[cb]
        }
        frame += 1

        var target: [Int]? = nil
        let done = t - maxDelay
        if done >= 0 {
            let codes = (1...cfg.depQ).map { read(done, $0) }
            if !codes.contains(cfg.audioPaddingToken) { target = codes }
        }
        return (text, target, step.busy)
    }
}

func seconds(_ start: DispatchTime, _ end: DispatchTime) -> Double {
    Double(end.uptimeNanoseconds - start.uptimeNanoseconds) / 1e9
}
