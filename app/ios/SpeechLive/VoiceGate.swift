import Accelerate
import Foundation
import HibikiCore

/// One 80 ms frame on its way to the model: the microphone audio, or silence where the gate is
/// closed. `voiced` is true where the gate is open, `speech` where this frame itself had speech
/// (Silero heard it, above the room).
struct GatedFrame {
    let pcm: [Float]
    let voiced: Bool
    let speech: Bool
}

/// The Mac app's voice filter (`VoiceGate` in apps/macos/live.py): Silero VAD scores the
/// microphone, and frames with no speech near them reach the model as silence. Frames leave
/// `lookahead` frames late, so the start of a word is kept, and the gate stays open `hang`
/// frames (1.6 s) after speech, so pauses inside a sentence stay as recorded.
/// Silero hears the microphone through its own copy of the model's input level stage, as
/// hibiki-zero's gate does: on the raw microphone it missed twice as much quiet speech (50
/// OneVoice clips in a −54 dBFS room, peaks at −34 dBFS: 15% of speech frames lost against 8%,
/// at −38: 30% against 13%), and the room alone opened it neither way. The model still gets
/// the raw frame, which `Translator.step` levels itself.
/// Unlike the Mac app's, speech counts only where its frame peaks 12 dB (`margin`) above the
/// room, so other people's voices in a cafe, quieter than the speaker, neither open the gate
/// nor hold it open after the speaker stops: Silero hears them as speech at any threshold.
/// 40 short Vietnamese clips 2 s into six other voices at −32 dBFS: turns on those voices
/// alone 21 → 0, the speaker's turn closing 1.5 s after the speech (p90 1.7 s) where it had
/// stayed open while they talked. Rooms of steady noise up to −24 dBFS, and the speaker 12 dB
/// quieter, lost no clip.
/// Feed it 1920-sample frames at 24 kHz, in order, from one thread.
final class VoiceGate {
    static let lookahead = 2
    static let hang = 20
    static let threshold: Float = 0.5
    static let margin: Float = pow(10, 12.0 / 20)  // 12 dB
    /// The room's level follows the quietest frame peaks: it rises 1.5 dB a second, as the level
    /// stage's noise floor, but 0.5 dB a second on frames with speech, and falls at most 6 dB a
    /// second. Voice processing leaves dips near −70 dBFS between sounds: a level that fell to
    /// them at once sat a median 29 dB under the room in the phone's 11 recorded sessions (7 dB
    /// with this fall), and a talker at the next table, pausing between phrases, held the
    /// speaker's turn open to the end of the track (p50 10 s after the speech; 1.6 s with this
    /// fall). Rising at the full rate through 60 s monologues with 0.2 s pauses, it cut the
    /// speaker off after 29–38 s; not rising at all, babble that Silero calls speech held the
    /// gate open (six voices at −20 dBFS: 79 s of 79; 16 s at 0.5 dB a second). It starts at
    /// −40 dBFS, so speech above −28 dBFS counts from a session's first frame.
    private static let quietRoom: Float = pow(10, -40.0 / 20)
    private static let rise: Float = pow(10, 1.5 / 20 / 12.5)
    private static let fall: Float = pow(10, -6.0 / 20 / 12.5)
    private static let speechRise: Float = pow(10, 0.5 / 20 / 12.5)

    private let vad: SileroVAD
    private var leveller = Audio.Leveller()
    private var held: [(index: Int, pcm: [Float], speech: Bool)] = []
    private var count = 0
    private var lastSpeech = Int.min / 2
    private var rest: [Float] = []
    private var room = quietRoom
    /// Whether the newest frame had speech in it.
    private(set) var speech = false

    init(weights: URL) throws {
        vad = try SileroVAD(url: weights)
    }

    func reset() {
        vad.reset()
        leveller = Audio.Leveller()
        held = []
        count = 0
        lastSpeech = Int.min / 2
        rest = []
        room = Self.quietRoom
        speech = false
    }

    /// Another microphone, or the same one with or without voice processing: its room and level
    /// start over, as at a session's start; the turn in progress goes on. The old room would
    /// stay: digital silence leaves it, and speech under it only raises it.
    func newMicrophone() {
        leveller = Audio.Leveller()
        room = Self.quietRoom
    }

    /// One microphone frame in; the frames ready for the model out.
    func callAsFunction(_ pcm: [Float]) -> [GatedFrame] {
        let peak = pcm.reduce(Float(0)) { max($0, abs($1)) }
        // A frame with a non-finite sample is scored as it came, and `Translator.step` reports
        // it if the gate lets it through.
        speech = isSpeech((try? leveller(pcm)) ?? pcm) && peak >= room * Self.margin
        if speech {
            lastSpeech = count
            room *= Self.speechRise
        } else if peak >= 1.0 / 32_768 {  // digital silence says nothing of the room
            room = max(min(peak, room * Self.rise), room * Self.fall)
        }
        held.append((count, pcm, speech))
        count += 1
        return release(keeping: Self.lookahead)
    }

    /// The frames still held, once the input ends.
    func flush() -> [GatedFrame] { release(keeping: 0) }

    private func release(keeping keep: Int) -> [GatedFrame] {
        var out: [GatedFrame] = []
        while held.count > keep {
            let (index, pcm, speech) = held.removeFirst()
            let open = lastSpeech >= index - Self.hang
            out.append(
                GatedFrame(pcm: open ? pcm : [Float](repeating: 0, count: pcm.count), voiced: open, speech: speech))
        }
        return out
    }

    /// Silero scores 512-sample windows at 16 kHz: the frame is resampled by linear
    /// interpolation (as `np.interp` in the Mac app) and windows carry over between frames.
    private func isSpeech(_ pcm: [Float]) -> Bool {
        let n = pcm.count * 2 / 3
        rest.reserveCapacity(rest.count + n)
        for i in 0..<n {
            let position = Float(i) * 1.5
            let j = Int(position)
            let frac = position - Float(j)
            rest.append(j + 1 < pcm.count ? pcm[j] + (pcm[j + 1] - pcm[j]) * frac : pcm[j])
        }
        var best: Float = 0
        var start = 0
        while rest.count - start >= SileroVAD.window {
            best = max(best, vad(rest[start..<(start + SileroVAD.window)]))
            start += SileroVAD.window
        }
        rest.removeFirst(start)
        return best >= Self.threshold
    }
}

/// Silero VAD v6, 16 kHz, on the CPU with Accelerate: the network of `silero_vad`'s
/// `tinygrad_model.py` with the weights of its JIT model (`app/vad/export_silero.py`). Matches
/// the ONNX model the Mac app runs to 1e-6. Each call takes 512 new samples and keeps the last
/// 64 as context for the next, as the ONNX wrapper does.
final class SileroVAD {
    static let window = 512
    private static let contextSize = 64
    private static let hidden = 128

    private struct Conv {
        let weight: [Float]  // [out, in × 3]
        let bias: [Float]
        let inputs: Int
        let outputs: Int
        let stride: Int
    }

    private let basis: [Float]  // [258, 256]: the STFT's real and imaginary filters
    private let convs: [Conv]
    private let inputWeights: [Float]  // [512, 128]
    private let hiddenWeights: [Float]  // [512, 128]
    private let gateBias: [Float]  // [512]
    private let outWeight: [Float]  // [128]
    private let outBias: Float

    private var context = [Float](repeating: 0, count: contextSize)
    private var h = [Float](repeating: 0, count: hidden)
    private var c = [Float](repeating: 0, count: hidden)

    init(url: URL) throws {
        let t = try readSafetensors(url)
        func tensor(_ name: String) throws -> [Float] {
            guard let v = t[name] else { throw VADError.missing(name) }
            return v
        }
        basis = try tensor("stft_conv.weight")
        convs = try [(129, 128, 1), (128, 64, 2), (64, 64, 2), (64, 128, 1)].enumerated().map { i, shape in
            Conv(
                weight: try tensor("conv\(i + 1).weight"), bias: try tensor("conv\(i + 1).bias"),
                inputs: shape.0, outputs: shape.1, stride: shape.2)
        }
        inputWeights = try tensor("lstm_cell.weight_ih")
        hiddenWeights = try tensor("lstm_cell.weight_hh")
        gateBias = zip(try tensor("lstm_cell.bias_ih"), try tensor("lstm_cell.bias_hh")).map(+)
        outWeight = try tensor("final_conv.weight")
        outBias = try tensor("final_conv.bias")[0]
    }

    func reset() {
        context = [Float](repeating: 0, count: Self.contextSize)
        h = [Float](repeating: 0, count: Self.hidden)
        c = [Float](repeating: 0, count: Self.hidden)
    }

    /// The speech probability of 512 samples at 16 kHz.
    func callAsFunction(_ chunk: ArraySlice<Float>) -> Float {
        precondition(chunk.count == Self.window)
        // 576 samples, reflected 64 more at the end, cut into 4 frames of 256 every 128.
        var x = context + chunk
        context = Array(x.suffix(Self.contextSize))
        let length = x.count
        for j in 0..<64 { x.append(x[length - 2 - j]) }
        var frames = [Float](repeating: 0, count: 256 * 4)  // [256, 4]
        for t in 0..<4 {
            for k in 0..<256 { frames[k * 4 + t] = x[t * 128 + k] }
        }
        let spectrum = matmul(basis, frames, m: 258, n: 4, p: 256)
        var features = [Float](repeating: 0, count: 129 * 4)  // magnitudes [129, 4]
        for i in 0..<(129 * 4) {
            let re = spectrum[i]
            let im = spectrum[129 * 4 + i]
            features[i] = (re * re + im * im).squareRoot()
        }
        var steps = 4
        for conv in convs {
            (features, steps) = apply(conv, features, steps: steps)
        }
        // features is now [128] (one step).
        var gates = matmul(inputWeights, features, m: 512, n: 1, p: Self.hidden)
        let recurrent = matmul(hiddenWeights, h, m: 512, n: 1, p: Self.hidden)
        for i in 0..<512 { gates[i] += recurrent[i] + gateBias[i] }
        var out = outBias
        for i in 0..<Self.hidden {
            let input = sigmoid(gates[i])
            let forget = sigmoid(gates[Self.hidden + i])
            let cell = tanh(gates[2 * Self.hidden + i])
            let output = sigmoid(gates[3 * Self.hidden + i])
            c[i] = forget * c[i] + input * cell
            h[i] = output * tanh(c[i])
            out += outWeight[i] * max(h[i], 0)
        }
        return sigmoid(out)
    }

    /// A kernel-3, padding-1 convolution with ReLU, as a matrix product over its unfolded input.
    private func apply(_ conv: Conv, _ x: [Float], steps: Int) -> ([Float], Int) {
        let outSteps = (steps - 1) / conv.stride + 1
        let rows = conv.inputs * 3
        var columns = [Float](repeating: 0, count: rows * outSteps)  // [in × 3, outSteps]
        for ch in 0..<conv.inputs {
            for k in 0..<3 {
                for t in 0..<outSteps {
                    let source = t * conv.stride + k - 1
                    if source >= 0 && source < steps {
                        columns[(ch * 3 + k) * outSteps + t] = x[ch * steps + source]
                    }
                }
            }
        }
        var y = matmul(conv.weight, columns, m: conv.outputs, n: outSteps, p: rows)
        for o in 0..<conv.outputs {
            for t in 0..<outSteps {
                y[o * outSteps + t] = max(y[o * outSteps + t] + conv.bias[o], 0)
            }
        }
        return (y, outSteps)
    }
}

enum VADError: Error {
    case missing(String)
    case badFile(String)
}

/// C [m, n] = A [m, p] × B [p, n], row-major.
private func matmul(_ a: [Float], _ b: [Float], m: Int, n: Int, p: Int) -> [Float] {
    var c = [Float](repeating: 0, count: m * n)
    vDSP_mmul(a, 1, b, 1, &c, 1, vDSP_Length(m), vDSP_Length(n), vDSP_Length(p))
    return c
}

private func sigmoid(_ x: Float) -> Float { 1 / (1 + exp(-x)) }

/// The float32 tensors of a safetensors file. Parsed by hand: loading them through MLX would
/// create MLX's Metal device before `Translator` sets its buffer settings.
private func readSafetensors(_ url: URL) throws -> [String: [Float]] {
    let data = try Data(contentsOf: url)
    guard data.count >= 8 else { throw VADError.badFile("too short") }
    let headerSizeU64 = data.prefix(8).withUnsafeBytes { $0.loadUnaligned(as: UInt64.self).littleEndian }
    guard headerSizeU64 <= UInt64(data.count - 8) else { throw VADError.badFile("header size") }
    let headerSize = Int(headerSizeU64)
    let dataStart = 8 + headerSize
    guard
        let header = try JSONSerialization.jsonObject(with: data.subdata(in: 8..<dataStart))
            as? [String: Any]
    else { throw VADError.badFile("header") }
    var tensors: [String: [Float]] = [:]
    for (name, value) in header where name != "__metadata__" {
        guard let entry = value as? [String: Any], entry["dtype"] as? String == "F32",
            let offsets = entry["data_offsets"] as? [Int], offsets.count == 2,
            offsets[0] >= 0, offsets[1] >= offsets[0],
            offsets[1] <= data.count - dataStart,
            (offsets[1] - offsets[0]) % MemoryLayout<Float>.size == 0
        else { throw VADError.badFile(name) }
        let bytes = data.subdata(in: (dataStart + offsets[0])..<(dataStart + offsets[1]))
        tensors[name] = bytes.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    }
    return tensors
}

/// The Mac app's input filter: a 127-tap low-pass at 7.6 kHz on the model input. With sound
/// above 8 kHz (any iPhone microphone records it) the two-way model takes the wrong
/// direction and answers Vietnamese in Vietnamese. One per stream, fed frames in order.
struct LowPass {
    private static let taps: [Float] = {
        let cutoff = 2 * 7600.0 / 24000.0
        return (0..<127).map { i in
            let x = Double(i - 63) * cutoff
            let sinc = x == 0 ? 1 : sin(Double.pi * x) / (Double.pi * x)
            let hamming = 0.54 - 0.46 * cos(2 * Double.pi * Double(i) / 126)
            return Float(sinc * cutoff * hamming)
        }
    }()
    private var tail = [Float](repeating: 0, count: 126)

    mutating func callAsFunction(_ pcm: [Float]) -> [Float] {
        let input = tail + pcm
        tail = Array(input.suffix(126))
        var out = [Float](repeating: 0, count: pcm.count)
        // The filter is symmetric, so vDSP's correlation is the convolution.
        vDSP_conv(input, 1, Self.taps, 1, &out, 1, vDSP_Length(pcm.count), vDSP_Length(127))
        return out
    }
}
