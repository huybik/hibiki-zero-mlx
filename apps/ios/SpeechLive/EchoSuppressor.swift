import Accelerate

/// Takes the translation's echo back out of what the microphone hears, where voice processing
/// leaves it in: on the Mac, a Bluetooth headset's microphone with the Mac's speakers came
/// through with the echo at the speaker's own level, 0.27 s late, and the voice gate heard the
/// translation as speech, so a turn never ended. The two devices run on their own clocks (the
/// echo's delay stepped between 269 and 279 ms), which a canceller that subtracts the
/// speaker's waveform cannot follow, so this works on magnitudes.
///
/// In 40 ms windows every 20 ms: the echo's magnitude in each frequency bin is the speaker's
/// recent magnitude there times a coupling, a regression of the microphone's magnitudes on the
/// speaker's over about 3 s of the speaker sounding (the user's own voice, unrelated to the
/// speaker's, leaves it alone), at the delay up to 0.6 s where the coupling explains most.
/// Nothing changes until it has learnt from ~1 s of the speaker; then bins where the predicted
/// echo makes up much of what the microphone hears are turned down, to −30 dB at most, and a
/// frame left with nothing but what remains of the echo becomes silence: that remainder still
/// sounds like speech to the gate. On two recorded sessions the gate's last speech moved from
/// 41.0 s (the stop) to 26.4 s (the speaker's last word, 26.4 s) and from 10.4 s to 6.6 s
/// (the first translation's first second passes while it learns); sessions with no echo kept
/// their gate (file sessions playing the translation: no frame silenced or 6 dB down). Clean
/// speech with an unrelated translation starting under it lost one quiet frame in 46 s, and 4
/// frames fell more than 10 dB.
final class EchoSuppressor {
    static let hop = 480
    private static let size = 2 * hop
    private static let bins = hop + 1
    private static let spread = 3  // hops either side of the delay found: the delay wanders
    private static let delays = Int(0.5 * AudioIO.rate) / hop + spread + 2
    private static let learning: Float = 1 / (3 * 50)  // per hop: statistics over ~3 s
    /// The speaker sounding (a window's mean square, −60 dBFS; the model's silence is −72): a
    /// delay learns only from the windows that did, as only they say anything of the echo.
    private static let sounding: Float = pow(10, -60.0 / 10)
    /// A delay's coupling is used once it has learnt from ~1 s of the speaker: from fewer windows,
    /// the user's voice passes for echo.
    private static let learnt: Float = 1 - pow(1 - learning, 50)
    private static let ridge: Float = 0.1  // of the speaker's mean square magnitude in a bin
    private static let strongest: Float = 4  // the coupling at most: the echo 12 dB over the speaker
    /// The echo predicted is turned down as if this much stronger: at 2, the gate still heard
    /// the echo as speech to 34.9 s of that recording's 41.0.
    private static let overestimate: Float = 6
    private static let lowest: Float = pow(10, -30.0 / 20)
    private static let tail: Float = 0.6  // per hop, the room's reverberation after the sound
    private static let echoOnly: Float = pow(10, -18.0 / 10)  // what is left, against the echo
    private static let audible: Float = pow(10, -45.0 / 10)  // the echo's mean square
    private static let window: [Float] = (0..<size).map { sqrt(0.5 - 0.5 * cos(2 * .pi * Float($0) / Float(size))) }

    private let forward = vDSP_DFT_zrop_CreateSetup(nil, vDSP_Length(size), .FORWARD)!
    private let inverse = vDSP_DFT_zrop_CreateSetup(nil, vDSP_Length(size), .INVERSE)!

    /// The speaker's audio on the timeline, around the newest microphone frame.
    private var speaker = [Float](repeating: 0, count: 1 << 15)
    private var speakerEnd: Int?  // the timeline position after the newest speaker sample
    private var microphone = [Float](repeating: 0, count: hop)  // the hop before the frame
    private var overlap = [Float](repeating: 0, count: hop)

    /// The speaker's recent windows, a ring: delay d's magnitudes are at slot (newest + d) % delays.
    private var history: [Float]  // [slots, bins]
    private var sounded: [Bool]  // per slot
    private var newest = 0
    /// Per delay, exponential averages over the windows it learnt from: [delays, bins].
    private var meanX: [Float], meanXX: [Float], meanXY: [Float], meanY: [Float]
    private var weight: [Float]  // per delay, of its averages, which start at 0
    private var coupling: [Float]  // [delays, bins]
    private var echo = [Float](repeating: 0, count: bins)

    init() {
        let zeros = [Float](repeating: 0, count: Self.delays * Self.bins)
        (history, meanX, meanXX, meanXY, meanY, coupling) = (zeros, zeros, zeros, zeros, zeros, zeros)
        sounded = [Bool](repeating: false, count: Self.delays)
        weight = [Float](repeating: 0, count: Self.delays)
    }

    deinit {
        vDSP_DFT_DestroySetup(forward)
        vDSP_DFT_DestroySetup(inverse)
    }

    /// What the speaker played, `position` the timeline's sample of its first.
    func played(_ pcm: [Float], at position: Int) {
        let count = speaker.count
        if let end = speakerEnd, position > end {  // a gap played nothing
            for p in end..<min(position, end + count) { speaker[p & (count - 1)] = 0 }
        }
        for (i, sample) in pcm.enumerated() { speaker[(position + i) & (count - 1)] = sample }
        speakerEnd = max(speakerEnd ?? 0, position + pcm.count)
    }

    /// A microphone frame of whole hops, `position` the timeline's sample of its first; returns
    /// the frame a hop late, the echo taken out.
    func callAsFunction(_ pcm: [Float], at position: Int) -> [Float] {
        precondition(pcm.count % Self.hop == 0)
        let input = microphone + pcm
        microphone = Array(pcm.suffix(Self.hop))
        var out = [Float](repeating: 0, count: pcm.count)
        var left: Float = 0, predicted: Float = 0, learnt = true
        for j in 0..<(pcm.count / Self.hop) {
            let start = j * Self.hop
            let result = process(
                Array(input[start..<(start + Self.size)]), speaker: speakerAudio(from: position - Self.hop + start))
            for i in 0..<Self.hop { out[start + i] = overlap[i] + result.window[i] }
            overlap = Array(result.window[Self.hop...])
            left += result.left
            predicted += result.predicted
            learnt = learnt && result.learnt
        }
        let meanSquare = predicted / Float(pcm.count / Self.hop * Self.size * Self.size)
        if learnt && meanSquare >= Self.audible && left < Self.echoOnly * predicted {
            overlap = [Float](repeating: 0, count: Self.hop)  // the next frame fades in from the silence
            return [Float](repeating: 0, count: pcm.count)
        }
        return out
    }

    private func speakerAudio(from position: Int) -> [Float] {
        let count = speaker.count
        return (position..<(position + Self.size)).map { p in
            guard let end = speakerEnd, p < end, p >= end - count else { return 0 }
            return speaker[p & (count - 1)]
        }
    }

    /// One window: the microphone's samples, windowed for overlap-add, with the echo turned down
    /// once the delay found has learnt; the energy left and the echo's predicted energy, in the
    /// DFT's units.
    private func process(_ samples: [Float], speaker: [Float])
        -> (window: [Float], left: Float, predicted: Float, learnt: Bool)
    {
        let (bins, delays) = (Self.bins, Self.delays)
        var (yr, yi) = transform(samples)
        let (xr, xi) = transform(speaker)
        let y = magnitudes(yr, yi), x = magnitudes(xr, xi)
        // A non-finite sample would stay in the averages for good: the speaker's counts as silence,
        // and the microphone's window passes as it came (`Translator.step` reports it).
        let played = x.allSatisfy(\.isFinite)

        newest = (newest + delays - 1) % delays
        history.replaceSubrange((newest * bins)..<((newest + 1) * bins), with: played ? x : [Float](repeating: 0, count: bins))
        sounded[newest] = played && x.reduce(0) { $0 + $1 * $1 } >= Self.sounding * Float(Self.size * Self.size)
        guard y.allSatisfy(\.isFinite) else { return passed(yr, yi) }
        let a = Self.learning
        var best = 0, bestScore: Float = 0
        for d in 0..<delays {
            let slot = (newest + d) % delays
            let row = d * bins
            if sounded[slot] {
                weight[d] += a * (1 - weight[d])
                for b in 0..<bins {
                    let i = row + b, h = history[slot * bins + b]
                    meanX[i] += a * (h - meanX[i])
                    meanXX[i] += a * (h * h - meanXX[i])
                    meanXY[i] += a * (h * y[b] - meanXY[i])
                    meanY[i] += a * (y[b] - meanY[i])
                }
            }
            guard weight[d] > 0 else { continue }
            var score: Float = 0
            for b in 0..<bins {
                let i = row + b
                let mx = meanX[i] / weight[d], my = meanY[i] / weight[d], mxx = meanXX[i] / weight[d]
                let covariance = meanXY[i] / weight[d] - mx * my
                let variance = max(mxx - mx * mx, 0) + Self.ridge * mxx + 1e-20
                coupling[i] = min(max(covariance, 0) / variance, Self.strongest)
                score += coupling[i] * max(covariance, 0)
            }
            if score > bestScore { (best, bestScore) = (d, score) }
        }
        guard weight[best] >= Self.learnt else { return passed(yr, yi) }

        var left: Float = 0, predicted: Float = 0
        var gains = [Float](repeating: 1, count: bins)
        let near = max(best - Self.spread, 0)...min(best + Self.spread, delays - 1)
        for b in 0..<bins {
            var e: Float = 0
            for d in near { e = max(e, coupling[d * bins + b] * history[(newest + d) % delays * bins + b]) }
            echo[b] = max(e, Self.tail * echo[b])
            let energy = y[b] * y[b]
            let gain = min(max(1 - Self.overestimate * echo[b] * echo[b] / (energy + 1e-20), Self.lowest), 1)
            gains[b] = gain
            left += gain * gain * energy
            predicted += echo[b] * echo[b]
        }
        yr[0] *= gains[0]
        yi[0] *= gains[bins - 1]  // the packed Nyquist bin
        for b in 1..<(bins - 1) {
            yr[b] *= gains[b]
            yi[b] *= gains[b]
        }
        return (untransform(yr, yi), left, predicted, true)
    }

    /// The window unchanged; the echo's tail fades as it would.
    private func passed(_ re: [Float], _ im: [Float]) -> (window: [Float], left: Float, predicted: Float, learnt: Bool) {
        for b in 0..<Self.bins { echo[b] *= Self.tail }
        return (untransform(re, im), 0, 0, false)
    }

    /// The windowed samples' DFT, packed: bin 0's real part is DC, its imaginary the Nyquist bin.
    private func transform(_ samples: [Float]) -> ([Float], [Float]) {
        var even = [Float](repeating: 0, count: Self.hop), odd = even
        for k in 0..<Self.hop {
            even[k] = samples[2 * k] * Self.window[2 * k]
            odd[k] = samples[2 * k + 1] * Self.window[2 * k + 1]
        }
        var re = [Float](repeating: 0, count: Self.hop), im = re
        vDSP_DFT_Execute(forward, even, odd, &re, &im)
        return (re, im)
    }

    private func untransform(_ re: [Float], _ im: [Float]) -> [Float] {
        var even = [Float](repeating: 0, count: Self.hop), odd = even
        vDSP_DFT_Execute(inverse, re, im, &even, &odd)
        let scale = 1 / Float(2 * Self.size)  // the forward and inverse DFTs scale by 2 and by the size
        var out = [Float](repeating: 0, count: Self.size)
        for k in 0..<Self.hop {
            out[2 * k] = even[k] * scale * Self.window[2 * k]
            out[2 * k + 1] = odd[k] * scale * Self.window[2 * k + 1]
        }
        return out
    }

    private func magnitudes(_ re: [Float], _ im: [Float]) -> [Float] {
        var m = [Float](repeating: 0, count: Self.bins)
        m[0] = abs(re[0])
        m[Self.bins - 1] = abs(im[0])
        for b in 1..<(Self.bins - 1) { m[b] = (re[b] * re[b] + im[b] * im[b]).squareRoot() }
        return m
    }
}
