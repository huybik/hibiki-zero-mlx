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
    private var delayScore: [Float]  // per delay: cached score, recomputed only when `sounded[slot]`
    private var echo = [Float](repeating: 0, count: bins)

    // Reusable per-hop scratch buffers (zero heap allocations per hop).
    private var micWindow = [Float](repeating: 0, count: size)
    private var speakerWindow = [Float](repeating: 0, count: size)
    private var dftEven = [Float](repeating: 0, count: hop)
    private var dftOdd = [Float](repeating: 0, count: hop)
    private var yr = [Float](repeating: 0, count: hop)
    private var yi = [Float](repeating: 0, count: hop)
    private var xr = [Float](repeating: 0, count: hop)
    private var xi = [Float](repeating: 0, count: hop)
    private var yMag = [Float](repeating: 0, count: bins)
    private var xMag = [Float](repeating: 0, count: bins)
    private var gains = [Float](repeating: 1, count: bins)
    private var ifftOut = [Float](repeating: 0, count: size)

    init() {
        let zeros = [Float](repeating: 0, count: Self.delays * Self.bins)
        (history, meanX, meanXX, meanXY, meanY, coupling) = (zeros, zeros, zeros, zeros, zeros, zeros)
        sounded = [Bool](repeating: false, count: Self.delays)
        weight = [Float](repeating: 0, count: Self.delays)
        delayScore = [Float](repeating: 0, count: Self.delays)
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
        let hops = pcm.count / Self.hop
        var out = [Float](repeating: 0, count: pcm.count)
        var left: Float = 0, predicted: Float = 0, learnt = true
        for j in 0..<hops {
            let start = j * Self.hop
            if j == 0 {
                for i in 0..<Self.hop {
                    micWindow[i] = microphone[i]
                    micWindow[Self.hop + i] = pcm[i]
                }
            } else {
                let base = start - Self.hop
                for i in 0..<Self.size { micWindow[i] = pcm[base + i] }
            }
            fillSpeakerAudio(from: position - Self.hop + start)
            let result = process()
            for i in 0..<Self.hop {
                out[start + i] = overlap[i] + ifftOut[i]
                overlap[i] = ifftOut[Self.hop + i]
            }
            left += result.left
            predicted += result.predicted
            learnt = learnt && result.learnt
        }
        if hops > 0 {
            let tailStart = pcm.count - Self.hop
            for i in 0..<Self.hop { microphone[i] = pcm[tailStart + i] }
        }
        let meanSquare = predicted / Float(hops * Self.size * Self.size)
        if learnt && meanSquare >= Self.audible && left < Self.echoOnly * predicted {
            vDSP_vclr(&overlap, 1, vDSP_Length(Self.hop))  // the next frame fades in from the silence
            return [Float](repeating: 0, count: pcm.count)
        }
        return out
    }

    private func fillSpeakerAudio(from position: Int) {
        let count = speaker.count
        let mask = count - 1
        guard let end = speakerEnd else {
            vDSP_vclr(&speakerWindow, 1, vDSP_Length(Self.size))
            return
        }
        let earliest = end - count
        speaker.withUnsafeBufferPointer { spk in
            speakerWindow.withUnsafeMutableBufferPointer { dst in
                for i in 0..<Self.size {
                    let p = position + i
                    dst[i] = (p < end && p >= earliest) ? spk[p & mask] : 0
                }
            }
        }
    }

    /// One window (`micWindow`, `speakerWindow`): writes the processed overlap-add window into
    /// `ifftOut` and returns the energy left and the echo's predicted energy, in the DFT's units.
    private func process() -> (left: Float, predicted: Float, learnt: Bool) {
        let (bins, delays) = (Self.bins, Self.delays)
        transform(micWindow, re: &yr, im: &yi)
        transform(speakerWindow, re: &xr, im: &xi)
        magnitudes(yr, yi, into: &yMag)
        magnitudes(xr, xi, into: &xMag)
        // A non-finite sample would stay in the averages for good: the speaker's counts as silence,
        // and the microphone's window passes as it came (`Translator.step` reports it).
        let played = xMag.allSatisfy(\.isFinite)

        newest = (newest + delays - 1) % delays
        let histOffset = newest * bins
        var xEnergy: Float = 0
        if played {
            xMag.withUnsafeBufferPointer { xm in
                history.withUnsafeMutableBufferPointer { hist in
                    let dst = hist.baseAddress! + histOffset
                    dst.update(from: xm.baseAddress!, count: bins)
                }
                vDSP_dotpr(xm.baseAddress!, 1, xm.baseAddress!, 1, &xEnergy, vDSP_Length(bins))
            }
        } else {
            history.withUnsafeMutableBufferPointer { hist in
                vDSP_vclr(hist.baseAddress! + histOffset, 1, vDSP_Length(bins))
            }
        }
        sounded[newest] = played && xEnergy >= Self.sounding * Float(Self.size * Self.size)
        guard yMag.allSatisfy(\.isFinite) else { return passed() }
        let a = Self.learning
        let ridge = Self.ridge
        let strongest = Self.strongest
        var best = 0, bestScore: Float = 0
        history.withUnsafeBufferPointer { histBuf in
            yMag.withUnsafeBufferPointer { yBuf in
                meanX.withUnsafeMutableBufferPointer { mxBuf in
                    meanXX.withUnsafeMutableBufferPointer { mxxBuf in
                        meanXY.withUnsafeMutableBufferPointer { mxyBuf in
                            meanY.withUnsafeMutableBufferPointer { myBuf in
                                coupling.withUnsafeMutableBufferPointer { cBuf in
                                    let histPtr = histBuf.baseAddress!
                                    let yPtr = yBuf.baseAddress!
                                    let mxPtr = mxBuf.baseAddress!
                                    let mxxPtr = mxxBuf.baseAddress!
                                    let mxyPtr = mxyBuf.baseAddress!
                                    let myPtr = myBuf.baseAddress!
                                    let cPtr = cBuf.baseAddress!
                                    for d in 0..<delays {
                                        let slot = (newest + d) % delays
                                        if sounded[slot] {
                                            let w = weight[d] + a * (1 - weight[d])
                                            weight[d] = w
                                            let invW = 1 / w
                                            let row = d * bins
                                            let hRow = slot * bins
                                            var score: Float = 0
                                            for b in 0..<bins {
                                                let i = row + b
                                                let h = histPtr[hRow + b]
                                                let yb = yPtr[b]
                                                let nmx = mxPtr[i] + a * (h - mxPtr[i])
                                                let nmxx = mxxPtr[i] + a * (h * h - mxxPtr[i])
                                                let nmxy = mxyPtr[i] + a * (h * yb - mxyPtr[i])
                                                let nmy = myPtr[i] + a * (yb - myPtr[i])
                                                mxPtr[i] = nmx
                                                mxxPtr[i] = nmxx
                                                mxyPtr[i] = nmxy
                                                myPtr[i] = nmy
                                                let mx = nmx * invW, my = nmy * invW, mxx = nmxx * invW
                                                let covariance = nmxy * invW - mx * my
                                                let variance = max(mxx - mx * mx, 0) + ridge * mxx + 1e-20
                                                let posCov = max(covariance, 0)
                                                let c = min(posCov / variance, strongest)
                                                cPtr[i] = c
                                                score += c * posCov
                                            }
                                            delayScore[d] = score
                                        }
                                        if weight[d] > 0, delayScore[d] > bestScore {
                                            best = d
                                            bestScore = delayScore[d]
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        guard weight[best] >= Self.learnt else { return passed() }

        var left: Float = 0, predicted: Float = 0
        let near = max(best - Self.spread, 0)...min(best + Self.spread, delays - 1)
        for b in 0..<bins {
            var e: Float = 0
            for d in near { e = max(e, coupling[d * bins + b] * history[(newest + d) % delays * bins + b]) }
            echo[b] = max(e, Self.tail * echo[b])
            let energy = yMag[b] * yMag[b]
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
        untransform(yr, yi)
        return (left, predicted, true)
    }

    /// The window unchanged; the echo's tail fades as it would.
    private func passed() -> (left: Float, predicted: Float, learnt: Bool) {
        var tail = Self.tail
        echo.withUnsafeMutableBufferPointer { buf in
            vDSP_vsmul(buf.baseAddress!, 1, &tail, buf.baseAddress!, 1, vDSP_Length(Self.bins))
        }
        untransform(yr, yi)
        return (0, 0, false)
    }

    /// The windowed samples' DFT, packed: bin 0's real part is DC, its imaginary the Nyquist bin.
    private func transform(_ samples: [Float], re: inout [Float], im: inout [Float]) {
        for k in 0..<Self.hop {
            dftEven[k] = samples[2 * k] * Self.window[2 * k]
            dftOdd[k] = samples[2 * k + 1] * Self.window[2 * k + 1]
        }
        vDSP_DFT_Execute(forward, dftEven, dftOdd, &re, &im)
    }

    private func untransform(_ re: [Float], _ im: [Float]) {
        vDSP_DFT_Execute(inverse, re, im, &dftEven, &dftOdd)
        let scale = 1 / Float(2 * Self.size)  // the forward and inverse DFTs scale by 2 and by the size
        for k in 0..<Self.hop {
            ifftOut[2 * k] = dftEven[k] * scale * Self.window[2 * k]
            ifftOut[2 * k + 1] = dftOdd[k] * scale * Self.window[2 * k + 1]
        }
    }

    private func magnitudes(_ re: [Float], _ im: [Float], into m: inout [Float]) {
        m[0] = abs(re[0])
        m[Self.bins - 1] = abs(im[0])
        for b in 1..<(Self.bins - 1) { m[b] = (re[b] * re[b] + im[b] * im[b]).squareRoot() }
    }
}
