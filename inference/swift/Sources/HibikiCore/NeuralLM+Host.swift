import Accelerate
import CoreML
import Foundation

/// The host's side of a `NeuralLM` frame: the trunk's inputs (the summed embeddings, RoPE tables,
/// cache slot and mask), the heads' and depformer's input rows, the depformer's Gumbel noise, and
/// reading Core ML's fp16 outputs.
extension NeuralLM {
    /// `temp * Gumbel(0, 1)` at 65,536 evenly spaced quantiles, in fp16 (128 KB): the table
    /// `fillGumbelNoise` draws from.
    static func gumbelTable(temp: Float) -> [Float16] {
        let t = Double(temp)
        return (0..<65536).map { i in
            let u = (Double(i) + 0.5) / 65536.0
            return Float16(-t * Foundation.log(-Foundation.log(u)))
        }
    }

    /// Adds the fp16 table rows at `rowIndices` into `sum` (fp32), using `scratch` (fp32).
    private func addTableRows(_ rowIndices: [Int], into sum: inout [Float], scratch: inout [Float]) {
        guard !rowIndices.isEmpty else { return }
        let dim = cfg.dim
        tables.withUnsafeBytes { raw in
            let base = raw.baseAddress!
            scratch.withUnsafeMutableBytes { dst in
                var out = vImage_Buffer(
                    data: dst.baseAddress!, height: 1, width: vImagePixelCount(dim),
                    rowBytes: dim * 4)
                let rowPtr = dst.baseAddress!.assumingMemoryBound(to: Float.self)
                sum.withUnsafeMutableBufferPointer { s in
                    let sumPtr = s.baseAddress!
                    for index in rowIndices {
                        var src = vImage_Buffer(
                            data: UnsafeMutableRawPointer(mutating: base + index * dim * 2),
                            height: 1, width: vImagePixelCount(dim), rowBytes: dim * 2)
                        vImageConvert_Planar16FtoPlanarF(&src, &out, 0)
                        vDSP_vadd(sumPtr, 1, rowPtr, 1, sumPtr, 1, vDSP_Length(dim))
                    }
                }
            }
        }
    }

    func preparedSourceSlot(for frame: Int) -> PreparedSource {
        (frame & 1) == 0 ? preparedSources.0 : preparedSources.1
    }

    /// Pre-sums the source audio embeddings (`dep_q ..< n_q`), direction entry, and RoPE cos/sin
    /// for `nextFrame` on the driving thread while the current frame's step runs on the ANE.
    func prepareSourceInputs(frame nextFrame: Int, source: [Int], direction: Int?) {
        let dim = cfg.dim
        let sourceQ = cfg.nQ - cfg.depQ
        precondition(source.count == sourceQ)
        let slot = preparedSourceSlot(for: nextFrame)
        vDSP_vclr(&slot.sum, 1, vDSP_Length(dim))
        var rows: [Int] = []
        rows.reserveCapacity(sourceQ)
        for (j, token) in source.enumerated() {
            precondition(token >= 0 && token <= cfg.card, "audio token \(token)")
            rows.append(cfg.textCard + 1 + (cfg.depQ + j) * (cfg.card + 1) + token)
        }
        addTableRows(rows, into: &slot.sum, scratch: &nextSourceRow)
        if let direction {
            slot.sum.withUnsafeMutableBufferPointer { s in
                vDSP_vadd(s.baseAddress!, 1, directionRows[direction], 1, s.baseAddress!, 1, vDSP_Length(dim))
            }
        }
        let half = ropeInvFreq.count
        let t = Double(nextFrame)
        for i in 0..<half {
            let angle = t * ropeInvFreq[i]
            slot.cos[i] = Float16(Foundation.cos(angle))
            slot.sin[i] = Float16(Foundation.sin(angle))
        }
        slot.direction = direction
        slot.tokens = source
        slot.frame = nextFrame
    }

    /// Starts pre-summing the next frame's text and early target embeddings into `nextTargetSum`.
    func startTargetPrefetch(text textToken: Int) {
        let dim = cfg.dim
        precondition(textToken >= 0 && textToken <= cfg.textCard, "text token \(textToken)")
        vDSP_vclr(&nextTargetSum, 1, vDSP_Length(dim))
        addTableRows([textToken], into: &nextTargetSum, scratch: &nextTargetRow)
    }

    /// Adds target codebooks `codebookStart ..< codebookStart + tokens.count` into `nextTargetSum`.
    func addTargetPrefetch(codebookStart: Int, tokens: [Int]) {
        var rows: [Int] = []
        rows.reserveCapacity(tokens.count)
        for (offset, token) in tokens.enumerated() {
            precondition(token >= 0 && token <= cfg.card, "audio token \(token)")
            rows.append(cfg.textCard + 1 + (codebookStart + offset) * (cfg.card + 1) + token)
        }
        addTableRows(rows, into: &nextTargetSum, scratch: &nextTargetRow)
    }

    /// The summed input embeddings (and the direction's entry), the RoPE tables of this frame's
    /// position, its cache slot, and the slot it writes unmasked while the ring fills.
    func fillTrunkInputs(text textIn: Int, audio: [Int]) {
        let dim = cfg.dim
        precondition(textIn >= 0 && textIn <= cfg.textCard, "text token \(textIn)")
        let prepared = preparedSourceSlot(for: frame)
        let sourceMatched =
            prepared.frame == frame
            && prepared.direction == direction
            && prepared.tokens.count == cfg.nQ - cfg.depQ
            && (0..<prepared.tokens.count).allSatisfy { prepared.tokens[$0] == audio[cfg.depQ + $0] }
        let targetMatched =
            sourceMatched
            && preparedTargetFrame == frame
            && preparedTargetText == textIn
            && preparedTargetTokens.count <= cfg.depQ
            && (0..<preparedTargetTokens.count).allSatisfy { preparedTargetTokens[$0] == audio[$0] }

        embRows.removeAll(keepingCapacity: true)
        if sourceMatched {
            embSum.withUnsafeMutableBufferPointer { dst in
                prepared.sum.withUnsafeBufferPointer { src in
                    dst.baseAddress!.update(from: src.baseAddress!, count: dim)
                }
            }
            if targetMatched {
                embSum.withUnsafeMutableBufferPointer { s in
                    vDSP_vadd(s.baseAddress!, 1, nextTargetSum, 1, s.baseAddress!, 1, vDSP_Length(dim))
                }
                for q in preparedTargetTokens.count..<cfg.depQ {
                    let token = audio[q]
                    precondition(token >= 0 && token <= cfg.card, "audio token \(token)")
                    embRows.append(cfg.textCard + 1 + q * (cfg.card + 1) + token)
                }
            } else {
                embRows.append(textIn)
                for q in 0..<cfg.depQ {
                    let token = audio[q]
                    precondition(token >= 0 && token <= cfg.card, "audio token \(token)")
                    embRows.append(cfg.textCard + 1 + q * (cfg.card + 1) + token)
                }
            }
            addTableRows(embRows, into: &embSum, scratch: &embRow)
        } else {
            embRows.append(textIn)
            for (q, token) in audio.enumerated() {
                precondition(token >= 0 && token <= cfg.card, "audio token \(token)")
                embRows.append(cfg.textCard + 1 + q * (cfg.card + 1) + token)
            }
            vDSP_vclr(&embSum, 1, vDSP_Length(dim))
            addTableRows(embRows, into: &embSum, scratch: &embRow)
            if let direction {
                embSum.withUnsafeMutableBufferPointer { s in
                    vDSP_vadd(s.baseAddress!, 1, directionRows[direction], 1, s.baseAddress!, 1, vDSP_Length(dim))
                }
            }
        }
        embSum.withUnsafeMutableBytes { src in
            var input = vImage_Buffer(
                data: src.baseAddress!, height: 1, width: vImagePixelCount(dim), rowBytes: dim * 4)
            var output = vImage_Buffer(
                data: x.dataPointer, height: 1, width: vImagePixelCount(dim), rowBytes: dim * 2)
            vImageConvert_PlanarFtoPlanar16F(&input, &output, 0)
        }

        let half = cos.count
        let c = cos.dataPointer.bindMemory(to: Float16.self, capacity: half)
        let s = sin.dataPointer.bindMemory(to: Float16.self, capacity: half)
        if sourceMatched {
            prepared.cos.withUnsafeBufferPointer { c.update(from: $0.baseAddress!, count: half) }
            prepared.sin.withUnsafeBufferPointer { s.update(from: $0.baseAddress!, count: half) }
        } else {
            let t = Double(frame)
            for i in 0..<half {
                // Positions grow without bound; the angle is computed in Double.
                let angle = t * ropeInvFreq[i]
                c[i] = Float16(Foundation.cos(angle))
                s[i] = Float16(Foundation.sin(angle))
            }
        }
        slot.dataPointer.bindMemory(to: Int32.self, capacity: 1)[0] = Int32(frame % cfg.context)
        if frame < cfg.context {
            mask.dataPointer.bindMemory(to: Float16.self, capacity: mask.count)[frame] = 0
        }
    }

    /// Row `row` of an fp16 `table` of `width` columns into `array` [1, width].
    func copyRow(_ row: Int, of table: Data, width: Int, into array: MLMultiArray) {
        let dst = array.dataPointer.bindMemory(to: Float16.self, capacity: width)
        table.withUnsafeBytes { raw in
            let src = raw.bindMemory(to: Float16.self).baseAddress! + row * width
            dst.update(from: src, count: width)
        }
    }

    /// Fills `noise` [dep_q, card] fp16 with i.i.d. `temp * Gumbel(0, 1)` from `gumbelLUT`.
    func fillGumbelNoise(into noise: MLMultiArray, using rng: inout SplitMix64) {
        let n = noise.count
        let dst = noise.dataPointer.bindMemory(to: Float16.self, capacity: n)
        gumbelLUT.withUnsafeBufferPointer { lut in
            let table = lut.baseAddress!
            var i = 0
            while i + 3 < n {
                let r = rng.next()
                dst[i] = table[Int(r & 0xFFFF)]
                dst[i + 1] = table[Int((r >> 16) & 0xFFFF)]
                dst[i + 2] = table[Int((r >> 32) & 0xFFFF)]
                dst[i + 3] = table[Int(r >> 48)]
                i += 4
            }
            while i < n {
                dst[i] = table[Int(rng.next() & 0xFFFF)]
                i += 1
            }
        }
    }

    /// Reads row `row` of a 2-D fp16 Core ML output into a preallocated `dst` buffer.
    func readRow(_ row: Int, of array: MLMultiArray, into dst: inout [Float]) {
        let shape = array.shape.map(\.intValue)
        let strides = array.strides.map(\.intValue)
        precondition(shape.count == 2 && array.dataType == .float16 && row < shape[0] && dst.count == shape[1])
        let width = shape[1]
        array.withUnsafeBufferPointer(ofType: Float16.self) { values in
            dst.withUnsafeMutableBufferPointer { out in
                let base = values.baseAddress! + row * strides[0]
                if strides[1] == 1 {
                    var src = vImage_Buffer(
                        data: UnsafeMutableRawPointer(mutating: base),
                        height: 1, width: vImagePixelCount(width), rowBytes: width * 2)
                    var dest = vImage_Buffer(
                        data: out.baseAddress!,
                        height: 1, width: vImagePixelCount(width), rowBytes: width * 4)
                    vImageConvert_Planar16FtoPlanarF(&src, &dest, 0)
                } else {
                    for c in 0..<width { out[c] = Float(base[c * strides[1]]) }
                }
            }
        }
    }

    /// Reads exact integer token IDs from a 1-D fp16 Core ML output `[count]`.
    func readTokens(_ array: MLMultiArray, count: Int) -> [Int] {
        let stride = array.strides[0].intValue
        return array.withUnsafeBufferPointer(ofType: Float16.self) { values in
            (0..<count).map { i in
                let tok = Int(Float(values[i * stride]).rounded())
                precondition(tok >= 0 && tok < cfg.card, "depformer token \(tok)")
                return tok
            }
        }
    }

    /// A 2-D fp16 output's rows as Float, by its strides (Core ML may pad rows).
    func rows(_ array: MLMultiArray) -> [[Float]] {
        let shape = array.shape.map(\.intValue)
        let strides = array.strides.map(\.intValue)
        precondition(shape.count == 2 && array.dataType == .float16)
        let width = shape[1]
        return array.withUnsafeBufferPointer(ofType: Float16.self) { values in
            (0..<shape[0]).map { r in
                [Float](unsafeUninitializedCapacity: width) { row, count in
                    let base = values.baseAddress! + r * strides[0]
                    if strides[1] == 1 {
                        var src = vImage_Buffer(
                            data: UnsafeMutableRawPointer(mutating: base),
                            height: 1, width: vImagePixelCount(width), rowBytes: width * 2)
                        var dst = vImage_Buffer(
                            data: row.baseAddress!,
                            height: 1, width: vImagePixelCount(width), rowBytes: width * 4)
                        vImageConvert_Planar16FtoPlanarF(&src, &dst, 0)
                    } else {
                        for c in 0..<width { row[c] = Float(base[c * strides[1]]) }
                    }
                    count = width
                }
            }
        }
    }
}
