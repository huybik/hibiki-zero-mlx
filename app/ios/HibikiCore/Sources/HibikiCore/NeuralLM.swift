import Accelerate
import CoreML
import Foundation

/// A Hibiki-Zero LM in Core ML, on the Neural Engine by default: the models
/// `inference/coreml/export_lm_coreml.py` writes from `lm_step.py`. The audio comes from the
/// parallel heads (`lm-heads.mlmodelc`), a fused depformer (`lm-depformer.mlmodelc`, one call
/// for all slices with in-graph top-k Gumbel-max sampling: a `depformer_parallel` student's; or
/// the 3B's in chunks of slices, `lm_coreml.depformer`, each handing the next its keys, values
/// and input embedding), or legacy per-slice `lm-depformer-K.mlmodelc` models.
///
///     host:   x = text_emb[text] + sum of audio_embs[q][audio q]     (lm-embeddings.bin, fp16)
///                 + the chosen direction's entry, for a model with the table (lm-direction.bin)
///     trunk:  x, cos, sin, mask, slot -> hidden, text_logits        (KV cache: Core ML state)
///             (or its chunks in order, `lm_coreml.trunk`, each with its own cache: those
///              before the last return the residual stream, the next one's x)
///     host:   text token sampled
///     heads:  hidden, text_emb[sampled text] -> audio_logits [dep_q, card]; sampled
///   or, slice k = 0 ..< slices:
///     host:   emb = slice k's table [the token before: the text, else codebook k - 1]
///                                                              (lm-depformer-embeddings.bin)
///     slice:  hidden, emb, keys and values of slices < k -> logits, key, value
///     host:   codebook k sampled (the last slice: the last parallel_codebooks)
///
/// The KV cache is a ring of `context` slots: frame t writes slot t mod context and sees the
/// slots written so far, as `lm_step.Inputs.at` computes. A frame runs on a serial queue, so
/// `start` returns at once and the caller's codec work overlaps it.
final class NeuralLM: FrameLM {
    let cfg: HibikiConfig
    /// The trunk's chunks in order (most models have one).
    private let trunks: [MLModel]
    /// The parallel heads; nil for a depformer model, which has `depformers` (fused) or `slices`.
    private let heads: MLModel?
    /// The fused depformer's chunks in order (most models have one, `lm-depformer.mlmodelc`); none
    /// for heads or per-slice directories.
    private let depformers: [MLModel]
    private let slices: [MLModel]
    /// The slices' input tables, memory-mapped: for `depformer`, slice 0's [text_card + 1, d];
    /// for `slices`, slice 0's followed by each later slice's [card + 1, d].
    private let sliceTables: Data?
    /// Slice k's inputs: its table row, and (k > 0) the keys and values of the frame's slices
    /// before it, [layers, heads, k, head_dim], at `past[k - 1]`.
    private let sliceEmb: MLMultiArray
    private let past: [(keys: MLMultiArray, values: MLMultiArray)]
    /// Each fused depformer chunk's Gumbel noise [its codebooks, card] fp16 (zeros when
    /// temp == 0), filled from a 65,536-entry quantile LUT (128 KB, pre-scaled by `temp`) using 4
    /// lookups per 64-bit RNG step.
    private let depformerNoise: [MLMultiArray]
    private let gumbelLUT: [Float16]
    /// Each trunk chunk's KV cache; empty only while `reset` replaces them, so two never coexist
    /// (172 MB for a 14-layer trunk).
    private var states: [MLState] = []
    /// The input tables, memory-mapped: text_emb [text_card + 1, dim], then each audio_embs
    /// [card + 1, dim].
    private let tables: Data
    /// The direction table's entries (`lm-direction.bin`, [directions, dim] fp16), and the one
    /// every frame adds: none for a model without the table.
    private let directionRows: [[Float]]
    private var direction: Int?
    private var cachedDirection: Int?
    private let textSampler: Sampler
    private let audioSampler: Sampler
    private var rng = SplitMix64(seed: UInt64.random(in: 0...UInt64.max))
    private var noiseRng: SplitMix64
    private let queue = DispatchQueue(label: "hibiki.neural-lm", qos: .userInteractive)
    private let prepQueue = DispatchQueue(label: "hibiki.neural-lm.prep", qos: .userInteractive)
    private let prepGroup = DispatchGroup()
    /// The trunk's inputs, rewritten each frame; `mask` changes only while the ring fills.
    private let x: MLMultiArray
    private let cos: MLMultiArray
    private let sin: MLMultiArray
    private let mask: MLMultiArray
    private let slot: MLMultiArray
    private let trunk0Provider: MLDictionaryFeatureProvider
    private let ropeInvFreq: [Double]
    private var embSum: [Float]
    private var embRow: [Float]
    private var embRows: [Int]
    private final class PreparedSource {
        var frame = -1
        var direction: Int?
        var tokens: [Int] = []
        var sum: [Float]
        var cos: [Float16]
        var sin: [Float16]

        init(dim: Int, half: Int) {
            sum = [Float](repeating: 0, count: dim)
            cos = [Float16](repeating: 0, count: half)
            sin = [Float16](repeating: 0, count: half)
        }
    }

    private var textLogits: [Float]
    /// Next frame's source embedding sum + direction + RoPE, double-buffered by `frame & 1` so the
    /// driving thread can write frame `t + 1` while `queue` reads frame `t` without synchronization.
    private let preparedSources: (PreparedSource, PreparedSource)
    private var nextSourceRow: [Float]
    /// Next frame's text + early target codebook embedding sum, prepared on `prepQueue` while the
    /// later depformer chunks run on the Neural Engine.
    private var nextTargetSum: [Float]
    private var nextTargetRow: [Float]
    private var preparedTargetFrame = -1
    private var preparedTargetText = -1
    private var preparedTargetTokens: [Int] = []
    private let text: MLMultiArray
    private var frame = 0

    init(directory: URL, cfg: HibikiConfig, computeUnits: MLComputeUnits) throws {
        self.cfg = cfg
        let file = { (name: String) throws -> URL in
            let url = directory.appending(path: name)
            guard FileManager.default.fileExists(atPath: url.path) else {
                throw HibikiError.missingFile(url)
            }
            return url
        }
        let config = MLModelConfiguration()
        config.computeUnits = computeUnits
        trunks = try cfg.lmCoreMLTrunk.map {
            try MLModel(contentsOf: file("\($0).mlmodelc"), configuration: config)
        }
        let isDepformer = cfg.audioHeads != "parallel"
        heads = isDepformer ? nil : try MLModel(contentsOf: file("lm-heads.mlmodelc"), configuration: config)
        let fusedNames = cfg.lmCoreMLDepformer
            ?? (FileManager.default.fileExists(atPath: directory.appending(path: "lm-depformer.mlmodelc").path)
                ? ["lm-depformer"] : [])
        let fused = isDepformer && !fusedNames.isEmpty
        depformers = fused
            ? try fusedNames.map { try MLModel(contentsOf: file("\($0).mlmodelc"), configuration: config) } : []
        slices = (isDepformer && !fused)
            ? try (0..<cfg.depformerSlices).map {
                try MLModel(contentsOf: file("lm-depformer-\($0).mlmodelc"), configuration: config)
            }
            : []
        sliceTables = isDepformer
            ? try Data(contentsOf: file("lm-depformer-embeddings.bin"), options: .alwaysMapped) : nil
        states = trunks.map { $0.makeState() }
        tables = try Data(contentsOf: file("lm-embeddings.bin"), options: .alwaysMapped)
        let rows = cfg.textCard + 1 + cfg.nQ * (cfg.card + 1)
        guard tables.count == rows * cfg.dim * MemoryLayout<Float16>.size else {
            throw HibikiError.unsupported("lm-embeddings.bin of \(tables.count) bytes")
        }
        if cfg.directions.isEmpty {
            directionRows = []
        } else {
            let table = try Data(contentsOf: file("lm-direction.bin"))
            guard table.count == cfg.directions.count * cfg.dim * MemoryLayout<Float16>.size else {
                throw HibikiError.unsupported("lm-direction.bin of \(table.count) bytes")
            }
            let values = table.withUnsafeBytes { $0.bindMemory(to: Float16.self).map(Float.init) }
            directionRows = cfg.directions.indices.map { Array(values[($0 * cfg.dim)..<(($0 + 1) * cfg.dim)]) }
            direction = 0
            cachedDirection = 0
        }
        let d = cfg.depformerDim, headDim = cfg.depformerDim / cfg.depformerNumHeads
        if let sliceTables {
            let rows = fused ? (cfg.textCard + 1) : (cfg.textCard + 1 + (slices.count - 1) * (cfg.card + 1))
            guard sliceTables.count == rows * d * MemoryLayout<Float16>.size else {
                throw HibikiError.unsupported("lm-depformer-embeddings.bin of \(sliceTables.count) bytes")
            }
        }
        // A frame reads 33 rows of the mapped tables, and a row's first read waits on flash: on
        // the iPhone 13 Pro Max the first turn's new tokens took the host part from ~5 to 30–90 ms
        // a frame for its first ~5 s. Reading each file through once while the model loads puts
        // its pages in the page cache the mapping shares. (`FileHandle` reads would return
        // autoreleased buffers, which this thread keeps: 443 MB.)
        var buffer = [UInt8](repeating: 0, count: 8 << 20)
        for name in ["lm-embeddings.bin"] + (isDepformer ? ["lm-depformer-embeddings.bin"] : []) {
            let fd = open(try file(name).path, O_RDONLY)
            guard fd >= 0 else { throw HibikiError.unsupported("reading \(name): errno \(errno)") }
            defer { close(fd) }
            while buffer.withUnsafeMutableBytes({ read(fd, $0.baseAddress, $0.count) }) > 0 {}
        }
        let sampling = cfg.lmGenConfig
        if fused, sampling.temp > 0, let baked = cfg.lmCoreMLDepformerTopK, baked != sampling.topK {
            throw HibikiError.unsupported("fused lm-depformer top_k \(baked) for lm_gen_config top_k \(sampling.topK)")
        }
        let half = cfg.dim / cfg.numHeads / 2
        var inputs: [(MLModel, String, [Int])] = []
        var outputs: [(MLModel, String, [Int])] = []
        for trunk in trunks {
            inputs += [
                (trunk, "x", [1, cfg.dim]), (trunk, "cos", [1, half]), (trunk, "sin", [1, half]),
                (trunk, "mask", [1, cfg.context]), (trunk, "slot", [1]),
            ]
            outputs += trunk === trunks.last
                ? [(trunk, "hidden", [1, cfg.dim]), (trunk, "text_logits", [1, cfg.textCard])]
                : [(trunk, "residual", [1, cfg.dim])]
        }
        if let heads {
            inputs += [(heads, "hidden", [1, cfg.dim]), (heads, "text", [1, cfg.dim])]
            outputs += [(heads, "audio_logits", [cfg.depQ, cfg.card])]
        }
        // A chunk's codebooks are the rows of its noise; the next chunk takes its keys and values.
        let codebooks = depformers.map {
            $0.modelDescription.inputDescriptionsByName["noise"]?.multiArrayConstraint?.shape.first?.intValue ?? 0
        }
        for (i, depformer) in depformers.enumerated() {
            inputs += [
                (depformer, "hidden", [1, cfg.dim]), (depformer, "emb", [1, d]),
                (depformer, "noise", [codebooks[i], cfg.card]),
            ]
            outputs += [(depformer, "tokens", [codebooks[i]])]
            if depformer !== depformers.last {
                let past = depformer.modelDescription.outputDescriptionsByName["new_keys"]?
                    .multiArrayConstraint?.shape.map(\.intValue) ?? []
                outputs += [(depformer, "new_values", past), (depformer, "next_emb", [1, d])]
                inputs += [(depformers[i + 1], "keys", past), (depformers[i + 1], "values", past)]
            }
        }
        if fused, codebooks.reduce(0, +) != cfg.depQ {
            throw HibikiError.unsupported("lm-depformer chunks of \(codebooks) codebooks for dep_q \(cfg.depQ)")
        }
        for (k, slice) in slices.enumerated() {
            let pastShape = [cfg.depformerNumLayers, cfg.depformerNumHeads, k, headDim]
            let keyShape = [cfg.depformerNumLayers, cfg.depformerNumHeads, 1, headDim]
            inputs += [(slice, "hidden", [1, cfg.dim]), (slice, "emb", [1, d])]
            if k > 0 { inputs += [(slice, "keys", pastShape), (slice, "values", pastShape)] }
            let codebooks = k == slices.count - 1 ? cfg.depQ - k : 1
            outputs += [(slice, "logits", [codebooks, cfg.card]), (slice, "key", keyShape), (slice, "value", keyShape)]
        }
        for (model, name, shape) in inputs + outputs {
            let description = model.modelDescription
            let feature = description.inputDescriptionsByName[name]
                ?? description.outputDescriptionsByName[name]
            let actual = feature?.multiArrayConstraint?.shape.map(\.intValue)
            guard actual == shape else {
                throw HibikiError.unsupported("Core ML LM \(name) \(actual ?? []) for \(shape)")
            }
        }
        let array = { (shape: [Int], type: MLMultiArrayDataType) in
            try MLMultiArray(shape: shape.map(NSNumber.init), dataType: type)
        }
        x = try array([1, cfg.dim], .float16)
        cos = try array([1, half], .float16)
        sin = try array([1, half], .float16)
        mask = try array([1, cfg.context], .float16)
        slot = try array([1], .int32)
        trunk0Provider = try MLDictionaryFeatureProvider(dictionary: [
            "x": x, "cos": cos, "sin": sin, "mask": mask, "slot": slot,
        ])
        ropeInvFreq = (0..<half).map { exp(-log(cfg.maxPeriod) * Double($0) / Double(half)) }
        embSum = [Float](repeating: 0, count: cfg.dim)
        embRow = [Float](repeating: 0, count: cfg.dim)
        embRows = []
        embRows.reserveCapacity(1 + cfg.nQ)
        textLogits = [Float](repeating: 0, count: cfg.textCard)
        preparedSources = (PreparedSource(dim: cfg.dim, half: half), PreparedSource(dim: cfg.dim, half: half))
        nextSourceRow = [Float](repeating: 0, count: cfg.dim)
        nextTargetSum = [Float](repeating: 0, count: cfg.dim)
        nextTargetRow = [Float](repeating: 0, count: cfg.dim)
        noiseRng = SplitMix64(seed: rng.next())
        text = try array([1, cfg.dim], .float16)
        sliceEmb = try array([1, d], .float16)
        past = try (1..<max(slices.count, 1)).map { k in
            let shape = [cfg.depformerNumLayers, cfg.depformerNumHeads, k, headDim]
            return (try array(shape, .float16), try array(shape, .float16))
        }
        depformerNoise = try codebooks.map { rows in
            let noise = try array([rows, cfg.card], .float16)
            memset(noise.dataPointer, 0, noise.count * MemoryLayout<Float16>.size)
            return noise
        }
        if fused, sampling.temp > 0 {
            let t = Double(sampling.temp)
            gumbelLUT = (0..<65536).map { i in
                let u = (Double(i) + 0.5) / 65536.0
                return Float16(-t * Foundation.log(-Foundation.log(u)))
            }
        } else {
            gumbelLUT = []
        }
        textSampler = Sampler(temp: sampling.tempText, topK: sampling.topKText)
        audioSampler = Sampler(temp: sampling.temp, topK: sampling.topK)
        closeMask()
    }

    func reset() {
        queue.sync {
            prepGroup.wait()
            frame = 0
            preparedSources.0.frame = -1
            preparedSources.1.frame = -1
            preparedTargetFrame = -1
            states = []
            states = trunks.map { $0.makeState() }
            closeMask()
        }
    }

    /// Masks every cache slot: a new session has written none.
    private func closeMask() {
        let m = mask.dataPointer.bindMemory(to: Float16.self, capacity: mask.count)
        for j in 0..<mask.count { m[j] = -1e4 }
    }

    func seed(_ value: UInt64) {
        queue.sync {
            prepGroup.wait()
            rng = SplitMix64(seed: value)
            noiseRng = SplitMix64(seed: value ^ 0x9E37_79B9_7F4A_7C15)
        }
    }

    /// The entry of the direction table every frame adds, by index into `cfg.directions`.
    var directionIndex: Int? {
        get { queue.sync { direction } }
        set {
            precondition(
                newValue.map(cfg.directions.indices.contains) ?? cfg.directions.isEmpty,
                "direction \(String(describing: newValue)) of \(cfg.directions)")
            cachedDirection = newValue
            queue.sync {
                direction = newValue
                preparedSources.0.frame = -1
                preparedSources.1.frame = -1
            }
        }
    }

    private func preparedSourceSlot(for frame: Int) -> PreparedSource {
        (frame & 1) == 0 ? preparedSources.0 : preparedSources.1
    }

    /// Pre-sums the source audio embeddings, direction entry and RoPE tables for `nextFrame` on
    /// the driving thread while the current frame's step runs on the Neural Engine.
    func prepareNextSource(frame nextFrame: Int, source: [Int]) {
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
        let dir = cachedDirection
        if let dir {
            slot.sum.withUnsafeMutableBufferPointer { s in
                vDSP_vadd(s.baseAddress!, 1, directionRows[dir], 1, s.baseAddress!, 1, vDSP_Length(dim))
            }
        }
        let half = ropeInvFreq.count
        let t = Double(nextFrame)
        for i in 0..<half {
            let angle = t * ropeInvFreq[i]
            slot.cos[i] = Float16(Foundation.cos(angle))
            slot.sin[i] = Float16(Foundation.sin(angle))
        }
        slot.direction = dir
        slot.tokens = source
        slot.frame = nextFrame
    }

    func start(text: Int, audio: [Int]) -> () throws -> LMStep {
        let done = DispatchSemaphore(value: 0)
        var result: Result<LMStep, Error>!
        queue.async {
            // Core ML returns autoreleased objects, which a queue thread keeps until it drains.
            result = Result { try autoreleasepool { try self.step(text: text, audio: audio) } }
            done.signal()
        }
        return {
            done.wait()
            return try result.get()
        }
    }

    private func step(text textIn: Int, audio audioIn: [Int]) throws -> LMStep {
        precondition(audioIn.count == cfg.nQ)
        var busy = LMBusy()
        var clock = DispatchTime.now()
        func lap() -> Double {
            let now = DispatchTime.now()
            defer { clock = now }
            return seconds(clock, now)
        }
        fillTrunkInputs(text: textIn, audio: audioIn)
        busy.host += lap()
        let overlapNoise = !depformers.isEmpty && !gumbelLUT.isEmpty
        if overlapNoise {
            prepQueue.async(group: prepGroup) {
                for noise in self.depformerNoise {
                    self.fillGumbelNoise(into: noise, using: &self.noiseRng)
                }
            }
        }
        defer { prepGroup.wait() }
        var input = x
        var out: MLFeatureProvider!
        for (i, (trunk, state)) in zip(trunks, states).enumerated() {
            let provider = i == 0
                ? trunk0Provider
                : try MLDictionaryFeatureProvider(dictionary: [
                    "x": input, "cos": cos, "sin": sin, "mask": mask, "slot": slot,
                ])
            out = try trunk.prediction(from: provider, using: state)
            if trunk !== trunks.last { input = out.featureValue(for: "residual")!.multiArrayValue! }
        }
        busy.trunk += lap()
        let hidden = out.featureValue(for: "hidden")!.multiArrayValue!
        readRow(0, of: out.featureValue(for: "text_logits")!.multiArrayValue!, into: &textLogits)
        let textToken = textSampler(textLogits, using: &rng)
        var audioTokens: [Int] = []
        if let heads {
            copyRow(textToken, of: tables, width: cfg.dim, into: text)
            busy.host += lap()
            let audioOut = try heads.prediction(
                from: MLDictionaryFeatureProvider(dictionary: ["hidden": hidden, "text": text]))
            busy.heads += lap()
            let logits = rows(audioOut.featureValue(for: "audio_logits")!.multiArrayValue!)
            precondition(logits.count == cfg.depQ && logits[0].count == cfg.card)
            audioTokens = logits.map { audioSampler($0, using: &rng) }
        }
        if !depformers.isEmpty {
            copyRow(textToken, of: sliceTables!, width: cfg.depformerDim, into: sliceEmb)
            if overlapNoise { prepGroup.wait() }
            busy.host += lap()
            let nextFrame = frame + 1
            let delays = cfg.audioDelays
            let padToken = cfg.audioPaddingToken
            let curFrame = frame
            preparedTargetFrame = -1
            if depformers.count > 1 {
                prepQueue.async(group: prepGroup) {
                    self.startTargetPrefetch(text: textToken)
                }
            }
            var prefetched: [Int] = []
            var features: [String: Any] = ["hidden": hidden, "emb": sliceEmb]
            for (chunkIdx, (depformer, noise)) in zip(depformers, depformerNoise).enumerated() {
                features["noise"] = noise
                let out = try depformer.prediction(from: MLDictionaryFeatureProvider(dictionary: features))
                let cbStart = audioTokens.count
                let chunkTokens = readTokens(
                    out.featureValue(for: "tokens")!.multiArrayValue!, count: noise.shape[0].intValue)
                audioTokens += chunkTokens
                if chunkIdx < depformers.count - 1 {
                    let nextTokens = chunkTokens.enumerated().map { offset, tok in
                        curFrame >= delays[cbStart + offset] ? tok : padToken
                    }
                    prefetched += nextTokens
                    prepQueue.async(group: prepGroup) {
                        self.addTargetPrefetch(codebookStart: cbStart, tokens: nextTokens)
                    }
                    features = [
                        "hidden": hidden, "emb": out.featureValue(for: "next_emb")!.multiArrayValue!,
                        "keys": out.featureValue(for: "new_keys")!.multiArrayValue!,
                        "values": out.featureValue(for: "new_values")!.multiArrayValue!,
                    ]
                }
            }
            if depformers.count > 1 {
                prepGroup.wait()
                preparedTargetFrame = nextFrame
                preparedTargetText = textToken
                preparedTargetTokens = prefetched
            }
            busy.heads += lap()
        }
        for (k, slice) in slices.enumerated() {
            // The token before codebook k: the text, else codebook k - 1, in slice k's table.
            let previous = audioTokens.last ?? textToken
            let row = k == 0 ? previous : cfg.textCard + 1 + (k - 1) * (cfg.card + 1) + previous
            copyRow(row, of: sliceTables!, width: cfg.depformerDim, into: sliceEmb)
            var features: [String: Any] = ["hidden": hidden, "emb": sliceEmb]
            if k > 0 { features["keys"] = past[k - 1].keys; features["values"] = past[k - 1].values }
            busy.host += lap()
            let sliceOut = try slice.prediction(from: MLDictionaryFeatureProvider(dictionary: features))
            busy.heads += lap()
            for later in (k + 1)..<slices.count {
                place(sliceOut.featureValue(for: "key")!.multiArrayValue!, at: k, in: past[later - 1].keys)
                place(sliceOut.featureValue(for: "value")!.multiArrayValue!, at: k, in: past[later - 1].values)
            }
            audioTokens += rows(sliceOut.featureValue(for: "logits")!.multiArrayValue!).map {
                audioSampler($0, using: &rng)
            }
        }
        precondition(audioTokens.count == cfg.depQ)
        busy.host += lap()
        frame += 1
        return LMStep(text: textToken, audio: audioTokens, busy: busy)
    }

    /// A slice's key or value [layers, heads, 1, head_dim] (by its strides) into position `k` of
    /// a later slice's past [layers, heads, n, head_dim], which this class allocated contiguous.
    private func place(_ source: MLMultiArray, at k: Int, in past: MLMultiArray) {
        let shape = past.shape.map(\.intValue)
        let (layers, heads, n, width) = (shape[0], shape[1], shape[2], shape[3])
        let strides = source.strides.map(\.intValue)
        let dst = past.dataPointer.bindMemory(to: Float16.self, capacity: past.count)
        source.withUnsafeBufferPointer(ofType: Float16.self) { src in
            for l in 0..<layers {
                for h in 0..<heads {
                    let from = src.baseAddress! + l * strides[0] + h * strides[1]
                    let to = dst + ((l * heads + h) * n + k) * width
                    for i in 0..<width { to[i] = from[i * strides[3]] }
                }
            }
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

    private func startTargetPrefetch(text textToken: Int) {
        let dim = cfg.dim
        precondition(textToken >= 0 && textToken <= cfg.textCard, "text token \(textToken)")
        vDSP_vclr(&nextTargetSum, 1, vDSP_Length(dim))
        addTableRows([textToken], into: &nextTargetSum, scratch: &nextTargetRow)
    }

    private func addTargetPrefetch(codebookStart: Int, tokens: [Int]) {
        var rows: [Int] = []
        rows.reserveCapacity(tokens.count)
        for (offset, token) in tokens.enumerated() {
            precondition(token >= 0 && token <= cfg.card, "audio token \(token)")
            rows.append(cfg.textCard + 1 + (codebookStart + offset) * (cfg.card + 1) + token)
        }
        addTableRows(rows, into: &nextTargetSum, scratch: &nextTargetRow)
    }

    /// The summed input embeddings (and the direction's entry), the RoPE tables of this frame's position, its cache slot,
    /// and the slot it writes unmasked while the ring fills.
    private func fillTrunkInputs(text textIn: Int, audio: [Int]) {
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
    private func copyRow(_ row: Int, of table: Data, width: Int, into array: MLMultiArray) {
        let dst = array.dataPointer.bindMemory(to: Float16.self, capacity: width)
        table.withUnsafeBytes { raw in
            let src = raw.bindMemory(to: Float16.self).baseAddress! + row * width
            dst.update(from: src, count: width)
        }
    }

    /// Fills `noise` [dep_q, card] fp16 with i.i.d. `temp * Gumbel(0, 1)` from `gumbelLUT`.
    private func fillGumbelNoise(into noise: MLMultiArray, using rng: inout SplitMix64) {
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
    private func readRow(_ row: Int, of array: MLMultiArray, into dst: inout [Float]) {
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
    private func readTokens(_ array: MLMultiArray, count: Int) -> [Int] {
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
    private func rows(_ array: MLMultiArray) -> [[Float]] {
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
