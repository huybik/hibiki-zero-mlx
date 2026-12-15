import CoreML
import Foundation

/// A Hibiki-Zero LM in Core ML, on the Neural Engine by default: the models
/// `inference/coreml/export_lm_coreml.py` writes from `lm_step.py`. The audio comes from the
/// parallel heads (`lm-heads.mlmodelc`) or the depformer (`lm-depformer.mlmodelc`, one call for
/// all slices with in-graph top-k Gumbel-max sampling).
///
///     host:   x = text_emb[text] + sum of audio_embs[q][audio q]     (lm-embeddings.bin, fp16)
///                 + the chosen direction's entry, for a model with the table (lm-direction.bin)
///     trunk:  x, cos, sin, mask, slot -> hidden, text_logits        (KV cache: Core ML state)
///             (or its chunks in order, `lm_coreml.trunk`, each with its own cache: those
///              before the last return the residual stream, the next one's x)
///     host:   text token sampled
///     heads:  hidden, text_emb[sampled text] -> audio_logits [dep_q, card]; sampled
///   or:
///     host:   emb = slice 0's table [the sampled text]  (lm-depformer-embeddings.bin);
///             noise = temp * Gumbel(0, 1) [dep_q, card]
///     depformer:  hidden, emb, noise -> tokens [dep_q]
///             (or its chunks of slices in order, `lm_coreml.depformer`: each takes its
///              codebooks' noise and the chunk before's keys, values and next_emb)
///
/// The KV cache is a ring of `context` slots: frame t writes slot t mod context and sees the
/// slots written so far, as `lm_step.Inputs.at` computes. A frame runs on a serial queue, so
/// `start` returns at once and the caller's codec work overlaps it.
final class NeuralLM {
    let cfg: HibikiConfig
    /// The trunk's chunks in order (most models have one).
    private let trunks: [MLModel]
    /// The parallel heads; nil for a depformer model, which has `depformers`.
    private let heads: MLModel?
    /// The depformer's chunks in order (most models have one, `lm-depformer.mlmodelc`); none
    /// for the heads.
    private let depformers: [MLModel]
    /// The depformer's input table (slice 0's) [text_card + 1, d], memory-mapped, and its row of
    /// the sampled text, the depformer's `emb`.
    private let depformerTable: Data?
    private let depformerEmb: MLMultiArray
    /// Each depformer chunk's Gumbel noise [its codebooks, card] fp16 (zeros when temp == 0),
    /// filled from a 65,536-entry quantile LUT (128 KB, pre-scaled by `temp`) using 4 lookups per
    /// 64-bit RNG step.
    private let depformerNoise: [MLMultiArray]
    let gumbelLUT: [Float16]
    /// Each trunk chunk's KV cache; empty only while `reset` replaces them, so two never coexist
    /// (172 MB for a 14-layer trunk).
    private var states: [MLState] = []
    /// The input tables, memory-mapped: text_emb [text_card + 1, dim], then each audio_embs
    /// [card + 1, dim].
    let tables: Data
    /// The direction table's entries (`lm-direction.bin`, [directions, dim] fp16), and the one
    /// every frame adds: none for a model without the table.
    let directionRows: [[Float]]
    var direction: Int?
    private var cachedDirection: Int?
    private let textSampler: Sampler
    private let audioSampler: Sampler
    var rng = SplitMix64(seed: UInt64.random(in: 0...UInt64.max))
    var noiseRng: SplitMix64
    private let queue = DispatchQueue(label: "hibiki.neural-lm", qos: .userInteractive)
    private let prepQueue = DispatchQueue(label: "hibiki.neural-lm.prep", qos: .userInteractive)
    private let prepGroup = DispatchGroup()
    /// The trunk's inputs, rewritten each frame; `mask` changes only while the ring fills.
    let x: MLMultiArray
    let cos: MLMultiArray
    let sin: MLMultiArray
    let mask: MLMultiArray
    let slot: MLMultiArray
    private let trunk0Provider: MLDictionaryFeatureProvider
    let ropeInvFreq: [Double]
    var embSum: [Float]
    var embRow: [Float]
    var embRows: [Int]
    final class PreparedSource {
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

    var textLogits: [Float]
    /// Next frame's source embedding sum + direction + RoPE, double-buffered by `frame & 1` so the
    /// driving thread can write frame `t + 1` while `queue` reads frame `t` without synchronization.
    let preparedSources: (PreparedSource, PreparedSource)
    var nextSourceRow: [Float]
    /// Next frame's text + early target codebook embedding sum, prepared on `prepQueue` while the
    /// later depformer chunks run on the Neural Engine.
    var nextTargetSum: [Float]
    var nextTargetRow: [Float]
    var preparedTargetFrame = -1
    var preparedTargetText = -1
    var preparedTargetTokens: [Int] = []
    private let text: MLMultiArray
    private(set) var frame = 0

    init(directory: URL, cfg: HibikiConfig, computeUnits: MLComputeUnits) throws {
        self.cfg = cfg
        let file = directory.modelFile
        let config = MLModelConfiguration()
        config.computeUnits = computeUnits
        trunks = try cfg.lmCoreMLTrunk.map {
            try MLModel(contentsOf: file("\($0).mlmodelc"), configuration: config)
        }
        let isDepformer = cfg.hasDepformer
        heads = isDepformer ? nil : try MLModel(contentsOf: file("lm-heads.mlmodelc"), configuration: config)
        depformers = isDepformer
            ? try cfg.lmCoreMLDepformer.map {
                try MLModel(contentsOf: file("\($0).mlmodelc"), configuration: config)
            } : []
        depformerTable = isDepformer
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
        let d = cfg.depformerDim
        if let depformerTable {
            guard depformerTable.count == (cfg.textCard + 1) * d * MemoryLayout<Float16>.size else {
                throw HibikiError.unsupported("lm-depformer-embeddings.bin of \(depformerTable.count) bytes")
            }
        }
        // A frame reads 33 rows of the mapped tables, and a row's first read waits on flash: read
        // each file through once while the model loads to warm the OS page cache.
        var buffer = [UInt8](repeating: 0, count: 8 << 20)
        for name in ["lm-embeddings.bin"] + (isDepformer ? ["lm-depformer-embeddings.bin"] : []) {
            let fd = open(try file(name).path, O_RDONLY)
            guard fd >= 0 else { throw HibikiError.unsupported("reading \(name): errno \(errno)") }
            defer { close(fd) }
            while buffer.withUnsafeMutableBytes({ read(fd, $0.baseAddress, $0.count) }) > 0 {}
        }
        let sampling = cfg.lmGenConfig
        if isDepformer, sampling.temp > 0, let baked = cfg.lmCoreMLDepformerTopK, baked != sampling.topK {
            throw HibikiError.unsupported("lm-depformer top_k \(baked) for lm_gen_config top_k \(sampling.topK)")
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
        if isDepformer, codebooks.reduce(0, +) != cfg.depQ {
            throw HibikiError.unsupported("lm-depformer chunks of \(codebooks) codebooks for dep_q \(cfg.depQ)")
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
        depformerEmb = try array([1, d], .float16)
        depformerNoise = try codebooks.map { rows in
            let noise = try array([rows, cfg.card], .float16)
            memset(noise.dataPointer, 0, noise.count * MemoryLayout<Float16>.size)
            return noise
        }
        gumbelLUT = isDepformer && sampling.temp > 0 ? NeuralLM.gumbelTable(temp: sampling.temp) : []
        textSampler = Sampler(temp: sampling.tempText, topK: sampling.topKText)
        audioSampler = Sampler(temp: sampling.temp, topK: sampling.topK)
        closeMask()
    }

    /// Empties the KV cache for a new session.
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

    /// Pre-sums the source audio embeddings, direction entry and RoPE tables for `nextFrame` on
    /// the driving thread while the current frame's depformer runs on the Neural Engine.
    func prepareNextSource(frame nextFrame: Int, source: [Int]) {
        prepareSourceInputs(frame: nextFrame, source: source, direction: cachedDirection)
    }

    /// Starts the step of a frame from the previous text token and the 32 delayed audio tokens;
    /// the closure it returns waits for the step's tokens.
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
        // Overlap depformer Gumbel noise generation with the trunk's Neural Engine work (~40 ms).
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
            copyRow(textToken, of: depformerTable!, width: cfg.depformerDim, into: depformerEmb)
            if overlapNoise { prepGroup.wait() }
            busy.host += lap()
            // While the depformer chunks run on the Neural Engine, pre-sum the next frame's text
            // and early target codebook rows into `nextTargetSum` on `prepQueue`.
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
            var features: [String: Any] = ["hidden": hidden, "emb": depformerEmb]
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
        precondition(audioTokens.count == cfg.depQ)
        busy.host += lap()
        frame += 1
        return LMStep(text: textToken, audio: audioTokens, busy: busy)
    }
}
