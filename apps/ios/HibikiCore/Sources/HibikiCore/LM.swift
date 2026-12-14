// Hibiki-Zero multistream LM: the main transformer over text + 32 audio codebooks, then a
// depformer that samples the 16 target codebooks of one frame. Follows the Python reference in
// inference/moshi-mlx/moshi_mlx/models/lm.py.

import Foundation
import MLX
import MLXNN
import MLXRandom

public enum HibikiError: Error, CustomStringConvertible {
    case unsupported(String)
    case missingFile(URL)
    case badTokenizer(String)
    case badAudio(String)

    public var description: String {
        switch self {
        case .unsupported(let what): "unsupported model config: \(what)"
        case .missingFile(let url): "missing \(url.path)"
        case .badTokenizer(let what): "bad tokenizer: \(what)"
        case .badAudio(let what): "bad audio: \(what)"
        }
    }
}

/// The subset of a Hibiki-Zero `config.json` this runtime reads, with the defaults of
/// `moshi_mlx.models.LmConfig.from_config_dict` for keys it treats as optional.
public struct HibikiConfig: Decodable {
    public let card: Int
    public let nQ: Int
    public let depQ: Int
    public let delays: [Int]
    public let dim: Int
    public let textCard: Int
    public let numHeads: Int
    public let numLayers: Int
    public let hiddenScale: Double
    public let context: Int
    public let maxPeriod: Double
    public let positionalEmbedding: String
    public let kvRepeat: Int
    public let depformerDim: Int
    public let depformerNumHeads: Int
    public let depformerNumLayers: Int
    public let depformerDimFeedforward: Int?
    public let depformerPosEmb: String
    public let depformerWeightsPerStepSchedule: [Int]?
    /// Python: `depformer_output_layer_norm`, else whether `depformer_norm` is present.
    public let depformerOutputNorm: Bool
    /// The MLX weights file; nil in a directory whose LM is Core ML (`lmCoreML`).
    public let moshiName: String?
    public let mimiName: String?
    public let tokenizerName: String
    /// How quantized weights are quantized; nil for bf16 weights.
    public let quantization: Quantization?
    public let lmGenConfig: LmGenConfig
    /// "parallel" for the parallel-heads student, whose 16 codebooks come from linear heads in
    /// the depformer's place; "depformer_parallel" for a depformer whose last slice emits the
    /// last `parallelCodebooks` at once; nil for a depformer model.
    public let audioHeads: String?
    /// How many codebooks a depformer_parallel model's last slice emits at once.
    public let parallelCodebooks: Int?
    /// Whether `export_lm_coreml.py` wrote this directory (`lm_coreml`): the LM is the Core ML
    /// models beside this file (`NeuralLM`).
    public let lmCoreML: Bool
    /// Top-k baked into a fused `lm-depformer.mlmodelc` model (nil for full-vocab or per-slice).
    public let lmCoreMLDepformerTopK: Int?
    /// The Core ML trunk's models in order (`lm_coreml.trunk`, without `.mlmodelc`): the main
    /// transformer in chunks of layers, the last with the text head. One, `lm-trunk`, where the
    /// export recorded none.
    public let lmCoreMLTrunk: [String]
    /// The fused depformer's Core ML models in order (`lm_coreml.depformer`): chunks of its
    /// slices, each handing the next its keys, values and input embedding; nil where the export
    /// recorded none (`lm-depformer.mlmodelc`, or legacy per-slice models).
    public let lmCoreMLDepformer: [String]?
    /// The direction table's entries in order, as "vi-en": the rows of a Core ML LM's
    /// `lm-direction.bin` (`lm_coreml.direction`) or of an MLX LM's `direction.weight` (the
    /// `conditioners` table's `possible_values`), one of which the LM adds to every frame's input.
    /// Empty for a model without the table, which takes the direction from the speech.
    public let directions: [String]
    // Read only to refuse models this runtime would run wrongly.
    let gating: String?
    let norm: String?
    let depformerMultiLinear: Bool?
    let depformerWeightsPerStep: Bool?
    let demuxSecondStream: Bool
    let crossAttention: Bool
    let layerScale: Double?
    /// The `conditioners` by name, and those the fuser sums into the input.
    private let conditioners: [String: Conditioner]
    private let summed: [String]

    enum CodingKeys: String, CodingKey {
        case card, dim, context, norm, gating, delays, conditioners
        case nQ = "n_q"
        case depQ = "dep_q"
        case textCard = "text_card"
        case numHeads = "num_heads"
        case numLayers = "num_layers"
        case hiddenScale = "hidden_scale"
        case maxPeriod = "max_period"
        case positionalEmbedding = "positional_embedding"
        case kvRepeat = "kv_repeat"
        case depformerDim = "depformer_dim"
        case depformerNumHeads = "depformer_num_heads"
        case depformerNumLayers = "depformer_num_layers"
        case depformerDimFeedforward = "depformer_dim_feedforward"
        case depformerPosEmb = "depformer_pos_emb"
        case depformerMultiLinear = "depformer_multi_linear"
        case depformerWeightsPerStep = "depformer_weights_per_step"
        case depformerWeightsPerStepSchedule = "depformer_weights_per_step_schedule"
        case depformerNorm = "depformer_norm"
        case depformerOutputLayerNorm = "depformer_output_layer_norm"
        case demuxSecondStream = "demux_second_stream"
        case crossAttention = "cross_attention"
        case layerScale = "layer_scale"
        case moshiName = "moshi_name"
        case mimiName = "mimi_name"
        case tokenizerName = "tokenizer_name"
        case quantization, fuser
        case lmGenConfig = "lm_gen_config"
        case audioHeads = "audio_heads"
        case parallelCodebooks = "parallel_codebooks"
        case lmCoreML = "lm_coreml"
    }

    /// A conditioner of `conditioners`: only the direction table, moshi's `lut`, is read.
    private struct Conditioner: Decodable {
        struct Table: Decodable {
            let tokenizer: String?
            let possibleValues: [String]?
            enum CodingKeys: String, CodingKey {
                case tokenizer
                case possibleValues = "possible_values"
            }
        }
        let lut: Table?
    }

    private struct Fuser: Decodable {
        let sum: [String]?
    }

    private struct LMCoreMLRecord: Decodable {
        let depformerTopK: Int?
        let trunk: [String]?
        let depformer: [String]?
        let direction: [String]?
        enum CodingKeys: String, CodingKey {
            case depformerTopK = "depformer_top_k"
            case trunk, depformer, direction
        }
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        card = try c.decode(Int.self, forKey: .card)
        nQ = try c.decode(Int.self, forKey: .nQ)
        depQ = try c.decode(Int.self, forKey: .depQ)
        delays = try c.decode([Int].self, forKey: .delays)
        dim = try c.decode(Int.self, forKey: .dim)
        textCard = try c.decode(Int.self, forKey: .textCard)
        numHeads = try c.decode(Int.self, forKey: .numHeads)
        numLayers = try c.decode(Int.self, forKey: .numLayers)
        hiddenScale = try c.decodeIfPresent(Double.self, forKey: .hiddenScale) ?? 4
        context = try c.decode(Int.self, forKey: .context)
        maxPeriod = try c.decode(Double.self, forKey: .maxPeriod)
        positionalEmbedding = try c.decode(String.self, forKey: .positionalEmbedding)
        kvRepeat = try c.decodeIfPresent(Int.self, forKey: .kvRepeat) ?? 1
        depformerDim = try c.decode(Int.self, forKey: .depformerDim)
        depformerNumHeads = try c.decode(Int.self, forKey: .depformerNumHeads)
        depformerNumLayers = try c.decode(Int.self, forKey: .depformerNumLayers)
        // Python: `depformer_dim_feedforward or scaled`, so 0 means unset too.
        depformerDimFeedforward = try c.decodeIfPresent(
            Int.self, forKey: .depformerDimFeedforward
        ).flatMap { $0 > 0 ? $0 : nil }
        depformerPosEmb = try c.decode(String.self, forKey: .depformerPosEmb)
        depformerWeightsPerStepSchedule = try c.decodeIfPresent(
            [Int].self, forKey: .depformerWeightsPerStepSchedule)
        depformerOutputNorm =
            try c.decodeIfPresent(Bool.self, forKey: .depformerOutputLayerNorm)
            ?? c.contains(.depformerNorm)
        moshiName = try c.decodeIfPresent(String.self, forKey: .moshiName)
        mimiName = try c.decodeIfPresent(String.self, forKey: .mimiName)
        tokenizerName = try c.decode(String.self, forKey: .tokenizerName)
        quantization = try c.decodeIfPresent(Quantization.self, forKey: .quantization)
        lmGenConfig = try c.decode(LmGenConfig.self, forKey: .lmGenConfig)
        audioHeads = try c.decodeIfPresent(String.self, forKey: .audioHeads)
        parallelCodebooks = try c.decodeIfPresent(Int.self, forKey: .parallelCodebooks)
        lmCoreML = c.contains(.lmCoreML)
        let record = try c.decodeIfPresent(LMCoreMLRecord.self, forKey: .lmCoreML)
        lmCoreMLDepformerTopK = record?.depformerTopK
        lmCoreMLTrunk = record?.trunk ?? ["lm-trunk"]
        lmCoreMLDepformer = record?.depformer
        conditioners = try c.decodeIfPresent([String: Conditioner].self, forKey: .conditioners) ?? [:]
        summed = try c.decodeIfPresent(Fuser.self, forKey: .fuser)?.sum ?? []
        directions = record?.direction ?? conditioners["direction"]?.lut?.possibleValues ?? []
        gating = try c.decodeIfPresent(String.self, forKey: .gating)
        norm = try c.decodeIfPresent(String.self, forKey: .norm)
        depformerMultiLinear = try c.decodeIfPresent(Bool.self, forKey: .depformerMultiLinear)
        depformerWeightsPerStep = try c.decodeIfPresent(Bool.self, forKey: .depformerWeightsPerStep)
        demuxSecondStream = try c.decodeIfPresent(Bool.self, forKey: .demuxSecondStream) ?? false
        crossAttention = try c.decodeIfPresent(Bool.self, forKey: .crossAttention) ?? false
        layerScale = try c.decodeIfPresent(Double.self, forKey: .layerScale)
    }

    /// A model directory's `config.json`, checked by `validate`.
    static func load(directory: URL) throws -> HibikiConfig {
        let url = directory.appending(path: "config.json")
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw HibikiError.missingFile(url)  // stage the model with convert_mlx.py
        }
        let cfg = try JSONDecoder().decode(HibikiConfig.self, from: Data(contentsOf: url))
        try cfg.validate()
        return cfg
    }

    /// Fails on any setting this runtime does not implement, instead of running a wrong model.
    func validate() throws {
        if let audioHeads, !["parallel", "depformer_parallel"].contains(audioHeads) {
            throw HibikiError.unsupported("audio_heads \(audioHeads)")
        }
        // The MLX LM has a plain depformer only; the other audio heads run as Core ML
        // (export_lm_coreml.py), which also runs a plain depformer (the 3B).
        if let audioHeads, !lmCoreML {
            throw HibikiError.unsupported("\(audioHeads) audio heads in MLX: export the LM with export_lm_coreml.py")
        }
        if lmCoreMLTrunk.isEmpty { throw HibikiError.unsupported("lm_coreml.trunk empty") }
        if audioHeads == "depformer_parallel" {
            guard let parallelCodebooks, parallelCodebooks >= 1, parallelCodebooks <= depQ else {
                throw HibikiError.unsupported("parallel_codebooks \(parallelCodebooks.map(String.init) ?? "missing")")
            }
            if !depformerOutputNorm { throw HibikiError.unsupported("a depformer without its output norm") }
        }
        if let gating, gating != "silu" { throw HibikiError.unsupported("gating \(gating)") }
        if let norm, !norm.hasPrefix("rms_norm") { throw HibikiError.unsupported("norm \(norm)") }
        if !["rope", "rope_concat"].contains(positionalEmbedding) {
            throw HibikiError.unsupported("positional_embedding \(positionalEmbedding)")
        }
        if depformerPosEmb != "none" {
            throw HibikiError.unsupported("depformer_pos_emb \(depformerPosEmb)")
        }
        if depformerMultiLinear == false || depformerWeightsPerStep == false {
            throw HibikiError.unsupported("a depformer without per-step weights")
        }
        if demuxSecondStream { throw HibikiError.unsupported("demux_second_stream") }
        if crossAttention { throw HibikiError.unsupported("cross_attention") }
        if layerScale != nil { throw HibikiError.unsupported("layer_scale") }
        // Of moshi's conditioning, only the direction table, summed into every frame's input.
        if !conditioners.isEmpty || !summed.isEmpty {
            guard Set(conditioners.keys) == ["direction"], summed == ["direction"],
                conditioners["direction"]?.lut?.tokenizer == "noop", !directions.isEmpty
            else {
                throw HibikiError.unsupported("conditioners \(conditioners.keys.sorted()) summed as \(summed)")
            }
        }
        if delays.count != nQ + 1 { throw HibikiError.unsupported("\(delays.count) delays") }
        if let schedule = depformerWeightsPerStepSchedule, schedule.count != depQ {
            throw HibikiError.unsupported("a weights-per-step schedule of \(schedule.count)")
        }
        if audioHeads == "depformer_parallel",
            depformerSchedule != (0..<depQ).map({ min($0, depformerSlices - 1) })
        {
            throw HibikiError.unsupported("depformer_parallel slices other than one a codebook, the last one the last codebooks'")
        }
    }

    var audioDelays: [Int] { Array(delays.dropFirst()) }  // delays[0] is the text stream's
    var audioPaddingToken: Int { card }  // audio vocabulary is card + 1
    var textInitToken: Int { textCard }  // text input vocabulary is text_card + 1
    /// The depformer's sequential steps a frame: one a codebook, except that a depformer_parallel
    /// model's last emits its last `parallelCodebooks` together.
    var depformerSlices: Int {
        audioHeads == "depformer_parallel" ? depQ - parallelCodebooks! + 1 : depQ
    }
    /// Which depformer weight set each codebook uses (moshi's schedule; none is one a codebook).
    var depformerSchedule: [Int] { depformerWeightsPerStepSchedule ?? Array(0..<depQ) }

    var transformer: TransformerConfig {
        TransformerConfig(
            dModel: dim, numHeads: numHeads, numLayers: numLayers, biasFF: false, biasAttn: false, layerScale: nil,
            positionalEmbedding: positionalEmbedding == "rope_concat" ? .ropeConcat : .rope,
            gating: true, norm: .rmsNorm, context: context, maxPeriod: Float(maxPeriod),
            kvRepeat: kvRepeat,
            dimFeedForward: Int((hiddenScale * Double(dim)).rounded()))
    }

    var depformer: TransformerConfig {
        TransformerConfig(
            dModel: depformerDim, numHeads: depformerNumHeads, numLayers: depformerNumLayers,
            biasFF: false, biasAttn: false, layerScale: nil, positionalEmbedding: .none,
            gating: true, norm: .rmsNorm, context: depQ, maxPeriod: 8, kvRepeat: 1,
            dimFeedForward: depformerDimFeedforward
                ?? Int((hiddenScale * Double(depformerDim)).rounded()))
    }
}

/// `quantization` of a model's `config.json` (`convert_mlx.py --bits` writes it): the group size
/// and bits of every Linear and Embedding, and an entry of its own for each layer quantized
/// otherwise, by its module path in the checkpoint.
public struct Quantization: Decodable {
    public struct Spec: Decodable {
        public let groupSize: Int
        public let bits: Int

        enum CodingKeys: String, CodingKey {
            case groupSize = "group_size"
            case bits
        }
    }

    private struct Key: CodingKey {
        let stringValue: String
        var intValue: Int? { nil }
        init(stringValue: String) { self.stringValue = stringValue }
        init?(intValue: Int) { nil }
    }

    public let base: Spec
    public let layers: [String: Spec]

    public init(from decoder: Decoder) throws {
        base = try Spec(from: decoder)
        let c = try decoder.container(keyedBy: Key.self)
        var layers: [String: Spec] = [:]
        for key in c.allKeys where !["group_size", "bits"].contains(key.stringValue) {
            layers[key.stringValue] = try c.decode(Spec.self, forKey: key)
        }
        self.layers = layers
    }

    func spec(_ path: String) -> Spec { layers[path] ?? base }
}

/// `lm_gen_config` of a model's `config.json`: how its text and audio tokens are sampled, as
/// training's evaluation and upstream's own inference sample them.
public struct LmGenConfig: Decodable {
    public let temp: Float
    public let tempText: Float
    public let topK: Int
    public let topKText: Int

    enum CodingKeys: String, CodingKey {
        case temp
        case tempText = "temp_text"
        case topK = "top_k"
        case topKText = "top_k_text"
    }
}

/// One depformer weight set: the input projection from the main transformer and the
/// transformer itself. With a weights-per-step schedule several codebook steps share one.
final class DepformerCore: Module {
    @ModuleInfo(key: "linear_in") var linearIn: Linear
    @ModuleInfo(key: "transformer") var transformer: Transformer

    init(mainDim: Int, cfg: TransformerConfig) {
        _linearIn.wrappedValue = Linear(mainDim, cfg.dModel, bias: false)
        _transformer.wrappedValue = Transformer(cfg)
    }
}

/// The per-codebook parts of a depformer step: input embedding, output norm and head.
final class DepformerSlice: Module {
    @ModuleInfo(key: "emb") var emb: Embedding
    @ModuleInfo(key: "norm") var norm: LayerNorm?
    @ModuleInfo(key: "linear_out") var linearOut: Linear

    init(inVocab: Int, outVocab: Int, dim: Int, outputNorm: Bool) {
        _emb.wrappedValue = Embedding(embeddingCount: inVocab, dimensions: dim)
        _norm.wrappedValue = outputNorm ? LayerNorm(dimensions: dim, eps: 1e-5) : nil
        _linearOut.wrappedValue = Linear(dim, outVocab, bias: false)
    }
}

final class Depformer: Module {
    let schedule: [Int]
    private let steps: [@Sendable ([MLXArray]) -> [MLXArray]]
    @ModuleInfo(key: "cores") var cores: [DepformerCore]
    @ModuleInfo(key: "slices") var slices: [DepformerSlice]

    init(_ cfg: HibikiConfig) {
        let dcfg = cfg.depformer
        let schedule = cfg.depformerSchedule
        let cores = (0...(schedule.max() ?? 0)).map { _ in
            DepformerCore(mainDim: cfg.dim, cfg: dcfg)
        }
        let slices = (0..<cfg.depQ).map { idx in
            DepformerSlice(
                inVocab: idx == 0 ? cfg.textCard + 1 : cfg.card + 1, outVocab: cfg.card,
                dim: dcfg.dModel, outputNorm: cfg.depformerOutputNorm)
        }
        self.schedule = schedule
        steps = slices.enumerated().map { idx, slice in
            compileDepformerStep(core: cores[schedule[idx]], slice: slice)
        }
        _cores.wrappedValue = cores
        _slices.wrappedValue = slices
    }

    /// Samples one token per target codebook, each step conditioned on the previous one.
    func sample(_ mainOut: MLXArray, textToken: MLXArray, sampler: Sampler) -> MLXArray {
        var last = textToken
        var kv: [MLXArray] = []
        var tokens: [MLXArray] = []
        for step in steps {
            let out = step([mainOut, last] + kv)
            kv = Array(out.dropFirst())
            last = sampler(out[0]).reshaped(1, 1)
            tokens.append(last)
        }
        return concatenated(tokens, axis: 1)  // [1, depQ]
    }

    /// Maps checkpoint keys (one full copy per codebook step) onto the shared cores and drops
    /// the duplicate copies.
    func remap(_ key: String) -> String? {
        let prefix = "depformer.slices."
        guard key.hasPrefix(prefix) else { return key }
        let rest = key.dropFirst(prefix.count)
        guard let dot = rest.firstIndex(of: "."), let idx = Int(rest[..<dot]) else { return key }
        let field = rest[rest.index(after: dot)...]
        guard field.hasPrefix("linear_in.") || field.hasPrefix("transformer.") else { return key }
        let core = schedule[idx]
        if schedule.firstIndex(of: core) != idx { return nil }
        return "depformer.cores.\(core).\(field)"
    }

    /// The checkpoint's path of a module under `depformer`: a core's modules are saved under
    /// the first slice that uses it, as `remap` reads them.
    func checkpointPath(_ path: String) -> String {
        let prefix = "depformer.cores."
        guard path.hasPrefix(prefix) else { return path }
        let rest = path.dropFirst(prefix.count)
        guard let dot = rest.firstIndex(of: "."), let core = Int(rest[..<dot]),
            let idx = schedule.firstIndex(of: core)
        else { return path }
        return "depformer.slices.\(idx)\(rest[dot...])"
    }
}

/// The direction table as the model adds it to every frame's input: `weight` [entries, dim],
/// each entry moshi's `lut` conditioner's `output_proj(embed[i])`, as `convert_mlx.py` stages it.
/// In bf16 and never quantized: it is no Linear or Embedding.
final class DirectionTable: Module {
    @ParameterInfo(key: "weight") var weight: MLXArray

    init(entries: Int, dim: Int) {
        _weight.wrappedValue = MLXArray.zeros([entries, dim])
    }
}

final class HibikiLM: Module, FrameLM {
    let cfg: HibikiConfig
    private let textSampler: Sampler
    private let audioSampler: Sampler
    private let decoder: DecodeTransformer
    @ModuleInfo(key: "transformer") var transformer: Transformer
    @ModuleInfo(key: "depformer") var depformer: Depformer
    @ModuleInfo(key: "text_emb") var textEmb: Embedding
    @ModuleInfo(key: "out_norm") var outNorm: RMSNorm
    @ModuleInfo(key: "text_linear") var textLinear: Linear
    @ModuleInfo(key: "audio_embs") var audioEmbs: [Embedding]
    @ModuleInfo(key: "direction") var direction: DirectionTable?

    /// The direction table's entry every frame adds (the first until set).
    var directionIndex: Int? {
        didSet {
            precondition(
                directionIndex.map(cfg.directions.indices.contains) ?? cfg.directions.isEmpty,
                "direction \(String(describing: directionIndex)) of \(cfg.directions)")
        }
    }

    init(_ cfg: HibikiConfig) {
        self.cfg = cfg
        let tcfg = cfg.transformer
        _transformer.wrappedValue = Transformer(tcfg)
        _depformer.wrappedValue = Depformer(cfg)
        _textEmb.wrappedValue = Embedding(embeddingCount: cfg.textCard + 1, dimensions: cfg.dim)
        _outNorm.wrappedValue = RMSNorm(dimensions: cfg.dim, eps: 1e-8)
        _textLinear.wrappedValue = Linear(cfg.dim, cfg.textCard, bias: false)
        _audioEmbs.wrappedValue = (0..<cfg.nQ).map { _ in
            Embedding(embeddingCount: cfg.card + 1, dimensions: cfg.dim)
        }
        _direction.wrappedValue = cfg.directions.isEmpty ? nil : DirectionTable(entries: cfg.directions.count, dim: cfg.dim)
        directionIndex = cfg.directions.isEmpty ? nil : 0
        decoder = DecodeTransformer(_transformer.wrappedValue)
        let sampling = cfg.lmGenConfig
        textSampler = Sampler(temp: sampling.tempText, topK: sampling.topKText)
        audioSampler = Sampler(temp: sampling.temp, topK: sampling.topK)
    }

    /// Loads the weights `cfg` names (`moshi_name`) from a staged model directory, quantized as
    /// its `quantization` says (bf16 without one), strictly.
    static func load(directory: URL, cfg: HibikiConfig) throws -> HibikiLM {
        guard let name = cfg.moshiName else {
            throw HibikiError.unsupported("no moshi_name: stage the model with convert_mlx.py")
        }
        let url = directory.appending(path: name)
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw HibikiError.missingFile(url)
        }
        let model = HibikiLM(cfg)
        if let quantization = cfg.quantization {
            // Every Linear and Embedding, as pipeline.py `quantize`; the record's paths are the
            // checkpoint's, which name a depformer core by the first slice using it.
            quantize(model: model) { path, module in
                guard module is Quantizable else { return nil }
                let spec = quantization.spec(model.depformer.checkpointPath(path))
                return (spec.groupSize, spec.bits, .affine)
            }
        }
        var weights: [String: MLXArray] = [:]
        for (key, value) in try loadArrays(url: url) {
            if let key = model.depformer.remap(key) { weights[key] = value }
        }
        try model.update(parameters: ModuleParameters.unflattened(weights), verify: [.all])
        eval(model)
        return model
    }

    func reset() {
        decoder.reset()
    }

    func seed(_ value: UInt64) {
        MLXRandom.seed(value)
    }

    /// Builds the step and starts it on the GPU; the closure waits for its tokens.
    func start(text: Int, audio: [Int]) -> () throws -> LMStep {
        let (text, audio) = step(text: text, audio: audio)
        asyncEval(text, audio)
        return { LMStep(text: Int(text.item(Int32.self)), audio: audio.asArray(Int32.self).map(Int.init)) }
    }

    /// One frame: the main transformer over the previous text token, the 32 delayed audio
    /// tokens and the direction's entry, then the text token and the 16 target codebooks,
    /// sampled as `lm_gen_config` says.
    private func step(text: Int, audio: [Int]) -> (text: MLXArray, audio: MLXArray) {
        var xs = textEmb(MLXArray([Int32(text)]).reshaped(1, 1))
        for (token, emb) in zip(audio, audioEmbs) {
            xs = xs + emb(MLXArray([Int32(token)]).reshaped(1, 1))
        }
        if let direction, let directionIndex {
            xs = xs + direction.weight[directionIndex]
        }
        let mainOut = outNorm(decoder(xs))
        let textToken = textSampler(textLinear(mainOut[0..., -1, 0...])).reshaped(1, 1)
        let audioTokens = depformer.sample(mainOut, textToken: textToken, sampler: audioSampler)
        return (textToken, audioTokens)
    }
}
