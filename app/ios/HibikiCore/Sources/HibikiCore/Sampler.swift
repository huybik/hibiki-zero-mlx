import Foundation
import MLX
import MLXRandom

/// Top-k sampling at a temperature, as `moshi_mlx.utils.sampling.Sampler(top_k:, temp:)`.
/// A temperature of 0 takes the argmax.
public struct Sampler {
    public let temp: Float
    public let topK: Int

    public init(temp: Float, topK: Int) {
        precondition(temp == 0 || topK > 0, "sampling needs a top-k")
        self.temp = temp
        self.topK = topK
    }

    /// Logits `[1, V]` to one int32 token `[1]`.
    func callAsFunction(_ logits: MLXArray) -> MLXArray {
        if temp == 0 {
            return argMax(logits, axis: -1).asType(.int32)
        }
        var scaled = logits * (1 / temp)
        if topK < logits.dim(-1) {
            let dropped = argPartition(-scaled, kth: topK - 1, axis: -1)[0..., topK...]
            scaled = putAlong(
                scaled, dropped, values: MLXArray(-Float.infinity).asType(scaled.dtype), axis: -1)
        }
        return categorical(scaled, axis: -1).asType(.int32)
    }
}

extension Sampler {
    /// The same sampling on the CPU, for logits already in host memory (the Core ML LM's):
    /// exactly the `topK` largest at the temperature (of logits tied with the k-th, the first),
    /// the rest dropped.
    func callAsFunction(_ logits: [Float], using rng: inout some RandomNumberGenerator) -> Int {
        let n = logits.count
        if temp == 0 {
            var best = 0
            for i in 1..<n where logits[i] > logits[best] { best = i }
            return best
        }
        if topK >= n {
            var best = 0
            for i in 1..<n where logits[i] > logits[best] { best = i }
            let top = logits[best]
            var weights = [Float](repeating: 0, count: n)
            var total: Float = 0
            for i in 0..<n {
                let w = Foundation.exp((logits[i] - top) / temp)
                weights[i] = w
                total += w
            }
            var u = Float.random(in: 0..<1, using: &rng) * total
            for i in 0..<n {
                u -= weights[i]
                if u < 0 { return i }
            }
            return best
        }
        // Single-pass top-k selection with a k-element min-heap: root is the smallest value
        // (and on ties, the largest index), so ties keep the earliest indices, matching a full
        // scan without copying all logits.
        let k = topK
        var heap = [(value: Float, index: Int)]()
        heap.reserveCapacity(k)
        for i in 0..<k { heap.append((logits[i], i)) }
        @inline(__always)
        func isWorse(_ a: (value: Float, index: Int), _ b: (value: Float, index: Int)) -> Bool {
            if a.value != b.value {
                if a.value.isNaN { return !b.value.isNaN }
                if b.value.isNaN { return false }
                return a.value < b.value
            }
            return a.index > b.index
        }
        @inline(__always)
        func siftDown(_ start: Int) {
            var idx = start
            while true {
                let left = 2 * idx + 1
                if left >= k { break }
                var smallest = left
                let right = left + 1
                if right < k && isWorse(heap[right], heap[left]) { smallest = right }
                if !isWorse(heap[smallest], heap[idx]) { break }
                heap.swapAt(idx, smallest)
                idx = smallest
            }
        }
        for i in stride(from: k / 2 - 1, through: 0, by: -1) { siftDown(i) }
        logits.withUnsafeBufferPointer { buf in
            let ptr = buf.baseAddress!
            for i in k..<n {
                let v = ptr[i]
                if v > heap[0].value || (heap[0].value.isNaN && !v.isNaN) {
                    heap[0] = (v, i)
                    siftDown(0)
                }
            }
        }
        // Restore ascending index order so weight summation and sampling match an ordered scan.
        heap.sort { $0.index < $1.index }
        var best = heap[0].index
        var top = heap[0].value
        for item in heap where item.value > top {
            top = item.value
            best = item.index
        }
        var weights = [Float](repeating: 0, count: k)
        var total: Float = 0
        for j in 0..<k {
            let w = Foundation.exp((heap[j].value - top) / temp)
            weights[j] = w
            total += w
        }
        var u = Float.random(in: 0..<1, using: &rng) * total
        for j in 0..<k {
            u -= weights[j]
            if u < 0 { return heap[j].index }
        }
        return best  // rounding left u at or above zero
    }
}

/// SplitMix64: a small seedable generator for the CPU sampling.
struct SplitMix64: RandomNumberGenerator {
    private var state: UInt64

    init(seed: UInt64) { state = seed }

    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
}
