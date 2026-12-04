package com.huybik.speechlive

import org.json.JSONObject
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.sqrt
import kotlin.math.tanh

/**
 * One 80 ms frame on its way to the model: the microphone audio, or silence where the gate is
 * closed. [voiced] is true where the gate is open, [speech] where Silero heard speech in this frame.
 */
class GatedFrame(val pcm: FloatArray, val voiced: Boolean, val speech: Boolean)

/**
 * Speech Live's voice gate (and the Mac app's): Silero VAD scores the microphone, and frames with
 * no speech near them reach the model as silence. Frames leave [LOOKAHEAD] frames late, so the
 * start of a word is kept, and the gate stays open [HANG] frames (1.6 s) after speech, so pauses
 * inside a sentence stay as recorded. Silero hears the microphone through its own copy of the
 * level stage, which halved the quiet speech it missed on the iPhone; the model gets the raw frame.
 * Feed it 1920-sample frames at 24 kHz, in order, from one thread.
 */
class VoiceGate(weights: ByteArray) {
    private val vad = SileroVAD(weights)
    private var leveller = Leveller()
    private val held = ArrayDeque<Triple<Int, FloatArray, Boolean>>()
    private var count = 0
    private var lastSpeech = Int.MIN_VALUE / 2
    private var rest = FloatArray(0)

    /** Whether the newest frame had speech in it. */
    var speech = false
        private set

    fun reset() {
        vad.reset()
        leveller = Leveller()
        held.clear()
        count = 0
        lastSpeech = Int.MIN_VALUE / 2
        rest = FloatArray(0)
        speech = false
    }

    /** One microphone frame in; the frames ready for the model out. */
    operator fun invoke(pcm: FloatArray): List<GatedFrame> {
        // A frame with a non-finite sample is scored as it came; the engine reports it if it passes.
        speech = isSpeech(runCatching { leveller(pcm) }.getOrDefault(pcm))
        if (speech) lastSpeech = count
        held.addLast(Triple(count, pcm, speech))
        count++
        return release(LOOKAHEAD)
    }

    /** The frames still held, once the input ends. */
    fun flush(): List<GatedFrame> = release(0)

    private fun release(keep: Int): List<GatedFrame> {
        val out = ArrayList<GatedFrame>()
        while (held.size > keep) {
            val (index, pcm, speech) = held.removeFirst()
            val open = lastSpeech >= index - HANG
            out.add(GatedFrame(if (open) pcm else FloatArray(pcm.size), open, speech))
        }
        return out
    }

    /**
     * Silero scores 512-sample windows at 16 kHz: the frame is resampled by linear interpolation
     * and windows carry over between frames.
     */
    private fun isSpeech(pcm: FloatArray): Boolean {
        val n = pcm.size * 2 / 3
        val buf = rest.copyOf(rest.size + n)
        for (i in 0 until n) {
            val position = i * 1.5f
            val j = position.toInt()
            val frac = position - j
            buf[rest.size + i] = if (j + 1 < pcm.size) pcm[j] + (pcm[j + 1] - pcm[j]) * frac else pcm[j]
        }
        var best = 0f
        var start = 0
        while (buf.size - start >= SileroVAD.WINDOW) {
            best = max(best, vad(buf, start))
            start += SileroVAD.WINDOW
        }
        rest = buf.copyOfRange(start, buf.size)
        return best >= THRESHOLD
    }

    companion object {
        const val LOOKAHEAD = 2
        const val HANG = 20
        const val THRESHOLD = 0.5f
    }
}

/**
 * Silero VAD v6, 16 kHz, on the CPU: Speech Live's port of `silero_vad`'s tinygrad network, with
 * the weights of its JIT model (onevoice-ai-challenge's scripts/export_silero.py). Each call takes
 * 512 new samples and keeps the last 64 as context for the next, as the ONNX wrapper does.
 */
class SileroVAD(weights: ByteArray) {
    private class Conv(val weight: FloatArray, val bias: FloatArray, val inputs: Int, val outputs: Int, val stride: Int)

    private val basis: FloatArray  // [258, 256]: the STFT's real and imaginary filters
    private val convs: List<Conv>
    private val inputWeights: FloatArray  // [512, 128]
    private val hiddenWeights: FloatArray  // [512, 128]
    private val gateBias: FloatArray  // [512]
    private val outWeight: FloatArray  // [128]
    private val outBias: Float

    private var context = FloatArray(CONTEXT)
    private var h = FloatArray(HIDDEN)
    private var c = FloatArray(HIDDEN)

    init {
        val t = readSafetensors(weights)
        fun tensor(name: String) = t[name] ?: throw IllegalArgumentException("VAD weights miss $name")
        basis = tensor("stft_conv.weight")
        convs = listOf(Triple(129, 128, 1), Triple(128, 64, 2), Triple(64, 64, 2), Triple(64, 128, 1))
            .mapIndexed { i, (inputs, outputs, stride) ->
                Conv(tensor("conv${i + 1}.weight"), tensor("conv${i + 1}.bias"), inputs, outputs, stride)
            }
        inputWeights = tensor("lstm_cell.weight_ih")
        hiddenWeights = tensor("lstm_cell.weight_hh")
        val bih = tensor("lstm_cell.bias_ih")
        val bhh = tensor("lstm_cell.bias_hh")
        gateBias = FloatArray(bih.size) { bih[it] + bhh[it] }
        outWeight = tensor("final_conv.weight")
        outBias = tensor("final_conv.bias")[0]
    }

    fun reset() {
        context = FloatArray(CONTEXT)
        h = FloatArray(HIDDEN)
        c = FloatArray(HIDDEN)
    }

    /** The speech probability of samples[start until start + 512] at 16 kHz. */
    operator fun invoke(samples: FloatArray, start: Int): Float {
        // 576 samples, reflected 64 more at the end, cut into 4 frames of 256 every 128.
        val x = FloatArray(CONTEXT + WINDOW + 64)
        context.copyInto(x)
        samples.copyInto(x, CONTEXT, start, start + WINDOW)
        val length = CONTEXT + WINDOW
        x.copyInto(context, 0, length - CONTEXT, length)
        for (j in 0 until 64) x[length + j] = x[length - 2 - j]
        val frames = FloatArray(256 * 4)  // [256, 4]
        for (t in 0 until 4) for (k in 0 until 256) frames[k * 4 + t] = x[t * 128 + k]
        val spectrum = matmul(basis, frames, 258, 4, 256)
        var features = FloatArray(129 * 4) { i ->  // magnitudes [129, 4]
            val re = spectrum[i]
            val im = spectrum[129 * 4 + i]
            sqrt(re * re + im * im)
        }
        var steps = 4
        for (conv in convs) {
            val (y, s) = apply(conv, features, steps)
            features = y
            steps = s
        }
        // features is now [128] (one step).
        val gates = matmul(inputWeights, features, 512, 1, HIDDEN)
        val recurrent = matmul(hiddenWeights, h, 512, 1, HIDDEN)
        for (i in 0 until 512) gates[i] += recurrent[i] + gateBias[i]
        var out = outBias
        for (i in 0 until HIDDEN) {
            val input = sigmoid(gates[i])
            val forget = sigmoid(gates[HIDDEN + i])
            val cell = tanh(gates[2 * HIDDEN + i])
            val output = sigmoid(gates[3 * HIDDEN + i])
            c[i] = forget * c[i] + input * cell
            h[i] = output * tanh(c[i])
            out += outWeight[i] * max(h[i], 0f)
        }
        return sigmoid(out)
    }

    /** A kernel-3, padding-1 convolution with ReLU, as a matrix product over its unfolded input. */
    private fun apply(conv: Conv, x: FloatArray, steps: Int): Pair<FloatArray, Int> {
        val outSteps = (steps - 1) / conv.stride + 1
        val rows = conv.inputs * 3
        val columns = FloatArray(rows * outSteps)  // [in x 3, outSteps]
        for (ch in 0 until conv.inputs) for (k in 0 until 3) for (t in 0 until outSteps) {
            val source = t * conv.stride + k - 1
            if (source in 0 until steps) columns[(ch * 3 + k) * outSteps + t] = x[ch * steps + source]
        }
        val y = matmul(conv.weight, columns, conv.outputs, outSteps, rows)
        for (o in 0 until conv.outputs) for (t in 0 until outSteps) {
            y[o * outSteps + t] = max(y[o * outSteps + t] + conv.bias[o], 0f)
        }
        return y to outSteps
    }

    companion object {
        const val WINDOW = 512
        private const val CONTEXT = 64
        private const val HIDDEN = 128

        private fun sigmoid(x: Float) = 1f / (1f + exp(-x))

        /** C [m, n] = A [m, p] x B [p, n], row-major. */
        private fun matmul(a: FloatArray, b: FloatArray, m: Int, n: Int, p: Int): FloatArray {
            val c = FloatArray(m * n)
            for (i in 0 until m) for (k in 0 until p) {
                val av = a[i * p + k]
                if (av == 0f) continue
                for (j in 0 until n) c[i * n + j] += av * b[k * n + j]
            }
            return c
        }

        /** The float32 tensors of a safetensors file. */
        private fun readSafetensors(data: ByteArray): Map<String, FloatArray> {
            val buf = ByteBuffer.wrap(data).order(ByteOrder.LITTLE_ENDIAN)
            val headerSize = buf.getLong(0).toInt()
            val header = JSONObject(String(data, 8, headerSize, Charsets.UTF_8))
            val tensors = HashMap<String, FloatArray>()
            for (name in header.keys()) {
                if (name == "__metadata__") continue
                val entry = header.getJSONObject(name)
                require(entry.getString("dtype") == "F32") { "VAD tensor $name is not float32" }
                val offsets = entry.getJSONArray("data_offsets")
                val from = 8 + headerSize + offsets.getInt(0)
                val to = 8 + headerSize + offsets.getInt(1)
                val floats = FloatArray((to - from) / 4)
                ByteBuffer.wrap(data, from, to - from).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(floats)
                tensors[name] = floats
            }
            return tensors
        }
    }
}
