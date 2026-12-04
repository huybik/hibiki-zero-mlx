package com.huybik.speechlive

import android.content.Context
import android.media.AudioFormat
import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import android.net.Uri
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.roundToInt
import kotlin.math.sin

object Audio {
    const val RATE = 24_000
    /** Samples in one 80 ms frame, the model's step. */
    const val FRAME = 1920
}

/**
 * The input level stage, as the iPhone app runs it (Swift's Audio.Leveller): quiet speech raised
 * toward a -20 dBFS peak, frame by frame, by at most 30 dB and never so far that the room's noise
 * floor passes -40 dBFS. Mimi codes quiet speech worse, so the model translated it worse; a louder
 * stage cost English to Vietnamese on the phone. One per stream, fed frames in order.
 */
class Leveller {
    private var envelope = 0.0
    private var noiseFloor = Double.POSITIVE_INFINITY  // the first frame not digitally silent sets it

    operator fun invoke(pcm: FloatArray): FloatArray {
        val out = pcm.copyOf()
        var start = 0
        while (start < pcm.size) {
            val end = min(start + Audio.FRAME, pcm.size)
            var peak = 0f
            for (i in start until end) {
                require(pcm[i].isFinite()) { "non-finite sample in this call's samples $start-$end" }
                peak = max(peak, abs(pcm[i]))
            }
            envelope = max(peak.toDouble(), envelope * RELEASE)
            if (peak >= SILENCE) noiseFloor = max(NOISE_CEILING / MAX_GAIN, min(peak.toDouble(), noiseFloor * RISE))
            var gain = NOISE_CEILING / noiseFloor
            if (envelope > 0) gain = min(gain, TARGET_PEAK / envelope)
            if (gain > 1) {
                val scale = gain.toFloat()
                for (i in start until end) out[i] = pcm[i] * scale
            }
            start = end
        }
        return out
    }

    private companion object {
        val TARGET_PEAK = 10.0.pow(-20.0 / 20)
        val MAX_GAIN = 10.0.pow(30.0 / 20)
        val NOISE_CEILING = 10.0.pow(-40.0 / 20)
        val RELEASE = 10.0.pow(-6.0 / 20 / 12.5)  // per frame: the envelope falls 6 dB a second
        val RISE = 10.0.pow(1.5 / 20 / 12.5)  // per frame: the floor rises 1.5 dB a second
        const val SILENCE = 1f / 32_768  // one 16-bit step
    }
}

/**
 * The Mac app's input filter: a 127-tap low-pass at 7.6 kHz on the model input. With sound above
 * 8 kHz (phone microphones record it) the two-way model takes the wrong direction and answers
 * Vietnamese in Vietnamese. One per stream, fed frames in order.
 */
class LowPass {
    private val tail = FloatArray(TAPS.size - 1)

    operator fun invoke(pcm: FloatArray): FloatArray {
        val input = tail + pcm
        val out = FloatArray(pcm.size)
        for (n in pcm.indices) {
            var s = 0f
            for (k in TAPS.indices) s += input[n + k] * TAPS[k]
            out[n] = s
        }
        input.copyInto(tail, 0, input.size - tail.size)
        return out
    }

    private companion object {
        val TAPS: FloatArray = run {
            val cutoff = 2 * 7600.0 / Audio.RATE
            FloatArray(127) { i ->
                val x = (i - 63) * cutoff
                val sinc = if (x == 0.0) 1.0 else sin(PI * x) / (PI * x)
                val hamming = 0.54 - 0.46 * cos(2 * PI * i / 126)
                (sinc * cutoff * hamming).toFloat()
            }
        }
    }
}

/**
 * A 24 kHz mono 16-bit WAV file written as samples arrive (clipped to [-1, 1]). The header's sizes
 * are rewritten after every append, so the file stays valid if the app dies mid-session.
 */
class WavWriter(file: File) {
    private val raf = RandomAccessFile(file, "rw")
    var samples = 0L
        private set

    init {
        raf.setLength(0)
        raf.write(header(0))
    }

    fun append(pcm: FloatArray) {
        if (pcm.isEmpty()) return
        val b = ByteBuffer.allocate(pcm.size * 2).order(ByteOrder.LITTLE_ENDIAN)
        for (v in pcm) b.putShort((v.coerceIn(-1f, 1f) * 32767f).roundToInt().toShort())
        raf.seek(44 + samples * 2)
        raf.write(b.array())
        samples += pcm.size
        raf.seek(0)
        raf.write(header(samples * 2))
    }

    fun close() = raf.close()

    private fun header(dataBytes: Long): ByteArray {
        val h = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN)
        h.put("RIFF".toByteArray()).putInt((36 + dataBytes).toInt()).put("WAVEfmt ".toByteArray()).putInt(16)
            .putShort(1).putShort(1).putInt(Audio.RATE).putInt(Audio.RATE * 2).putShort(2).putShort(16)
            .put("data".toByteArray()).putInt(dataBytes.toInt())
        return h.array()
    }
}

/** An audio file (any format Android decodes) as 24 kHz mono samples. */
fun decodeAudio(context: Context, uri: Uri): FloatArray {
    val extractor = MediaExtractor()
    extractor.setDataSource(context, uri, null)
    return decodeAudio(extractor)
}

fun decodeAudio(path: String): FloatArray {
    val extractor = MediaExtractor()
    extractor.setDataSource(path)
    return decodeAudio(extractor)
}

private fun decodeAudio(ex: MediaExtractor): FloatArray {
    try {
        val track = (0 until ex.trackCount).firstOrNull {
            ex.getTrackFormat(it).getString(MediaFormat.KEY_MIME)!!.startsWith("audio/")
        } ?: throw IllegalArgumentException("no audio in this file")
        ex.selectTrack(track)
        var format = ex.getTrackFormat(track)
        val mime = format.getString(MediaFormat.KEY_MIME)!!
        val bytes = ByteArrayOutputStream()
        if (mime == "audio/raw") {  // WAV: the samples are already PCM
            val buf = ByteBuffer.allocate(1 shl 20)
            while (true) {
                val n = ex.readSampleData(buf, 0)
                if (n < 0) break
                bytes.write(buf.array(), 0, n)
                ex.advance()
            }
        } else {
            val codec = MediaCodec.createDecoderByType(mime)
            try {
                codec.configure(format, null, null, 0)
                codec.start()
                val info = MediaCodec.BufferInfo()
                var inDone = false
                var outDone = false
                while (!outDone) {
                    if (!inDone) {
                        val i = codec.dequeueInputBuffer(10_000)
                        if (i >= 0) {
                            val n = ex.readSampleData(codec.getInputBuffer(i)!!, 0)
                            inDone = n < 0
                            codec.queueInputBuffer(
                                i, 0, max(n, 0), if (inDone) 0 else ex.sampleTime,
                                if (inDone) MediaCodec.BUFFER_FLAG_END_OF_STREAM else 0,
                            )
                            ex.advance()
                        }
                    }
                    val o = codec.dequeueOutputBuffer(info, 10_000)
                    if (o == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                        format = codec.outputFormat
                    } else if (o >= 0) {
                        val chunk = ByteArray(info.size)
                        val b = codec.getOutputBuffer(o)!!
                        b.position(info.offset)
                        b.get(chunk)
                        bytes.write(chunk)
                        codec.releaseOutputBuffer(o, false)
                        outDone = info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0
                    }
                }
                codec.stop()
            } finally {
                codec.release()
            }
        }
        val rate = format.getInteger(MediaFormat.KEY_SAMPLE_RATE)
        val channels = format.getInteger(MediaFormat.KEY_CHANNEL_COUNT)
        val encoding = if (format.containsKey(MediaFormat.KEY_PCM_ENCODING)) {
            format.getInteger(MediaFormat.KEY_PCM_ENCODING)
        } else {
            AudioFormat.ENCODING_PCM_16BIT
        }
        val b = ByteBuffer.wrap(bytes.toByteArray()).order(ByteOrder.LITTLE_ENDIAN)
        val isFloat = encoding == AudioFormat.ENCODING_PCM_FLOAT
        val n = b.capacity() / ((if (isFloat) 4 else 2) * channels)
        val mono = FloatArray(n) {
            var sum = 0f
            repeat(channels) { sum += if (isFloat) b.getFloat() else b.getShort() / 32768f }
            sum / channels
        }
        return resample(mono, rate)
    }
    finally {
        ex.release()
    }
}

/** To 24 kHz: the mean of the samples each output sample covers going down, linear going up. */
private fun resample(pcm: FloatArray, rate: Int): FloatArray {
    if (rate == Audio.RATE) return pcm
    val step = rate.toDouble() / Audio.RATE
    val out = FloatArray((pcm.size / step).toInt())
    for (j in out.indices) {
        val position = j * step
        val from = position.toInt()
        if (step > 1) {
            val to = max(from + 1, ((j + 1) * step).toInt()).coerceAtMost(pcm.size)
            var sum = 0f
            for (i in from until to) sum += pcm[i]
            out[j] = sum / (to - from)
        } else {
            val frac = (position - from).toFloat()
            out[j] = if (from + 1 < pcm.size) pcm[from] + (pcm[from + 1] - pcm[from]) * frac else pcm[from]
        }
    }
    return out
}
