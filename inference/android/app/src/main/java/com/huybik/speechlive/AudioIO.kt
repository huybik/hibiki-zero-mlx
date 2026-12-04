package com.huybik.speechlive

import android.annotation.SuppressLint
import android.content.Context
import android.media.AudioAttributes
import android.media.AudioDeviceInfo
import android.media.AudioFocusRequest
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioRecord
import android.media.AudioTrack
import android.media.MediaRecorder
import android.media.audiofx.AcousticEchoCanceler
import android.media.audiofx.AudioEffect
import android.media.audiofx.AutomaticGainControl
import android.os.Handler
import android.os.Looper
import android.os.Process
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * One session's audio: the microphone in, as 80 ms frames at 24 kHz, and the translated speech
 * out. With the microphone on, the phone runs as in a call: the voice-communication input removes
 * the translation's echo from what the microphone hears, so the phone can speak out loud while it
 * listens.
 *
 * The translation is held until [lead] of it is ready, then plays without gaps. If the model falls
 * behind real time and the speaker runs dry inside a turn, the lead doubles, so a slow phone plays
 * longer stretches instead of word by word.
 */
class AudioIO(context: Context, private val microphone: Boolean) {
    /** Each 1920-sample microphone frame, on the microphone thread. */
    var onFrame: ((FloatArray) -> Unit)? = null
    /** Another app took the audio; on the main thread. */
    var onInterrupted: ((String) -> Unit)? = null
    /** Receives what the microphone hears and what the speaker plays. */
    var sessionAudio: SessionAudio? = null

    private val manager = context.getSystemService(AudioManager::class.java)
    private val main = Handler(Looper.getMainLooper())
    private var record: AudioRecord? = null
    private val effects = mutableListOf<AudioEffect>()  // on the microphone
    private var track: AudioTrack? = null
    private var focus: AudioFocusRequest? = null
    private var micThread: Thread? = null
    private var playThread: Thread? = null
    @Volatile private var listening = false
    @Volatile private var running = false
    private val queue = LinkedBlockingQueue<FloatArray>()

    private val lock = Any()
    private var speaking = true
    private var waiting = FloatArray(0)  // translated audio held until the lead fills
    private var scheduled = 0L  // samples handed to the player
    private var written = 0L  // of those, samples written to the track; the mixer renders them from there
    private var lead = FIRST_LEAD
    private var turnStarted = false  // this turn's audio has begun playing
    private var stalls = 0
    private var outputPeak = 0f

    @SuppressLint("MissingPermission")  // LiveSession asks for the microphone first
    fun start(speaking: Boolean) {
        this.speaking = speaking
        val usage = if (microphone) AudioAttributes.USAGE_VOICE_COMMUNICATION else AudioAttributes.USAGE_MEDIA
        val attributes = AudioAttributes.Builder().setUsage(usage).setContentType(AudioAttributes.CONTENT_TYPE_SPEECH).build()
        val request = AudioFocusRequest.Builder(AudioManager.AUDIOFOCUS_GAIN).setAudioAttributes(attributes)
            .setOnAudioFocusChangeListener({ change ->
                if (change == AudioManager.AUDIOFOCUS_LOSS || change == AudioManager.AUDIOFOCUS_LOSS_TRANSIENT) {
                    onInterrupted?.invoke("Stopped: another app took the audio.")
                }
            }, main).build()
        manager.requestAudioFocus(request)
        focus = request
        val format = { mask: Int ->
            AudioFormat.Builder().setEncoding(AudioFormat.ENCODING_PCM_FLOAT).setSampleRate(Audio.RATE).setChannelMask(mask).build()
        }
        if (microphone) {
            manager.mode = AudioManager.MODE_IN_COMMUNICATION
            // A headset if one is connected, else the loudspeaker (a call would use the earpiece).
            val devices = manager.availableCommunicationDevices
            val headset = devices.firstOrNull { it.type in HEADSETS }
            (headset ?: devices.firstOrNull { it.type == AudioDeviceInfo.TYPE_BUILTIN_SPEAKER })
                ?.let { manager.setCommunicationDevice(it) }
            val rec = AudioRecord.Builder().setAudioSource(MediaRecorder.AudioSource.VOICE_COMMUNICATION)
                .setAudioFormat(format(AudioFormat.CHANNEL_IN_MONO)).setBufferSizeInBytes(Audio.FRAME * 4 * 8).build()
            record = rec  // released by stop() if anything below fails
            check(rec.state == AudioRecord.STATE_INITIALIZED) { "The microphone could not start." }
            if (AcousticEchoCanceler.isAvailable()) AcousticEchoCanceler.create(rec.audioSessionId)?.let { it.enabled = true; effects += it }
            // The level stage sets the level, as Speech Live turns Apple's gain control off.
            if (AutomaticGainControl.isAvailable()) AutomaticGainControl.create(rec.audioSessionId)?.let { it.enabled = false; effects += it }
        }
        val t = AudioTrack.Builder().setAudioAttributes(attributes).setAudioFormat(format(AudioFormat.CHANNEL_OUT_MONO))
            .setBufferSizeInBytes(Audio.FRAME * 4 * 4).setTransferMode(AudioTrack.MODE_STREAM).build()
        track = t
        t.setVolume(if (speaking) 1f else 0f)
        t.play()
        running = true
        playThread = Thread(::playLoop, "speaker").apply { start() }
        record?.let { rec ->
            listening = true
            rec.startRecording()
            micThread = Thread({ micLoop(rec) }, "microphone").apply { start() }
        }
    }

    /** Stops listening; the translation already queued keeps playing. */
    fun stopMicrophone() {
        if (listening) {
            listening = false
            record?.stop()
            micThread?.join()
            micThread = null
        }
        effects.forEach { it.release() }
        effects.clear()
        record?.release()
        record = null
    }

    fun stop() {
        stopMicrophone()
        running = false
        track?.run {  // a write blocked on a long stretch of translation returns now
            pause()
            flush()
        }
        playThread?.join()
        playThread = null
        track?.run {
            stop()
            release()
        }
        track = null
        if (microphone) {
            manager.clearCommunicationDevice()
            manager.mode = AudioManager.MODE_NORMAL
        }
        focus?.let { manager.abandonAudioFocusRequest(it) }
    }

    fun setSpeaking(on: Boolean) {
        synchronized(lock) { speaking = on }
        track?.setVolume(if (on) 1f else 0f)
    }

    /** Seconds of translated speech not yet played. */
    val queuedSeconds: Double
        get() = synchronized(lock) { (scheduled - rendered() + waiting.size).toDouble() / Audio.RATE }

    /** The seconds of translation the player waits for before it plays, and how often it ran dry in a turn. */
    val playback: Pair<Double, Int> get() = synchronized(lock) { lead.toDouble() / Audio.RATE to stalls }

    /** The loudest sample the speaker played since the last call. */
    fun takeOutputPeak(): Float = synchronized(lock) { outputPeak.also { outputPeak = 0f } }

    /** Translated audio at 24 kHz, in order, from any thread. */
    fun play(pcm: FloatArray) {
        if (pcm.isEmpty()) return
        synchronized(lock) {
            if (!speaking) return
            if (waiting.isEmpty() && scheduled > rendered()) {
                schedule(pcm)
                return
            }
            if (waiting.isEmpty() && turnStarted) {  // ran dry inside a turn: the model is slower than speech
                lead = min(lead * 2, MAX_LEAD)
                stalls++
            }
            waiting += pcm
            if (waiting.size >= lead) {
                schedule(waiting)
                waiting = FloatArray(0)
                turnStarted = true
            }
        }
    }

    /** The turn's translation is complete: play what is held. */
    fun endTurn() = synchronized(lock) {
        if (waiting.isNotEmpty()) schedule(waiting)
        waiting = FloatArray(0)
        turnStarted = false
    }

    /** Call with lock held. */
    private fun schedule(pcm: FloatArray) {
        scheduled += pcm.size
        queue.put(pcm)
    }

    /**
     * Samples the mixer has taken from the track; the speaker plays them an output latency later.
     * A chunk counts as gone at this point, so one that comes a few ms late still finds the speaker
     * running dry and doubles the lead, instead of cutting a silence into the word.
     */
    private fun rendered(): Long = (track?.playbackHeadPosition ?: 0).toLong()

    private fun micLoop(rec: AudioRecord) {
        Process.setThreadPriority(Process.THREAD_PRIORITY_URGENT_AUDIO)
        var first = true
        while (listening) {
            val frame = FloatArray(Audio.FRAME)
            var got = 0
            while (got < frame.size && listening) {
                val n = rec.read(frame, got, frame.size - got, AudioRecord.READ_BLOCKING)
                if (n < 0) {
                    if (listening) main.post { onInterrupted?.invoke("Stopped: the microphone failed ($n).") }
                    return
                }
                got += n
            }
            if (got < frame.size) return
            // The first frame is heard now, so spoken over the last 80 ms; the rest follow on.
            sessionAudio?.voice(frame, if (first) Sessions.now() - Audio.FRAME.toDouble() / Audio.RATE else null)
            first = false
            onFrame?.invoke(frame)
        }
    }

    private fun playLoop() {
        Process.setThreadPriority(Process.THREAD_PRIORITY_URGENT_AUDIO)
        val track = track ?: return
        while (running) {
            val pcm = queue.poll(50, TimeUnit.MILLISECONDS) ?: continue
            val ahead = synchronized(lock) {
                var peak = 0f
                for (v in pcm) peak = max(peak, abs(v))
                outputPeak = max(outputPeak, peak)
                written - rendered()
            }
            sessionAudio?.translation(pcm, Sessions.now() + max(ahead, 0L).toDouble() / Audio.RATE)
            var at = 0
            while (at < pcm.size && running) {
                val n = track.write(pcm, at, pcm.size - at, AudioTrack.WRITE_BLOCKING)
                if (n < 0) break
                at += n
            }
            synchronized(lock) { written += pcm.size }
        }
    }

    private companion object {
        val FIRST_LEAD = (0.32 * Audio.RATE).toInt()
        val MAX_LEAD = 6 * Audio.RATE
        val HEADSETS = setOf(
            AudioDeviceInfo.TYPE_WIRED_HEADSET, AudioDeviceInfo.TYPE_WIRED_HEADPHONES, AudioDeviceInfo.TYPE_USB_HEADSET,
            AudioDeviceInfo.TYPE_BLUETOOTH_SCO, AudioDeviceInfo.TYPE_BLE_HEADSET,
        )
    }
}
