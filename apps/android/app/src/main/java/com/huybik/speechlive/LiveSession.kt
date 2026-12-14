package com.huybik.speechlive

import android.content.Context
import android.net.Uri
import android.os.Handler
import android.os.Looper
import android.os.PowerManager
import android.os.Process
import android.os.SystemClock
import android.util.Log
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import java.io.File
import java.util.concurrent.Executors
import java.util.concurrent.ScheduledFuture
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicReference
import kotlin.concurrent.thread
import kotlin.math.abs
import kotlin.math.log10
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.roundToInt

fun console(message: String) = Log.i("SpeechLive", message)

/**
 * What the screen shows, and the session behind it: the microphone (or a file) through the voice
 * gate into the interpreter, and the translation out to the speaker and the turn cards.
 */
class LiveSession(private val context: Context, private val libDir: String) {
    sealed interface Phase {
        data object NoModel : Phase
        data object Loading : Phase
        data object Ready : Phase
        data object Running : Phase
        data object Finishing : Phase
        data class Failed(val message: String) : Phase
    }

    enum class Language { Vietnamese, English }

    /** One turn; [output] is the language the model answered in (the speaker spoke the other). */
    data class Turn(val id: Int, val text: String = "", val live: Boolean = true, val output: Language? = null)

    private val prefs = context.getSharedPreferences("session", Context.MODE_PRIVATE)
    private val main = Handler(Looper.getMainLooper())
    private val power = context.getSystemService(PowerManager::class.java)

    var phase by mutableStateOf<Phase>(Phase.NoModel)
        private set
    var modelName by mutableStateOf<String?>(null)
        private set
    var fileName by mutableStateOf<String?>(null)
        private set
    /**
     * Someone speaks: the voice gate is open, from the first speech until it closes 1.6 s after the
     * last. Its frame-by-frame speech flag drops in each pause between words, up to three times a
     * second, and each change redraws the orb and the status line.
     */
    var hearing by mutableStateOf(false)
        private set
    var turnActive by mutableStateOf(false)
        private set
    val turns = mutableStateListOf<Turn>()
    /** The microphone's newest level, 0–1, for the orb's halos. */
    var micLevel by mutableFloatStateOf(0f)
        private set
    var stats by mutableStateOf<Interpreter.Event.Stats?>(null)
        private set
    var thermal by mutableStateOf(PowerManager.THERMAL_STATUS_NONE)
        private set
    var memoryMB by mutableStateOf(0.0)
        private set
    var notice by mutableStateOf<String?>(null)
    /** Keeps the screen on between sessions too, for runs from the Mac. */
    var stayAwake by mutableStateOf(false)
    private var speakAloudState by mutableStateOf(prefs.getBoolean("speakAloud", true))
    var speakAloud: Boolean
        get() = speakAloudState
        set(on) {
            speakAloudState = on
            prefs.edit().putBoolean("speakAloud", on).apply()
            speaker.get()?.setSpeaking(on)
        }
    private var showDetailsState by mutableStateOf(prefs.getBoolean("showDetails", true))
    var showDetails: Boolean
        get() = showDetailsState
        set(on) {
            showDetailsState = on
            prefs.edit().putBoolean("showDetails", on).apply()
        }
    private var saveAudioState by mutableStateOf(prefs.getBoolean("saveAudio", true))
    var saveAudio: Boolean
        get() = saveAudioState
        set(on) {
            saveAudioState = on
            prefs.edit().putBoolean("saveAudio", on).apply()
        }

    val isActive: Boolean get() = phase == Phase.Running || phase == Phase.Finishing
    /** Seconds of speech heard but not yet translated. */
    val behindSeconds: Double get() = (stats?.backlog ?: 0) * 0.08

    private val listener = Listener(VoiceGate(context.assets.open("silero_vad_v6_16k.safetensors").use { it.readBytes() }))
    private val speaker = AtomicReference<AudioIO?>(null)
    private val interpreter = Interpreter(
        libDir,
        NpuProcesses(context),
        onEvent = { event -> main.post { handle(event) } },
        onAudio = { pcm -> speaker.get()?.play(pcm) },
        onTurnAudioEnd = { speaker.get()?.endTurn() },
    )
    private val feeder = Executors.newSingleThreadScheduledExecutor()
    private var feeding: ScheduledFuture<*>? = null
    private var audio: AudioIO? = null
    private var nextTurn = 0
    private var sessionLog: SessionLog? = null
    private var sessionAudio: SessionAudio? = null
    private var levelsRunning = false
    private val sessionsDir: File get() = File(context.getExternalFilesDir(null), "Sessions").apply { mkdirs() }

    /** The saved sessions, newest first. */
    fun recordings(): List<Recording> = Sessions.recordings(sessionsDir)

    init {
        listener.interpreter = interpreter
    }

    // ---------------------------------------------------------------- model

    fun load(model: ModelStore.Model?) {
        if (model == null) {
            if (modelName != null) interpreter.unload()
            if (!isActive) phase = Phase.NoModel
            modelName = null
            return
        }
        if ((model.name == modelName && phase != Phase.NoModel) || isActive) return
        modelName = model.name
        phase = Phase.Loading
        interpreter.load(model.dir)
    }

    // ---------------------------------------------------------------- session

    /** Starts listening when ready (the screen has asked for the microphone), stops when running. */
    fun toggle() {
        when (phase) {
            Phase.Ready -> begin(AudioIO(context, microphone = true), file = null)
            Phase.Running -> stop()
            else -> {}
        }
    }

    /** Plays a recording into the session at real-time pace, as if someone spoke it. */
    fun translate(uri: Uri, name: String) = translate(name) { decodeAudio(context, uri) }

    fun translate(path: String) = translate(File(path).name) { decodeAudio(path) }

    private fun translate(name: String, read: () -> FloatArray) {
        if (phase != Phase.Ready) return
        thread(name = "decode") {
            val pcm = runCatching(read).getOrNull()
            main.post {
                if (pcm == null) {
                    notice = "That file could not be read as audio."
                } else if (phase == Phase.Ready) {
                    feed(pcm, name)
                }
            }
        }
    }

    private fun feed(pcm: FloatArray, name: String) {
        begin(AudioIO(context, microphone = false), file = name)
        if (phase != Phase.Running) return
        val frames = pcm.size / Audio.FRAME
        var index = 0
        val sessionAudio = sessionAudio
        feeding = feeder.scheduleAtFixedRate({
            if (index >= frames) {
                feeding?.cancel(false)
                main.post { stop() }
                return@scheduleAtFixedRate
            }
            val frame = pcm.copyOfRange(index * Audio.FRAME, (index + 1) * Audio.FRAME)
            // The first is heard now, so spoken over the last 80 ms, as a microphone frame is.
            sessionAudio?.voice(frame, if (index == 0) Sessions.now() - Audio.FRAME.toDouble() / Audio.RATE else null)
            listener.hear(frame)
            index++
        }, 80, 80, TimeUnit.MILLISECONDS)
    }

    private fun begin(audio: AudioIO, file: String?) {
        val name = Sessions.newName()
        if (showDetails) {
            sessionLog = runCatching { SessionLog(sessionsDir, name, modelName ?: "", file ?: "microphone", speakAloud) }
                .onFailure { notice = "The session's measurements could not be saved: ${it.message}" }.getOrNull()
        }
        if (saveAudio) {
            sessionAudio = runCatching { SessionAudio(sessionsDir, name) }
                .onFailure { notice = "The session's audio could not be saved: ${it.message}" }.getOrNull()
        }
        listener.reset()
        interpreter.beginSession(sessionLog)
        audio.sessionAudio = sessionAudio
        audio.onFrame = listener::hear
        audio.onInterrupted = { message ->
            notice = message
            cancel()
        }
        try {
            audio.start(speakAloud)
        } catch (e: Exception) {
            audio.stop()
            interpreter.cancel()
            sessionAudio?.discard()
            sessionAudio = null
            phase = Phase.Finishing  // SessionEnded returns to ready
            notice = "The audio could not start: ${e.message}"
            return
        }
        this.audio = audio
        speaker.set(audio)
        fileName = file
        phase = Phase.Running
        console("session started: ${file ?: "microphone"}")
        startLevels()
    }

    /** Stops listening; the turn in progress is translated to its end. */
    fun stop() {
        if (phase != Phase.Running) return
        phase = Phase.Finishing
        feeding?.cancel(false)
        feeding = null
        audio?.stopMicrophone()
        listener.finish()
    }

    /** Ends at once, dropping the turn in progress. */
    fun cancel() {
        if (!isActive) return
        feeding?.cancel(false)
        feeding = null
        // The turn in progress ends after the files close, so its text is saved now.
        turns.lastOrNull()?.takeIf { it.live }?.text?.trim()?.takeIf { it.isNotEmpty() }?.let { sessionAudio?.text(it) }
        closeAudio()
        interpreter.cancel()
        phase = Phase.Finishing
    }

    fun leaveForeground() {
        if (!isActive) return
        cancel()
        notice = "Translation stops when Speech Live leaves the screen."
    }

    fun clear() {
        turns.removeAll { !it.live }
    }

    private fun closeAudio() {
        speaker.set(null)
        audio?.stop()
        audio = null
        sessionAudio?.close()?.let { notice = it }
        sessionAudio = null
    }

    // ---------------------------------------------------------------- events

    private fun handle(event: Interpreter.Event) {
        when (event) {
            is Interpreter.Event.Loaded -> {
                if (event.name != modelName) return
                console("loaded ${event.name}; ${memory().toInt()} MB resident")
                phase = Phase.Ready
            }
            is Interpreter.Event.Failed -> {
                console("failed: ${event.message}")
                if (phase == Phase.Loading) phase = Phase.Failed(event.message) else notice = event.message
            }
            Interpreter.Event.TurnStarted -> {
                console("turn started")
                turns.add(Turn(nextTurn++))
                turnActive = true
            }
            is Interpreter.Event.Text -> {
                val last = turns.lastIndex
                if (last < 0) return
                val turn = turns[last]
                val text = turn.text + event.text
                // The language is named as each word starts, not at every piece of one.
                val output = if (event.text.startsWith(" ")) languageOf(text) ?: turn.output else turn.output
                turns[last] = turn.copy(text = text, output = output)
            }
            Interpreter.Event.TurnEnded -> {
                turnActive = false
                val last = turns.lastIndex
                if (last < 0) return
                val text = turns[last].text.trim()
                console("turn: $text")
                if (text.isEmpty()) {
                    turns.removeAt(last)  // a sound the model did not translate
                } else {
                    turns[last] = turns[last].copy(text = text, live = false, output = languageOf(text) ?: turns[last].output)
                    sessionAudio?.text(text)
                }
            }
            Interpreter.Event.SessionEnded -> {
                if (!isActive) return
                stats?.let { console(String.format("session ended; model %.0f ms per 80 ms frame", it.msPerFrame)) }
                phase = Phase.Finishing
                finishPlaying(System.currentTimeMillis() + 30_000)
            }
            is Interpreter.Event.Stats -> stats = event
        }
    }

    /** Lets the last translation play out, then closes the audio and the session's files. */
    private fun finishPlaying(deadline: Long) {
        val audio = audio
        if (audio != null && audio.queuedSeconds > 0.05 && System.currentTimeMillis() < deadline) {
            main.postDelayed({ finishPlaying(deadline) }, 100)
            return
        }
        sessionLog?.let { console("summary: " + it.close()) }
        sessionLog = null
        closeAudio()
        turnActive = false
        hearing = false
        phase = Phase.Ready
        console("ready")
    }

    // ---------------------------------------------------------------- levels

    /** Samples the microphone and speaker levels 12.5 times a second while a session runs. */
    private fun startLevels() {
        if (levelsRunning) return
        levelsRunning = true
        val tick = object : Runnable {
            override fun run() {
                val input = listener.takePeak()
                val output = audio?.takeOutputPeak() ?: 0f
                micLevel = min(input, 1f).pow(0.6f)  // read only while hearing
                // Set only on a change, so the views that show them update only then.
                val open = isActive && listener.isOpen
                if (hearing != open) hearing = open
                val status = power.currentThermalStatus
                if (thermal != status) thermal = status
                val footprint = if (showDetails || sessionLog != null) memory() else memoryMB
                // Shown in tenths of a GB; the log takes each reading.
                if ((footprint / 102.4).roundToInt() != (memoryMB / 102.4).roundToInt()) memoryMB = footprint
                sessionLog?.let { log ->
                    val (lead, stalls) = audio?.playback ?: (0.0 to 0)
                    log.level(SessionLog.Level(
                        log.time(Sessions.now()), 20 * log10(max(input, 1e-6f).toDouble()), 20 * log10(max(output, 1e-6f).toDouble()),
                        listener.isSpeech, audio?.queuedSeconds ?: 0.0, lead, stalls, footprint, status,
                        Process.getElapsedCpuTime() / 1000.0, SystemClock.currentThreadTimeMillis() / 1000.0,  // this runs on the main thread
                    ))
                }
                if (isActive) main.postDelayed(this, 80) else levelsRunning = false
            }
        }
        main.post(tick)
    }

    companion object {
        private val VIETNAMESE = Regex("[ăâđêôơưàáạảãầấậẩẫằắặẳẵèéẹẻẽềếệểễìíịỉĩòóọỏõồốộổỗờớợởỡùúụủũừứựửữỳýỵỷỹ]", RegexOption.IGNORE_CASE)

        /** A turn's language once it has two words: Vietnamese if any letter is Vietnamese's own. */
        fun languageOf(text: String): Language? = when {
            text.trim().split(Regex("\\s+")).size < 2 -> null
            VIETNAMESE.containsMatchIn(text) -> Language.Vietnamese
            else -> Language.English
        }

        /** The app's resident memory in MB (the NPU's buffers are not counted). */
        fun memory(): Double = runCatching {
            File("/proc/self/status").readLines().first { it.startsWith("VmRSS:") }
                .removePrefix("VmRSS:").trim().removeSuffix("kB").trim().toDouble() / 1024
        }.getOrDefault(0.0)
    }
}

/** The voice gate between the audio thread (or the file feeder) and the interpreter. */
class Listener(private val gate: VoiceGate) {
    var interpreter: Interpreter? = null
    private val lock = Any()
    private var peak = 0f
    private var speech = false
    private var open = false

    val isSpeech: Boolean get() = synchronized(lock) { speech }

    /** The gate let its newest frame through: speech, or a pause inside it. */
    val isOpen: Boolean get() = synchronized(lock) { open }

    fun takePeak(): Float = synchronized(lock) { peak.also { peak = 0f } }

    fun reset() = synchronized(lock) {
        gate.reset()
        speech = false
        open = false
        peak = 0f
    }

    fun hear(pcm: FloatArray) {
        val frames = synchronized(lock) {
            for (v in pcm) peak = max(peak, abs(v))
            gate(pcm).also { frames ->
                speech = gate.speech
                frames.lastOrNull()?.let { open = it.voiced }
            }
        }
        interpreter?.submit(frames, Sessions.now())
    }

    /** The input ended: the frames the gate still holds, then the end of the session. */
    fun finish() {
        val frames = synchronized(lock) {
            speech = false
            open = false
            gate.flush()
        }
        interpreter?.endSession(frames, Sessions.now())
    }
}
