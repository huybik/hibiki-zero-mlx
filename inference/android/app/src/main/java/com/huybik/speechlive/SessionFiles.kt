package com.huybik.speechlive

import android.os.Build
import org.json.JSONObject
import java.io.File
import java.io.FileWriter
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.max

/** Session files go to the app's folder on shared storage: Android/data/<app>/files/Sessions. */
object Sessions {
    fun newName(): String = SimpleDateFormat("yyyy-MM-dd HH.mm.ss", Locale.US).format(Date())

    /** Seconds on the clock every timestamp of a session uses. */
    fun now(): Double = System.nanoTime() / 1e9
}

/**
 * A session's audio as two 24 kHz WAV files on one timeline, from its start: `<name> voice.wav`,
 * what the microphone heard (or the recording played in), and `<name> translation.wav`, what the
 * speaker played. A piece placed at a time later than the file's end is preceded by silence, so
 * both can be mixed under a video of the session.
 */
class SessionAudio(dir: File, name: String) {
    /**
     * The levels in dB, whether the gate hears speech, the translation queued and the lead the
     * player waits for (s), the speaker's stalls so far, resident memory (MB), the thermal status,
     * and the CPU seconds the app and its main thread have used since launch.
     */
    class Level(
        val t: Double, val micDb: Double, val speakerDb: Double, val speech: Boolean, val queued: Double,
        val lead: Double, val stalls: Int, val memoryMB: Double, val thermal: Int, val cpu: Double, val mainCpu: Double,
    )

    private val start = Sessions.now()
    private val voice = WavWriter(File(dir, "$name voice.wav"))
    private val translation = WavWriter(File(dir, "$name translation.wav"))
    private var failure: String? = null

    /** at: when the first sample was heard (Sessions.now()), or null when it follows on. */
    @Synchronized fun voice(pcm: FloatArray, at: Double?) = write(voice, pcm, at)

    /** at: when the first sample plays, or null when it follows on. */
    @Synchronized fun translation(pcm: FloatArray, at: Double?) = write(translation, pcm, at)

    private fun write(w: WavWriter, pcm: FloatArray, at: Double?) {
        if (failure != null) return
        try {
            if (at != null) {
                val gap = ((at - start) * Audio.RATE).toLong() - w.samples
                if (gap > 0) w.append(FloatArray(gap.toInt()))
            }
            w.append(pcm)
        } catch (e: Exception) {
            failure = "The session's audio stopped saving: ${e.message}"
        }
    }

    /** Pads the shorter file to the other's length; returns why saving failed, if it did. */
    @Synchronized fun close(): String? {
        try {
            val end = max(voice.samples, translation.samples)
            for (w in listOf(voice, translation)) {
                if (end > w.samples) w.append(FloatArray((end - w.samples).toInt()))
                w.close()
            }
        } catch (e: Exception) {
            failure = failure ?: "The session's audio could not be saved: ${e.message}"
        }
        return failure
    }
}

/**
 * A session's measurements as JSON lines, `<name>.jsonl`: a header, one line per model step, per
 * turn and per level sample (12.5 a second), and a summary.
 */
class SessionLog(dir: File, name: String, model: String, source: String, speaking: Boolean) {
    class Step(
        val t: Double, val drain: Boolean, val lag: Double?, val ms: Double, val stages: FloatArray,
        val backlog: Int,
    )

    class Turn(
        val start: Double, val firstText: Double?, val speechEnd: Double?, val end: Double, val heard: Int,
        val drained: Int, val stop: String, val text: String,
    )

    /**
     * The levels in dB, whether the gate hears speech, the translation queued and the lead the
     * player waits for (s), the speaker's stalls so far, resident memory (MB), the thermal status,
     * and the CPU seconds the app and its main thread have used since launch.
     */
    class Level(
        val t: Double, val micDb: Double, val speakerDb: Double, val speech: Boolean, val queued: Double,
        val lead: Double, val stalls: Int, val memoryMB: Double, val thermal: Int, val cpu: Double, val mainCpu: Double,
    )

    private val start = Sessions.now()
    private val out = FileWriter(File(dir, "$name.jsonl"))
    private val frameMs = ArrayList<Double>()
    private var maxLag = 0.0
    private var turns = 0
    private var firstLevel: Level? = null
    private var lastLevel: Level? = null
    private var maxMemory = 0.0
    private var maxThermal = 0

    init {
        line(
            JSONObject().put("type", "session").put("model", model).put("source", source).put("speaking", speaking)
                .put("device", "${Build.MANUFACTURER} ${Build.MODEL}").put("soc", Build.SOC_MODEL),
        )
    }

    fun time(at: Double) = at - start

    @Synchronized fun step(s: Step) {
        frameMs.add(s.ms)
        s.lag?.let { maxLag = max(maxLag, it) }
        val stages = JSONObject().put("in", s.stages[0]).put("text", s.stages[1]).put("codes", s.stages[2])
            .put("out", s.stages[3]).put("cpu", s.stages[4])
        line(
            JSONObject().put("type", "step").put("t", s.t).put("drain", s.drain).put("lag", s.lag ?: JSONObject.NULL)
                .put("ms", s.ms).put("stages", stages).put("backlog", s.backlog),
        )
    }

    @Synchronized fun turn(t: Turn) {
        turns++
        line(
            JSONObject().put("type", "turn").put("start", t.start).put("first_text", t.firstText ?: JSONObject.NULL)
                .put("speech_end", t.speechEnd ?: JSONObject.NULL).put("end", t.end).put("heard", t.heard)
                .put("drained", t.drained).put("stop", t.stop).put("text", t.text),
        )
    }

    @Synchronized fun level(l: Level) {
        if (firstLevel == null) firstLevel = l
        lastLevel = l
        maxMemory = max(maxMemory, l.memoryMB)
        maxThermal = max(maxThermal, l.thermal)
        line(
            JSONObject().put("type", "level").put("t", l.t).put("mic_db", l.micDb).put("speaker_db", l.speakerDb)
                .put("speech", l.speech).put("queued_s", l.queued).put("lead_s", l.lead).put("stalls", l.stalls)
                .put("memory_mb", l.memoryMB).put("thermal", l.thermal).put("cpu_s", l.cpu).put("main_cpu_s", l.mainCpu),
        )
    }

    /** Writes the summary line and returns it as text. */
    @Synchronized fun close(): String {
        val sorted = frameMs.sorted()
        fun pct(q: Double) = if (sorted.isEmpty()) 0.0 else sorted[((sorted.size - 1) * q).toInt()]
        val first = firstLevel
        val last = lastLevel
        // CPU as a share of one core over the session.
        fun cpu(seconds: (Level) -> Double) =
            if (first == null || last == null || last.t <= first.t) Double.NaN else 100 * (seconds(last) - seconds(first)) / (last.t - first.t)
        val summary = String.format(
            Locale.US, "%d turns, %d steps: %.1f ms p50, %.1f p90, %.1f max per 80 ms frame; lag up to %.1f s; " +
                "memory max %.0f MB; CPU, %% of one core: app %.0f, main thread %.0f; speaker stalls %d, thermal max %d",
            turns, sorted.size, pct(0.5), pct(0.9), sorted.lastOrNull() ?: 0.0, maxLag,
            maxMemory, cpu { it.cpu }, cpu { it.mainCpu }, last?.stalls ?: 0, maxThermal,
        )
        line(JSONObject().put("type", "summary").put("text", summary))
        out.close()
        return summary
    }

    private fun line(o: JSONObject) {
        out.write(o.toString())
        out.write("\n")
        out.flush()
    }
}
