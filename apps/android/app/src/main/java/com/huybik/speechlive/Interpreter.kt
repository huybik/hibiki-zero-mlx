package com.huybik.speechlive

import android.os.Process
import java.io.File
import java.util.concurrent.locks.ReentrantLock
import kotlin.concurrent.withLock

/**
 * Runs the model on its own thread, one turn at a time, and only while someone speaks (Speech
 * Live's Interpreter):
 *
 *     listening ──voiced frame──▶ hearing ──gate closes──▶ finishing ──model done──▶ listening
 *     (no model work)             (one step a frame)        (end of input, then
 *                                                            silence until done)
 *
 * A turn starts at the first frame the voice gate lets through and ends when the gate closes
 * (1.6 s without speech). The model then hears the end-of-input marker and silence until it
 * finishes the translation, and the session starts fresh for the next turn: each turn's direction
 * comes from its own speech, so two people can take turns in Vietnamese and English. Frames that
 * arrive meanwhile wait in the inbox. The callbacks run on the interpreter thread.
 */
class Interpreter(
    private val libDir: String,
    private val processes: NpuProcesses,
    private val onEvent: (Event) -> Unit,
    private val onAudio: (FloatArray) -> Unit,
    private val onTurnAudioEnd: () -> Unit,
) {
    sealed interface Event {
        data class Loaded(val name: String) : Event
        data class Failed(val message: String) : Event
        data object TurnStarted : Event
        /** Text the model added to the current turn. */
        data class Text(val text: String) : Event
        data object TurnEnded : Event
        data object SessionEnded : Event
        data class Stats(val msPerFrame: Double, val backlog: Int) : Event
    }

    private sealed interface Message {
        class Load(val dir: File) : Message
        data object Unload : Message
        class Begin(val log: SessionLog?) : Message
        /** A frame, and when it left the voice gate (Sessions.now()). */
        class Frame(val frame: GatedFrame, val at: Double) : Message
        data object EndSession : Message
        data object Cancel : Message
    }

    private val inbox = Inbox<Message>()
    private val flags = ReentrantLock()
    private var accepting = false  // frames are taken between beginSession and endSession
    private var cancelled = false

    // Owned by the thread.
    private var vocabulary: Vocabulary? = null
    private var decoder: TextDecoder? = null
    private var inTurn = false
    private var heard = 0
    private var lowPass = LowPass()
    private var leveller = Leveller()
    private var quiet = 0
    private var done = false
    private val times = ArrayDeque<Double>()
    private var steps = 0
    private var log: SessionLog? = null
    private var turn = TurnTimes()
    private val out = FloatArray(Audio.FRAME)
    private val stages = FloatArray(5)

    /** What the session log keeps of the turn in progress, in Sessions.now() seconds. */
    private class TurnTimes(
        val start: Double = 0.0, var firstText: Double? = null, var speechEnd: Double? = null,
        var drained: Int = 0, val text: StringBuilder = StringBuilder(),
    )

    init {
        val thread = Thread(null, ::run, "interpreter", 8L shl 20)
        thread.isDaemon = true
        thread.start()
    }

    fun load(dir: File) = inbox.put(listOf(Message.Load(dir)))

    /** Frees the model (its folder is gone). */
    fun unload() = inbox.put(listOf(Message.Unload))

    /** [log] receives each step and turn of the session. */
    fun beginSession(log: SessionLog?) = flags.withLock {
        accepting = true
        cancelled = false
        inbox.put(listOf(Message.Begin(log)))
    }

    /** Frames as they leave the voice gate, at that time (Sessions.now()). */
    fun submit(frames: List<GatedFrame>, at: Double) {
        if (frames.isEmpty() || !flags.withLock { accepting }) return
        inbox.put(frames.map { Message.Frame(it, at) })
    }

    /** No more input: finish the turn in progress, then report SessionEnded. */
    fun endSession(after: List<GatedFrame>, at: Double) = flags.withLock {
        if (!accepting) return@withLock
        accepting = false
        inbox.put(after.map { Message.Frame(it, at) } + Message.EndSession)
    }

    /** Drops the turn in progress and the frames not yet heard, then reports SessionEnded. */
    fun cancel() = flags.withLock {
        accepting = false
        cancelled = true
        inbox.replaceAll(listOf(Message.Cancel))
    }

    private val isCancelled get() = flags.withLock { cancelled }

    private fun run() {
        Process.setThreadPriority(Process.THREAD_PRIORITY_URGENT_DISPLAY)  // as a live audio path runs
        while (true) {
            when (val m = inbox.take()) {
                is Message.Load -> loadModel(m.dir)
                Message.Unload -> {
                    vocabulary = null
                    Engine.unload()
                    processes.stop()
                }
                is Message.Begin -> log = m.log
                is Message.Frame -> hear(m.frame, m.at)
                Message.EndSession -> {
                    finishTurn()
                    if (isCancelled) continue  // cancel reports the end
                    log = null
                    onEvent(Event.SessionEnded)
                }
                Message.Cancel -> {
                    if (inTurn) {
                        resetModel()
                        endTurn("cancel")
                    }
                    flags.withLock { cancelled = false }
                    log = null
                    onEvent(Event.SessionEnded)
                }
            }
        }
    }

    private fun loadModel(dir: File) {
        vocabulary = null
        Engine.unload()  // the old model's helper processes stop with it
        try {
            val spec = ModelSpec.read(dir) ?: throw IllegalStateException("host/model.json is missing or unreadable")
            val v = Vocabulary(File(dir, "host/vocab.txt"))
            Engine.load(dir.path, libDir, processes.start(spec.processes.size - 1))
            vocabulary = v
            onEvent(Event.Loaded(dir.name))
        } catch (e: Throwable) {
            processes.stop()
            onEvent(Event.Failed("The model in ${dir.name} did not load: ${e.message}"))
        }
    }

    private fun hear(frame: GatedFrame, at: Double) {
        val vocabulary = vocabulary ?: return
        if (!inTurn) {
            if (!frame.voiced) return  // nobody speaks: the model rests
            inTurn = true
            heard = 0
            lowPass = LowPass()
            leveller = Leveller()
            decoder = TextDecoder(vocabulary)
            turn = TurnTimes(start = at)
            // The backlog sent last, in the drain before, would show as the new turn's.
            if (times.isNotEmpty()) onEvent(Event.Stats(times.average(), inbox.count))
            onEvent(Event.TurnStarted)
        }
        if (!frame.voiced || heard >= MAX_TURN_FRAMES) {
            finishTurn()
            return
        }
        heard++
        if (frame.speech) turn.speechEnd = at
        step(heardAt = at) { Engine.step(leveller(lowPass(frame.pcm)), false, out, stages) }
    }

    private fun finishTurn() {
        if (!inTurn) return
        quiet = 0
        done = false
        step { Engine.step(SILENCE, true, out, stages) }
        var drained = 1
        while (inTurn && !isCancelled && !(done || drained >= MAX_DRAIN || (drained >= MIN_DRAIN && quiet >= PAD_STOP))) {
            step { Engine.step(SILENCE, false, out, stages) }
            drained++
        }
        if (!inTurn || isCancelled) return  // cancel resets the session
        turn.drained = drained
        addText(decoder!!.flush())
        onTurnAudioEnd()
        resetModel()
        endTurn(if (done) "eos" else if (drained >= MAX_DRAIN) "limit" else "quiet")
    }

    private fun endTurn(stop: String) {
        inTurn = false
        log?.let {
            it.turn(
                SessionLog.Turn(
                    it.time(turn.start), turn.firstText?.let(it::time), turn.speechEnd?.let(it::time),
                    it.time(Sessions.now()), heard, turn.drained, stop, turn.text.toString(),
                ),
            )
        }
        onEvent(Event.TurnEnded)
    }

    private fun addText(text: String) {
        if (text.isEmpty()) return
        if (turn.firstText == null && text.isNotBlank()) turn.firstText = Sessions.now()
        turn.text.append(text)
        onEvent(Event.Text(text))
    }

    /** Runs one model step and passes on its text and audio. heardAt: when a heard frame left the gate. */
    private fun step(heardAt: Double? = null, run: () -> Int) {
        val started = System.nanoTime()
        val token = try {
            run()
        } catch (e: Throwable) {
            onEvent(Event.Failed("The translation stopped: ${e.message}"))
            resetModel()
            endTurn("error")
            return
        }
        val ms = (System.nanoTime() - started) / 1e6
        log?.let {
            val now = Sessions.now()
            it.step(SessionLog.Step(it.time(now), heardAt == null, heardAt?.let { h -> now - h }, ms, stages.copyOf(), inbox.count))
        }
        if (token >= 0) {  // else the delays fill
            onAudio(out.copyOf())
            addText(decoder!!.decode(token))
            val vocabulary = vocabulary!!
            when {
                token == vocabulary.eos -> done = true
                token > vocabulary.pad -> {
                    done = false
                    quiet = 0
                }
                else -> quiet++
            }
            times.addLast(ms)
            if (times.size > 50) times.removeFirst()
        }
        steps++
        // 2.5 times a second: the screen redraws for each.
        if (times.isNotEmpty() && steps % 5 == 0) onEvent(Event.Stats(times.average(), inbox.count))
    }

    /** The stream's start for the next turn. It fails only if a helper process stopped: reported. */
    private fun resetModel() {
        try {
            Engine.reset()
        } catch (e: Throwable) {
            onEvent(Event.Failed("The translation stopped: ${e.message}"))
        }
    }

    private companion object {
        /** The Mac app's ending rule after the end of input: at most 8 s of silence, at least 5 s
         *  unless the model writes its end-of-text token, then stop after 1 s without a word. */
        const val MAX_DRAIN = 100
        const val MIN_DRAIN = 62
        const val PAD_STOP = 12
        /** The model repeats itself on long input, so a turn ends after 90 s of speech. */
        const val MAX_TURN_FRAMES = 1125
        val SILENCE = FloatArray(Audio.FRAME)
    }
}

/** A blocking first-in, first-out queue between threads. */
class Inbox<T> {
    private val items = ArrayDeque<T>()
    private val lock = ReentrantLock()
    private val nonEmpty = lock.newCondition()

    val count: Int get() = lock.withLock { items.size }

    fun put(new: List<T>) = lock.withLock {
        items.addAll(new)
        nonEmpty.signal()
    }

    fun replaceAll(new: List<T>) = lock.withLock {
        items.clear()
        items.addAll(new)
        nonEmpty.signal()
    }

    fun take(): T = lock.withLock {
        while (items.isEmpty()) nonEmpty.await()
        items.removeFirst()
    }
}
