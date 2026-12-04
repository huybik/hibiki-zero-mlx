package com.huybik.speechlive

/**
 * The 3B on the NPU (src/main/cpp/engine.h): one model at a time, one 80 ms frame per step, called
 * from one thread.
 */
object Engine {
    init {
        System.loadLibrary("engine")
    }

    /** dir holds graphs/ and host/; libDir is the app's native library folder. */
    external fun load(dir: String, libDir: String)

    external fun unload()

    /** A new session: the stream's start, empty memory. */
    external fun reset()

    /**
     * pcm[FRAME] in, out[FRAME] out, stages[5] this step's milliseconds (codec in, text model,
     * audio codes, codec out, CPU work). eos marks the end of the input. Returns the text token,
     * or -1 while the model's delays fill.
     */
    external fun step(pcm: FloatArray, eos: Boolean, out: FloatArray, stages: FloatArray): Int
}
