package com.huybik.speechlive

import android.os.IBinder

/**
 * A model on the NPU (src/main/cpp/engine.h): one at a time, one 80 ms frame per step, called from
 * one thread. Some of its graphs may run in helper processes ([NpuService]).
 */
object Engine {
    init {
        System.loadLibrary("engine")
    }

    /**
     * dir holds host/model.json, graphs/ and host/; libDir is the app's native library folder;
     * helpers are the binders of the processes after the app's own that model.json names.
     */
    external fun load(dir: String, libDir: String, helpers: Array<IBinder>)

    external fun unload()

    /** A new session: the stream's start, empty memory. */
    external fun reset()

    /**
     * pcm[FRAME] in, out[FRAME] out, stages[5] this step's milliseconds (codec in, text model,
     * audio codes, codec out, CPU work). eos marks the end of the input. Returns the text token,
     * or -1 while the model's delays fill.
     */
    external fun step(pcm: FloatArray, eos: Boolean, out: FloatArray, stages: FloatArray): Int

    /** An [NpuService]'s binder: the host of the graphs its process runs. */
    external fun hostBinder(libDir: String): IBinder
}
