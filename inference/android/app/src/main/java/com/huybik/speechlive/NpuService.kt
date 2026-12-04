package com.huybik.speechlive

import android.app.Service
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.ServiceConnection
import android.os.IBinder
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicReference

/**
 * A helper process that runs some of a model's graphs (host/model.json's "processes" after the
 * first): an 8 Gen 1's NPU maps about 2 GB per process, less than the 3B needs. The engine talks to
 * it through the binder this service returns.
 */
open class NpuService : Service() {
    private val binder by lazy { Engine.hostBinder(applicationInfo.nativeLibraryDir) }

    override fun onBind(intent: Intent): IBinder = binder
}

/** Runs in the process ":npu1". */
class NpuService1 : NpuService()

/** Runs in the process ":npu2". */
class NpuService2 : NpuService()

/** Starts and stops the helper processes a model needs. Called from one thread, not the main one. */
class NpuProcesses(private val context: Context) {
    private val services = listOf(NpuService1::class.java, NpuService2::class.java)
    private val bound = mutableListOf<ServiceConnection>()

    /** Starts the first [count] helper processes and returns their binders. */
    fun start(count: Int): Array<IBinder> {
        stop()
        require(count <= services.size) { "the model needs ${count + 1} processes; Speech Live has ${services.size + 1}" }
        return Array(count) { i ->
            val binder = AtomicReference<IBinder>()
            val ready = CountDownLatch(1)
            val connection = object : ServiceConnection {
                override fun onServiceConnected(name: ComponentName, service: IBinder) {
                    binder.set(service)
                    ready.countDown()
                }

                override fun onServiceDisconnected(name: ComponentName) {}  // the engine's next call reports it
            }
            val flags = Context.BIND_AUTO_CREATE or Context.BIND_IMPORTANT
            check(context.bindService(Intent(context, services[i]), connection, flags)) { "NPU process ${i + 1} did not start" }
            bound += connection
            check(ready.await(20, TimeUnit.SECONDS)) { "NPU process ${i + 1} did not answer" }
            binder.get()
        }
    }

    fun stop() {
        bound.forEach(context::unbindService)
        bound.clear()
    }
}
