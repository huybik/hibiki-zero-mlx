package com.huybik.speechlive

import android.content.Context
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.os.StatFs
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import org.json.JSONArray
import java.io.File
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL
import kotlin.concurrent.thread

/**
 * A model the app downloads from Hugging Face: the graphs one Snapdragon chip runs (QNN context
 * binaries, compiled for that chip's NPU) and the host files every chip shares. On the phone it is
 * the folder `Android/data/com.huybik.speechlive/files/models/<name>` with `graphs/` and `host/`.
 */
data class Release(
    val name: String,
    /** The chip as people know it. */
    val chip: String,
    /** Build.SOC_MODEL values of the phones the graphs run on. */
    val socs: Set<String>,
    val repo: String,
    val graphs: String,
    val host: String,
    val size: String,
)

/** The models on this phone, and their download. */
class ModelStore(context: Context) {
    class Model(val dir: File, val bytes: Long) {
        val name: String get() = dir.name
    }

    sealed interface Download {
        data class Running(val done: Long, val total: Long) : Download
        data class Failed(val message: String) : Download
    }

    companion object {
        /** The two-way 3B (huybik/hibiki-zero-vi-full-sft release/twoway_grpo1400), 8-bit weights. */
        val releases = listOf(
            Release(
                "twoway_grpo1400_8gen1", "Snapdragon 8 Gen 1", setOf("SM8450"), "huybik/hibiki-zero-vi-full-sft",
                "release/twoway_grpo1400_qnn/8-gen1", "release/twoway_grpo1400_qnn/host", "3.5 GB",
            ),
            Release(
                "twoway_grpo1400_8gen3", "Snapdragon 8 Gen 3", setOf("SM8650"), "anquachdev/connect-hibiki-zero-vi",
                "snapdragon/8-gen3", "snapdragon/host", "3.5 GB",
            ),
            Release(
                "twoway_grpo1400_8elite", "Snapdragon 8 Elite", setOf("SM8750"), "anquachdev/connect-hibiki-zero-vi",
                "snapdragon/8-elite", "snapdragon/host", "3.5 GB",
            ),
            Release(
                "twoway_grpo1400_8elitegen5", "Snapdragon 8 Elite Gen 5", setOf("SM8850"), "anquachdev/connect-hibiki-zero-vi",
                "snapdragon/8-elite-gen5", "snapdragon/host", "3.5 GB",
            ),
        )

        val GRAPHS = listOf(
            "mimi_encoder_cb16", "mimi_decoder_cb8", "temporal_p0", "temporal_p1", "temporal_p2", "temporal_p3",
            "temporal_p4", "depformer_s0_4", "depformer_s4_8",
        )
        val HOST = listOf("emb_audio.f16", "emb_text.f16", "emb_dep_text.f16", "prefix.bin", "vocab.txt")

        /** Every file the engine reads, or null if any is missing. */
        fun requiredFiles(dir: File): List<File>? {
            val files = GRAPHS.flatMap { listOf(File(dir, "graphs/$it/model.onnx"), File(dir, "graphs/$it/model.bin")) } +
                HOST.map { File(dir, "host/$it") }
            return if (files.all { it.isFile }) files else null
        }
    }

    /** This phone's chip, as Android names it (e.g. SM8450). */
    val soc: String = Build.SOC_MODEL
    /** The releases built for this phone's chip. */
    val forThisPhone = releases.filter { soc in it.socs }

    /** Android/data/<app>/files/models: model folders can be copied in over USB too. */
    val root = File(context.getExternalFilesDir(null), "models").apply { mkdirs() }
    private val prefs = context.getSharedPreferences("models", Context.MODE_PRIVATE)
    private val main = Handler(Looper.getMainLooper())
    private var downloader: Downloader? = null

    var models by mutableStateOf<List<Model>>(emptyList())
        private set
    /** The download under way or failed: one at a time. */
    val downloads = mutableStateMapOf<String, Download>()
    var selectedName by mutableStateOf(prefs.getString("model", null))
        private set
    val selected: Model? get() = models.firstOrNull { it.name == selectedName }
    val isDownloading: Boolean get() = downloads.values.any { it is Download.Running }

    init {
        refresh()
    }

    fun select(name: String?) {
        selectedName = name
        prefs.edit().putString("model", name).apply()
    }

    fun refresh() {
        models = (root.listFiles() ?: emptyArray()).filter { it.isDirectory }.mapNotNull { dir ->
            requiredFiles(dir)?.let { files -> Model(dir, files.sumOf { it.length() }) }
        }.sortedBy { it.name }
        // Pin the model in use, so a folder that arrives later is used only when tapped.
        if (selected == null) select(models.firstOrNull()?.name)
    }

    fun delete(model: Model) {
        model.dir.deleteRecursively()
        refresh()
    }

    fun startDownload(release: Release) {
        if (downloader != null) return
        downloads.clear()
        downloads[release.name] = Download.Running(0, 0)
        val d = Downloader(release, File(root, release.name))
        downloader = d
        thread(name = "download") {
            val result: Download? = try {
                val files = d.list()
                val total = files.sumOf { it.size }
                val needed = files.filterNot(d::has).sumOf { it.size }
                if (needed + 500_000_000 > StatFs(root.path).availableBytes) {
                    throw IOException("Free up ${gb(needed + 500_000_000)} and try again.")
                }
                d.fetch(files) { done -> main.post { if (downloader === d) downloads[release.name] = Download.Running(done, total) } }
                null
            } catch (e: Exception) {
                if (d.cancelled) null else Download.Failed(e.message ?: e.toString())
            }
            main.post {
                if (result == null) downloads.remove(release.name) else downloads[release.name] = result
                downloader = null
                refresh()
            }
        }
    }

    fun cancelDownload() {
        downloader?.cancelled = true
    }
}

fun gb(bytes: Long) = String.format(java.util.Locale.US, "%.1f GB", bytes / 1e9)

/** "0.4 GB of 3.5 GB", or "Starting…" before the release's size is known. */
fun progressText(done: Long, total: Long) = if (total > 0) "${gb(done)} of ${gb(total)}" else "Starting…"

/**
 * Downloads a release's files one after another into its model folder, each to a temporary file
 * first and moved in place when complete, so a folder counts as a model only once every file is in.
 */
private class Downloader(private val release: Release, private val folder: File) {
    class RemoteFile(val url: String, val local: File, val size: Long)

    @Volatile var cancelled = false

    /** The release's files and sizes, from the Hub's tree listing. */
    fun list(): List<RemoteFile> = listOf(release.graphs to "graphs", release.host to "host").flatMap { (path, into) ->
        val listing = JSONArray(get("https://huggingface.co/api/models/${release.repo}/tree/main/$path?recursive=1"))
        (0 until listing.length()).map { listing.getJSONObject(it) }
            .filter { it.getString("type") == "file" && !it.getString("path").endsWith("README.md") }
            .map {
                val remote = it.getString("path")
                RemoteFile(
                    "https://huggingface.co/${release.repo}/resolve/main/$remote",
                    File(folder, "$into/${remote.removePrefix("$path/")}"), it.getLong("size"),
                )
            }
    }

    fun has(file: RemoteFile) = file.local.isFile && file.local.length() == file.size

    fun fetch(files: List<RemoteFile>, progress: (Long) -> Unit) {
        var done = files.filter(::has).sumOf { it.size }
        progress(done)
        for (file in files.filterNot(::has)) {
            if (cancelled) throw IOException("cancelled")
            file.local.parentFile!!.mkdirs()
            val part = File(file.local.path + ".part")
            val conn = URL(file.url).openConnection() as HttpURLConnection
            conn.connectTimeout = 30_000
            conn.readTimeout = 60_000
            if (conn.responseCode != 200) throw IOException("The download of ${file.local.name} failed (HTTP ${conn.responseCode}). Try again.")
            var reported = done
            conn.inputStream.use { input ->
                part.outputStream().use { output ->
                    val buf = ByteArray(1 shl 16)
                    while (true) {
                        if (cancelled) throw IOException("cancelled")
                        val n = input.read(buf)
                        if (n < 0) break
                        output.write(buf, 0, n)
                        done += n
                        if (done - reported >= 4_000_000) {  // a few updates a second
                            reported = done
                            progress(done)
                        }
                    }
                }
            }
            if (part.length() != file.size) throw IOException("The download of ${file.local.name} was cut short. Try again.")
            if (!part.renameTo(file.local)) throw IOException("Could not save ${file.local.name}.")
            progress(done)
        }
    }

    private fun get(url: String): String {
        val conn = URL(url).openConnection() as HttpURLConnection
        conn.connectTimeout = 30_000
        conn.readTimeout = 60_000
        if (conn.responseCode != 200) throw IOException("The model list could not be read. Check the connection and try again.")
        return conn.inputStream.use { it.readBytes().toString(Charsets.UTF_8) }
    }
}
