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
import org.json.JSONObject
import java.io.File
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL
import kotlin.concurrent.thread

/** A Snapdragon chip the graphs are built for: its folder in each release, and its name. */
class Chip(val folder: String, val name: String)

/**
 * A model the app downloads: the folder `release/<name>` in [ModelStore.REPO] with its host files
 * (`host/`: the embedding tables, the vocabulary, the stream's start and model.json, which
 * describes it to the engine) and its graphs per chip (`<chip folder>/`: QNN context binaries,
 * compiled for that chip's NPU), [bytes] for this phone's chip. On the phone it is the folder
 * `Android/data/com.huybik.speechlive/files/models/<name>` with `graphs/` and `host/`.
 */
data class Release(val name: String, val bytes: Long) {
    val size: String get() = gb(bytes)
}

/** host/model.json as the app reads it: the model's graphs, and which process runs each. */
class ModelSpec(val processes: List<List<String>>) {
    val graphs: List<String> get() = processes.flatten()

    companion object {
        /** The folder's spec, or null if it has none (yet). */
        fun read(dir: File): ModelSpec? {
            val file = File(dir, "host/model.json")
            if (!file.isFile) return null
            val p = JSONObject(file.readText()).getJSONArray("processes")
            return ModelSpec((0 until p.length()).map { i -> p.getJSONArray(i).let { a -> (0 until a.length()).map(a::getString) } })
        }
    }
}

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
        const val REPO = "huybik/hibiki-zero-vi-full-sft"

        /** By Build.SOC_MODEL: the chips the graphs are built for. */
        val chips = mapOf(
            "SM8450" to Chip("8-gen1", "Snapdragon 8 Gen 1"),
            "SM8650" to Chip("8-gen3", "Snapdragon 8 Gen 3"),
            "SM8750" to Chip("8-elite", "Snapdragon 8 Elite"),
            "SM8850" to Chip("8-elite-gen5", "Snapdragon 8 Elite Gen 5"),
        )

        val HOST = listOf("model.json", "emb_audio.f16", "emb_text.f16", "emb_dep_text.f16", "prefix.bin", "vocab.txt")

        /** Every file the engine reads, or null if any is missing. */
        fun requiredFiles(dir: File): List<File>? {
            val spec = ModelSpec.read(dir) ?: return null
            val files = spec.graphs.flatMap { listOf(File(dir, "graphs/$it/model.onnx"), File(dir, "graphs/$it/model.bin")) } +
                HOST.map { File(dir, "host/$it") }
            return if (files.all { it.isFile }) files else null
        }
    }

    /** This phone's chip, as Android names it (e.g. SM8450), and the graphs' chip it is, if any. */
    val soc: String = Build.SOC_MODEL
    val chip: Chip? = chips[soc]

    /** Android/data/<app>/files/models: model folders can be copied in over USB too. */
    val root = File(context.getExternalFilesDir(null), "models").apply { mkdirs() }
    private val prefs = context.getSharedPreferences("models", Context.MODE_PRIVATE)
    private val main = Handler(Looper.getMainLooper())
    private var downloader: Downloader? = null

    var models by mutableStateOf<List<Model>>(emptyList())
        private set
    /** The download under way or failed: one at a time. */
    val downloads = mutableStateMapOf<String, Download>()
    /** The Hub's releases for this phone's chip, from [loadReleases]; empty until it succeeds. */
    var releases by mutableStateOf<List<Release>>(emptyList())
        private set
    /** Why the last [loadReleases] failed, if it did. */
    var releasesError by mutableStateOf<String?>(null)
        private set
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

    /**
     * Reads the releases from the Hub's listing of `release/`: the folders with `host/model.json`
     * and graphs for this phone's chip, so a model pushed there appears without an app update.
     */
    fun loadReleases() {
        val chip = chip ?: return
        thread(name = "releases") {
            val result = runCatching {
                val bytes = HashMap<String, Long>()
                val parts = HashMap<String, MutableSet<String>>()
                for (file in listFiles("release")) {
                    val path = file.path.split("/")  // release/<name>/<part>/...
                    if (path.size < 4 || (path[2] != "host" && path[2] != chip.folder)) continue
                    bytes[path[1]] = (bytes[path[1]] ?: 0) + file.size
                    parts.getOrPut(path[1]) { mutableSetOf() }.add(if (path[2] == "host") "host/${path[3]}" else path[2])
                }
                parts.filterValues { "host/model.json" in it && chip.folder in it }.keys.sorted().map { Release(it, bytes.getValue(it)) }
            }
            main.post {
                result.onSuccess { releases = it; releasesError = null }
                    .onFailure { releasesError = it.message ?: it.toString() }
            }
        }
    }

    fun delete(model: Model) {
        model.dir.deleteRecursively()
        refresh()
    }

    fun startDownload(release: Release) {
        if (downloader != null) return
        downloads.clear()
        downloads[release.name] = Download.Running(0, 0)
        val d = Downloader(release, chip!!, File(root, release.name))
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
private class Downloader(private val release: Release, private val chip: Chip, private val folder: File) {
    class RemoteFile(val url: String, val local: File, val size: Long)

    @Volatile var cancelled = false

    /** The release's host files and this chip's graphs, with their sizes. */
    fun list(): List<RemoteFile> = listOf("host" to "host", chip.folder to "graphs").flatMap { (part, into) ->
        val path = "release/${release.name}/$part"
        listFiles(path).map {
            RemoteFile("https://huggingface.co/${ModelStore.REPO}/resolve/main/${it.path}", File(folder, "$into/${it.path.removePrefix("$path/")}"), it.size)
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
}

private class HubFile(val path: String, val size: Long)

/**
 * The files and sizes under [path] in [ModelStore.REPO], from the Hub's tree listing, page by page
 * (its `Link` header names the next).
 */
private fun listFiles(path: String): List<HubFile> {
    val files = ArrayList<HubFile>()
    var next: String? = "https://huggingface.co/api/models/${ModelStore.REPO}/tree/main/$path?recursive=1"
    while (next != null) {
        val listing = try {
            val conn = URL(next).openConnection() as HttpURLConnection
            conn.connectTimeout = 30_000
            conn.readTimeout = 60_000
            if (conn.responseCode != 200) throw IOException("HTTP ${conn.responseCode}")
            next = conn.getHeaderField("Link")?.split(",")?.firstOrNull { "rel=\"next\"" in it }
                ?.substringAfter("<")?.substringBefore(">")
            JSONArray(conn.inputStream.use { it.readBytes().toString(Charsets.UTF_8) })
        } catch (e: IOException) {
            throw IOException("The model list could not be read. Check the connection and try again.", e)
        }
        for (i in 0 until listing.length()) {
            val f = listing.getJSONObject(i)
            if (f.getString("type") == "file" && !f.getString("path").endsWith("README.md")) files.add(HubFile(f.getString("path"), f.getLong("size")))
        }
    }
    return files
}
