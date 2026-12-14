import Foundation
import Observation

/// The models on this phone, and their download from Hugging Face.
///
/// A model is a folder in the app's Documents (Files › On My iPhone › Speech Live) with a
/// `config.json` and the files it names: the LM (MLX weights, or the Core ML models
/// `lm-trunk.mlmodelc`, or the chunks `lm_coreml.trunk` names, with `lm-embeddings.bin`, and
/// `lm-heads.mlmodelc` or, for a depformer model, `lm-depformer.mlmodelc` (or the chunks
/// `lm_coreml.depformer` names) with `lm-depformer-embeddings.bin`, and for a model with the
/// direction table `lm-direction.bin`), the tokenizer, Mimi and its compiled decoder
/// `mimi-decoder.mlmodelc`. A download writes a release folder there
/// file by file, so a folder counts only once every file is in place. The releases are the
/// Hub's `release/` folders with a `config.json` and `mimi-decoder.mlmodelc`, so a model
/// pushed there appears in the app without an update.
@MainActor @Observable
final class ModelStore {
    struct Model: Identifiable, Hashable {
        let url: URL
        let bytes: Int64
        var id: String { url.lastPathComponent }
        var name: String { url.lastPathComponent }
    }

    enum Download: Equatable {
        case running(done: Int64, total: Int64)
        case failed(String)
    }

    /// A model the app downloads: the folder `release/<name>` in the repo, `<name>` on the phone.
    struct Release: Identifiable, Hashable {
        let name: String
        let bytes: Int64
        var id: String { name }
        var size: String { ByteCountFormatter.string(fromByteCount: bytes, countStyle: .file) }
    }

    nonisolated static let repo = "huybik/hibiki-zero-vi-full-sft"

    /// "0.4 GB of 1.7 GB", or "Starting…" before the release's size is known.
    static func progressText(done: Int64, total: Int64) -> String {
        guard total > 0 else { return "Starting…" }
        let size = { ByteCountFormatter.string(fromByteCount: $0, countStyle: .file) }
        return "\(size(done)) of \(size(total))"
    }

    private(set) var models: [Model] = []
    /// The Hub's releases by name, from `loadReleases`; empty until it succeeds.
    private(set) var releases: [Release] = []
    /// Why the last `loadReleases` failed, if it did.
    private(set) var releasesError: String?
    /// The download under way or failed: one at a time.
    private(set) var downloads: [Release: Download] = [:]
    var selectedName: String? {
        didSet { UserDefaults.standard.set(selectedName, forKey: "model") }
    }
    var selected: Model? { models.first { $0.name == selectedName } }
    var isDownloading: Bool {
        downloads.values.contains { if case .running = $0 { true } else { false } }
    }

    private let documents = Platform.folder
    private var downloader: Downloader?

    init() {
        selectedName = UserDefaults.standard.string(forKey: "model")
        try? FileManager.default.createDirectory(at: documents, withIntermediateDirectories: true)
        // A download ends with the app (its session is not a background one) and leaves the
        // file it was on in tmp, up to the LM trunk's 0.74 GB: clear what an earlier run left.
        let tmp = FileManager.default.temporaryDirectory
        for file in (try? FileManager.default.contentsOfDirectory(at: tmp, includingPropertiesForKeys: nil)) ?? []
        where file.lastPathComponent.hasPrefix("CFNetworkDownload_") {
            try? FileManager.default.removeItem(at: file)
        }
        refresh()
    }

    func refresh() {
        let folders =
            (try? FileManager.default.contentsOfDirectory(
                at: documents, includingPropertiesForKeys: [.isDirectoryKey], options: .skipsHiddenFiles)) ?? []
        models = folders.compactMap { folder in
            guard let files = Self.requiredFiles(folder) else { return nil }
            let bytes = files.reduce(Int64(0)) { sum, file in
                sum + Int64((try? file.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0)
            }
            return Model(url: folder, bytes: bytes)
        }.sorted { $0.name < $1.name }
        // Pin the model in use, so a folder that arrives later is used only when tapped.
        if selected == nil { selectedName = models.first?.name }
    }

    /// Reads the releases from the Hub's listing of `release/`.
    func loadReleases() async {
        do {
            var bytes: [String: Int64] = [:]
            var parts: [String: Set<String>] = [:]
            for file in try await Self.listFiles("release") {
                let path = file.path.split(separator: "/").map(String.init)  // release/<name>/...
                guard path.count > 2 else { continue }
                bytes[path[1], default: 0] += file.size
                parts[path[1], default: []].insert(path[2])
            }
            releases = parts.filter { $0.value.isSuperset(of: ["config.json", "mimi-decoder.mlmodelc"]) }
                .keys.sorted().map { Release(name: $0, bytes: bytes[$0]!) }
            releasesError = nil
        } catch {
            releasesError = error.localizedDescription
        }
    }

    func delete(_ model: Model) {
        try? FileManager.default.removeItem(at: model.url)
        refresh()
    }

    /// The files a model folder needs, or nil if any is missing.
    static func requiredFiles(_ folder: URL) -> [URL]? {
        let configURL = folder.appending(path: "config.json")
        guard let data = try? Data(contentsOf: configURL),
            let config = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
            let tokenizer = config["tokenizer_name"] as? String
        else { return nil }
        let compiled = { (model: String) in
            ["model.mil", "coremldata.bin", "weights/weight.bin"].map { "\(model).mlmodelc/\($0)" }
        }
        // The LM: MLX weights (`moshi_name`), or Core ML models (`lm_coreml`).
        let lm: [String]
        if let weights = config["moshi_name"] as? String {
            lm = [weights]
        } else if let record = config["lm_coreml"] as? [String: Any] {
            let depformer = record["depformer"] as? [String] ?? ["lm-depformer"]
            let audio = config["audio_heads"] as? String == "parallel"
                ? compiled("lm-heads") : depformer.flatMap(compiled) + ["lm-depformer-embeddings.bin"]
            let trunk = record["trunk"] as? [String] ?? ["lm-trunk"]
            let direction = record["direction"] == nil ? [] : ["lm-direction.bin"]
            lm = trunk.flatMap(compiled) + ["lm-embeddings.bin"] + direction + audio
        } else {
            return nil
        }
        let mimi = config["mimi_name"] as? String ?? "mimi-pytorch-e351c8d8@125.safetensors"
        let names = lm + [tokenizer, mimi] + compiled("mimi-decoder")
        let files = [configURL] + names.map { folder.appending(path: $0) }
        return files.allSatisfy { FileManager.default.fileExists(atPath: $0.path) } ? files : nil
    }

    // MARK: Download

    func startDownload(_ release: Release) {
        guard downloader == nil else { return }
        downloads = [release: .running(done: 0, total: 0)]
        let downloader = Downloader(path: "release/\(release.name)", folder: documents.appending(path: release.name))
        self.downloader = downloader
        Task {
            do {
                let files = try await Self.listFiles(downloader.path)
                let total = files.reduce(0) { $0 + $1.size }
                let free = (try? self.documents.resourceValues(
                    forKeys: [.volumeAvailableCapacityForImportantUsageKey]).volumeAvailableCapacityForImportantUsage) ?? .max
                let missing = files.filter { !downloader.has($0) }
                let needed = missing.reduce(0) { $0 + $1.size }
                if needed + 500_000_000 > free {
                    throw DownloadError.noSpace(needed)
                }
                try await downloader.fetch(files, total: total) { done in
                    Task { @MainActor in
                        // A late update must not bring back a download that has ended.
                        if self.downloader === downloader {
                            self.downloads[release] = .running(done: done, total: total)
                        }
                    }
                }
                downloads[release] = nil
            } catch is CancellationError {
                downloads[release] = nil
            } catch {
                downloads[release] = .failed(error.localizedDescription)
            }
            self.downloader = nil
            refresh()
        }
    }

    func cancelDownload() {
        downloader?.cancel()
    }

    struct RemoteFile: Decodable {
        let path: String
        let size: Int64
        let type: String
    }

    /// The files and sizes under `path` in the repo, from the Hub's tree listing, page by page
    /// (its `Link` header names the next).
    private static func listFiles(_ path: String) async throws -> [RemoteFile] {
        var next = URL(string: "https://huggingface.co/api/models/\(repo)/tree/main/\(path)?recursive=1")
        var files: [RemoteFile] = []
        while let url = next {
            let (data, response) = try await URLSession.shared.data(from: url)
            guard let http = response as? HTTPURLResponse, http.statusCode == 200 else { throw DownloadError.listing }
            files += try JSONDecoder().decode([RemoteFile].self, from: data)
            next = (http.value(forHTTPHeaderField: "Link") ?? "").split(separator: ",")
                .first { $0.contains("rel=\"next\"") }
                .flatMap { $0.split(separator: ">").first?.split(separator: "<").last }
                .flatMap { URL(string: String($0)) }
        }
        return files.filter { $0.type == "file" && !$0.path.hasSuffix("README.md") }
    }
}

enum DownloadError: LocalizedError {
    case listing
    case noSpace(Int64)
    case http(Int, String)

    var errorDescription: String? {
        switch self {
        case .listing: "The model list could not be read. Check the connection and try again."
        case .noSpace(let bytes):
            "Free up \(ByteCountFormatter.string(fromByteCount: bytes + 500_000_000, countStyle: .file)) and try again."
        case .http(let code, let file): "The download of \(file) failed (HTTP \(code)). Try again."
        }
    }
}

/// Downloads a release's files one after another into its model folder, each to a temporary
/// file first and moved in place when complete. The folder is kept out of iCloud backups.
final class Downloader: NSObject, URLSessionDownloadDelegate, @unchecked Sendable {
    /// The release's folder in the repo.
    let path: String
    private let folder: URL
    private let lock = NSLock()
    private var session: URLSession!
    private var continuation: CheckedContinuation<Void, Error>?
    private var current: ModelStore.RemoteFile?
    private var written: Int64 = 0
    private var reported: Int64 = 0
    private var progress: ((Int64) -> Void)?
    private var isCancelled = false

    init(path: String, folder: URL) {
        self.path = path
        self.folder = folder
        super.init()
        let configuration = URLSessionConfiguration.default
        configuration.timeoutIntervalForRequest = 60
        session = URLSession(configuration: configuration, delegate: self, delegateQueue: nil)
    }

    func has(_ file: ModelStore.RemoteFile) -> Bool {
        let size = (try? folder.appending(path: relative(file)).resourceValues(forKeys: [.fileSizeKey]).fileSize)
        return size.map(Int64.init) == file.size
    }

    func fetch(_ files: [ModelStore.RemoteFile], total: Int64, progress: @escaping (Int64) -> Void) async throws {
        defer { session.finishTasksAndInvalidate() }
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        var backup = URLResourceValues()
        backup.isExcludedFromBackup = true
        var folder = self.folder
        try folder.setResourceValues(backup)
        self.progress = progress
        var done = files.filter(has).reduce(0) { $0 + $1.size }
        progress(done)
        // The config last: a folder counts as a model only once it has every file.
        let order = files.filter { !has($0) }.sorted {
            ($0.path.hasSuffix("config.json") ? 1 : 0) < ($1.path.hasSuffix("config.json") ? 1 : 0)
        }
        for file in order {
            if lock.withLock({ isCancelled }) { throw CancellationError() }
            lock.withLock {
                current = file
                written = done
            }
            let encoded = file.path.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? file.path
            guard let url = URL(string: "https://huggingface.co/\(ModelStore.repo)/resolve/main/\(encoded)") else {
                throw DownloadError.listing
            }
            try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
                lock.withLock { self.continuation = continuation }
                session.downloadTask(with: url).resume()
            }
            done += file.size
        }
    }

    func cancel() {
        lock.withLock { isCancelled = true }
        session.invalidateAndCancel()
    }

    private func relative(_ file: ModelStore.RemoteFile) -> String {
        String(file.path.dropFirst(path.count + 1))
    }

    private func finish(_ result: Result<Void, Error>) {
        let continuation = lock.withLock {
            defer { self.continuation = nil }
            return self.continuation
        }
        continuation?.resume(with: result)
    }

    func urlSession(
        _ session: URLSession, downloadTask: URLSessionDownloadTask, didWriteData bytesWritten: Int64,
        totalBytesWritten: Int64, totalBytesExpectedToWrite: Int64
    ) {
        let done: Int64? = lock.withLock {
            let done = written + totalBytesWritten
            guard done - reported >= 4_000_000 else { return nil }  // a few updates a second
            reported = done
            return done
        }
        if let done { progress?(done) }
    }

    func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask, didFinishDownloadingTo location: URL) {
        guard let file = lock.withLock({ current }) else { return }
        let status = (downloadTask.response as? HTTPURLResponse)?.statusCode ?? 0
        guard status == 200 else {
            finish(.failure(DownloadError.http(status, file.path)))
            return
        }
        do {
            let target = folder.appending(path: relative(file))
            try FileManager.default.createDirectory(
                at: target.deletingLastPathComponent(), withIntermediateDirectories: true)
            try? FileManager.default.removeItem(at: target)
            try FileManager.default.moveItem(at: location, to: target)
            finish(.success(()))
        } catch {
            finish(.failure(error))
        }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        guard let error else { return }
        finish(.failure(lock.withLock { isCancelled } ? CancellationError() : error))
    }
}
