import Foundation

extension InferenceController {
    /// The checkout this app runs: the first directory holding `inference/translate/main.py` and
    /// `inference/core/`, walking up from the current directory, then from the app's bundle.
    static func findRepositoryRoot() -> URL? {
        let fileManager = FileManager.default
        let starts = [
            URL(fileURLWithPath: fileManager.currentDirectoryPath, isDirectory: true),
            Bundle.main.bundleURL,
        ]
        for start in starts {
            var candidate = start
            for _ in 0..<8 {
                let main = candidate.appendingPathComponent("inference/translate/main.py")
                let runtime = candidate.appendingPathComponent(
                    "inference/core", isDirectory: true
                )
                var isDirectory: ObjCBool = false
                if fileManager.fileExists(atPath: main.path),
                   fileManager.fileExists(atPath: runtime.path, isDirectory: &isDirectory),
                   isDirectory.boolValue {
                    return candidate
                }
                candidate.deleteLastPathComponent()
            }
        }
        return nil
    }
}
