// StreamTuning.swift — per-model expert-streaming settings measured on this machine.
//
// The best slot count and prefetch shape differ by model (K2.6 routes 8 of 384 experts,
// DeepSeek V4.1 6 of 384, and their experts differ in size). `scripts/autotune.py` tries
// settings on a model and saves the fastest to ~/.swiftlm/stream-tuning/<key>.json:
//
//     {"env": {"MLX_MOE_CACHE_SLOTS": "16", "MLX_MOE_PREFETCH_TOPK": "6"}, ...}
//
// With --stream-experts the server applies that file before loading. A variable already
// set in the environment wins, so a manual override still works. An optional
// "prefill_size" sets the prompt chunk size when --prefill-size isn't given.

import Foundation

enum StreamTuning {
    /// The streaming variables a tuning file may set; anything else in it is ignored.
    static let tunableKeys: Set<String> = [
        "MLX_MOE_CACHE_SLOTS", "MLX_MOE_PREFETCH_TOPK", "MLX_MOE_PREFETCH_DEPTH",
        "MLX_MOE_PREFETCH_MIN_LAYER",
        // Run-ahead decode, per model: it helps DeepSeek V4.1 (~+25%), not GLM-5.3.
        // Set by hand; autotune.py keeps it.
        "MLX_MOE_RUN_AHEAD",
    ]

    static var defaultDirectory: URL {
        FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".swiftlm/stream-tuning")
    }

    /// The tuning file for a model directory: its real path with "/" as "_", so a
    /// symlinked path (~/stream) finds the same file. `scripts/autotune.py` matches this.
    /// When no file exists under the real path, the path as given is tried too, so a
    /// model folder replaced by a symlink to another drive keeps its tuning.
    static func file(for modelDirectory: URL, in directory: URL = defaultDirectory) -> URL {
        func named(_ url: URL) -> URL {
            let key = url.standardizedFileURL.path.split(separator: "/").joined(separator: "_")
            return directory.appendingPathComponent("\(key).json")
        }
        let real = named(modelDirectory.resolvingSymlinksInPath())
        let given = named(modelDirectory)
        let exists = { (url: URL) in FileManager.default.fileExists(atPath: url.path) }
        return !exists(real) && exists(given) ? given : real
    }

    /// The tuning file's contents, or nil when there is none or it can't be read.
    private static func load(for modelDirectory: URL, in directory: URL) -> [String: Any]? {
        let url = file(for: modelDirectory, in: directory)
        guard let data = try? Data(contentsOf: url) else { return nil }
        guard let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            print("[SwiftLM] ⚠️  Ignoring unreadable stream tuning file \(url.path)")
            return nil
        }
        return json
    }

    /// The tuned prompt chunk size for `modelDirectory`, if the file sets a positive one.
    static func prefillSize(for modelDirectory: URL, in directory: URL = defaultDirectory) -> Int? {
        guard let n = load(for: modelDirectory, in: directory)?["prefill_size"] as? Int, n > 0
        else { return nil }
        return n
    }

    /// The tuned variables for `modelDirectory` that `environment` doesn't already set.
    /// Empty when there is no tuning file or it can't be read.
    static func settings(
        for modelDirectory: URL, environment: [String: String],
        in directory: URL = defaultDirectory
    ) -> [String: String] {
        guard let env = load(for: modelDirectory, in: directory)?["env"] as? [String: Any]
        else { return [:] }
        var result: [String: String] = [:]
        for (key, value) in env where tunableKeys.contains(key) && environment[key] == nil {
            switch value {
            case let s as String: result[key] = s
            case let n as NSNumber: result[key] = n.stringValue
            default: continue
            }
        }
        return result
    }

    /// Sets the tuned variables for `modelDirectory`. Must run before the model loads,
    /// because the streaming layers read these once.
    static func apply(modelDirectory: URL) {
        let tuned = settings(for: modelDirectory, environment: ProcessInfo.processInfo.environment)
        guard !tuned.isEmpty else { return }
        for (key, value) in tuned { setenv(key, value, 0) }
        let summary = tuned.sorted { $0.key < $1.key }.map { "\($0.key)=\($0.value)" }
        print("[SwiftLM] Stream tuning: \(summary.joined(separator: " ")) (from \(file(for: modelDirectory).path))")
    }
}
