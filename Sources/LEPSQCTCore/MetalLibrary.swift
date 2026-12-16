import Foundation
import Metal

// SwiftPM only copies the raw .metal sources into the module bundle, so on
// plain `swift build` runs the compiled library comes from the build tool
// plugin's work directory instead; Xcode compiles the shaders into the
// module bundle itself, which takes precedence.
enum MetalLibraryLoader {
    static func load(_ device: MTLDevice) throws -> MTLLibrary {
        if let library = try? device.makeDefaultLibrary(bundle: Bundle.module) {
            return library
        }

        let bundleDirectory = Bundle.module.bundleURL.deletingLastPathComponent()

        let entries = (try? FileManager.default.contentsOfDirectory(
            at: bundleDirectory,
            includingPropertiesForKeys: [.isDirectoryKey]
        )) ?? []

        for entry in entries {
            let candidate = entry.appendingPathComponent("default.metallib")

            if FileManager.default.fileExists(atPath: candidate.path) {
                return try device.makeLibrary(URL: candidate)
            }
        }

        throw MetalLibraryError.missing
    }
}

enum MetalLibraryError: Error {
    case missing
}
