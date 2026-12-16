import Foundation
import Metal

// Deterministic library lookup inside Bundle.module. SwiftPM bundles the
// build tool plugin's target-unique LEPSQCTCore.metallib as a resource;
// Xcode instead compiles the shaders into default.metallib itself.
enum MetalLibraryLoader {
    static func load(_ device: MTLDevice) throws -> MTLLibrary {
        // 1. SwiftPM build-tool plugin output embedded in Bundle.module
        if let url = Bundle.module.url(
            forResource: "LEPSQCTCore",
            withExtension: "metallib"
        ) {
            return try device.makeLibrary(URL: url)
        }

        // 2. Xcode-compiled default.metallib inside Bundle.module
        if let library = try? device.makeDefaultLibrary(bundle: Bundle.module) {
            return library
        }

        // 3. direct check for the plugin output at the bundle root
        let candidate = Bundle.module.bundleURL
            .appendingPathComponent("LEPSQCTCore.metallib")

        if FileManager.default.fileExists(atPath: candidate.path) {
            return try device.makeLibrary(URL: candidate)
        }

        throw LEPSQCTError.metalLibraryNotFound
    }
}
