import Foundation
import PackagePlugin

// Compiles the target's .metal sources into a target-unique metallib for
// plain `swift build` runs. SwiftPM itself only copies the raw .metal sources
// into the resource bundle, so without this plugin the compiled library would
// be missing and loading from Bundle.module would fail. The target-unique
// name avoids collisions with another target's default.metallib. Xcode
// compiles shaders on its own and does not need this plugin's output.
@main
struct MetalCompilePlugin: BuildToolPlugin {
    func createBuildCommands(context: PluginContext, target: Target) throws -> [Command] {
        guard let target = target as? SourceModuleTarget else { return [] }

        let entries = (try? FileManager.default.contentsOfDirectory(
            at: target.directoryURL,
            includingPropertiesForKeys: nil
        )) ?? []

        let metalSources = entries
            .filter { $0.pathExtension == "metal" }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }

        guard !metalSources.isEmpty else { return [] }

        // headers participate in compilation; listing them as inputs makes
        // the shaders rebuild when they change
        let headers = entries
            .filter { $0.pathExtension == "h" }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }

        let workDirectory = context.pluginWorkDirectoryURL

        var commands: [Command] = []
        var airFiles: [URL] = []

        for source in metalSources {
            let air = workDirectory.appendingPathComponent(
                source.deletingPathExtension().lastPathComponent + ".air"
            )

            airFiles.append(air)

            commands.append(
                .buildCommand(
                    displayName: "Compiling \(source.lastPathComponent)",
                    executable: URL(fileURLWithPath: "/usr/bin/xcrun"),
                    arguments: [
                        "-sdk", "macosx", "metal", "-c",
                        source.path,
                        "-I", target.directoryURL.path,
                        "-o", air.path,
                    ],
                    environment: [:],
                    inputFiles: [source] + headers,
                    outputFiles: [air]
                )
            )
        }

        let library = workDirectory.appendingPathComponent("\(target.name).metallib")

        commands.append(
            .buildCommand(
                displayName: "Archiving \(target.name).metallib",
                executable: URL(fileURLWithPath: "/usr/bin/xcrun"),
                arguments:
                    ["-sdk", "macosx", "metallib"]
                    + airFiles.map(\.path)
                    + ["-o", library.path],
                environment: [:],
                inputFiles: airFiles,
                outputFiles: [library]
            )
        )

        return commands
    }
}
