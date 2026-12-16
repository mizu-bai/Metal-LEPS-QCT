// swift-tools-version: 6.1
// The swift-tools-version declares the minimum version of Swift required to build this package.

import PackageDescription

let package = Package(
    name: "Metal-LEPS-QCT",
    platforms: [
        .macOS(.v13)  // Swift Charts
    ],
    products: [
        .library(
            name: "LEPSQCTCore",
            targets: ["LEPSQCTCore"]
        )
    ],
    targets: [
        // Targets are the basic building blocks of a package, defining a module or a test suite.
        .plugin(
            name: "MetalCompilePlugin",
            capability: .buildTool()
        ),
        .target(
            name: "LEPSQCTCore",
            resources: [
                .process("LEPSPotential.metal"),
                .process("Kernels.metal"),
            ],
            plugins: [
                .plugin(name: "MetalCompilePlugin")
            ]
        ),
        .executableTarget(
            name: "Metal-LEPS-QCT",
            dependencies: ["LEPSQCTCore"]
        ),
        .executableTarget(
            name: "PlotTool",
            dependencies: ["LEPSQCTCore"]
        ),
        .testTarget(
            name: "Metal-LEPS-QCTTests",
            dependencies: ["LEPSQCTCore"]
        )
    ]
)
