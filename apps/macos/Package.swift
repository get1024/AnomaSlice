// swift-tools-version: 5.10
import PackageDescription

let package = Package(
    name: "AnomaSliceMac",
    platforms: [
        .macOS(.v14)
    ],
    products: [
        .executable(name: "AnomaSlice", targets: ["AnomaSliceMac"])
    ],
    targets: [
        .target(
            name: "CAnomaSliceFFI",
            path: "Sources/CAnomaSliceFFI",
            publicHeadersPath: "include"
        ),
        .executableTarget(
            name: "AnomaSliceMac",
            dependencies: ["CAnomaSliceFFI"],
            path: "Sources/AnomaSliceMac",
            linkerSettings: [
                .unsafeFlags(["-L.rust-lib", "-L../../target/release"]),
                .linkedLibrary("anomaslice_ffi"),
                .linkedFramework("AppKit"),
                .linkedFramework("CoreGraphics"),
                .linkedFramework("QuartzCore")
            ]
        )
    ]
)
