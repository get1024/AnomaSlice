// Run with: swiftc apps/macos/Sources/AnomaSliceMac/ReleaseUpdateService.swift apps/macos/Tests/ReleaseUpdateServiceTests.swift -o /tmp/anoma-update-tests && /tmp/anoma-update-tests
import Foundation

@main
struct ReleaseUpdateServiceTests {
    static func main() async throws {
        for (latest, current, expected) in [
            ("v2.0.10", "2.0.9", true),
            ("v2.0.0", "2.0.0", false),
            ("v2.0.0", "2.0.1", false)
        ] {
            let data = Data("""
                {"tag_name":"\(latest)","draft":false,"prerelease":false,"html_url":"https://example.com/"}
                """.utf8)
            let result = try ReleaseUpdateService.interpret(data, currentVersion: current)
            precondition(result.updateAvailable == expected)
            precondition(result.latestVersion == String(latest.dropFirst()))
            precondition(result.releaseURL.absoluteString == "https://github.com/get1024/AnomaSlice/releases/tag/\(latest)")
        }
        for payload in [
            #"{"tag_name":"v2.1.0","draft":true,"prerelease":false}"#,
            #"{"tag_name":"v2.1.0","draft":false,"prerelease":true}"#,
            #"{"tag_name":"v2.1.0-rc.1","draft":false,"prerelease":false}"#,
            #"{"tag_name":"v2.1.0"}"#,
            "invalid"
        ] {
            do {
                _ = try ReleaseUpdateService.interpret(Data(payload.utf8), currentVersion: "2.0.0")
                fatalError("Unexpectedly accepted unsupported payload: \(payload)")
            } catch ReleaseUpdateService.CheckError.invalidRelease {
                continue
            }
        }
        let asset = UpdateAsset(asset_name: "test.pkg", url: "", size: 3,
                                sha256: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
        for value in ["abc", "abd", "ab", "abcd"] {
            let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
            defer { try? FileManager.default.removeItem(at: url) }
            let stream = AsyncStream<UInt8> { stream in
                for byte in value.utf8 { stream.yield(byte) }
                stream.finish()
            }
            do {
                try await ReleaseUpdateService.writeVerified(stream, to: url, asset: asset) { _ in }
                let contents = try Data(contentsOf: url)
                precondition(value == "abc" && contents == Data("abc".utf8))
            } catch ReleaseUpdateService.CheckError.verification {
                precondition(value != "abc")
            }
        }
        print("12 update checks passed")
    }
}
