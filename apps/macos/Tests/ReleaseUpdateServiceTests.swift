// Run with: swiftc apps/macos/Sources/AnomaSliceMac/ReleaseUpdateService.swift apps/macos/Tests/ReleaseUpdateServiceTests.swift -o /tmp/anoma-update-tests && /tmp/anoma-update-tests
import Foundation

@main
struct ReleaseUpdateServiceTests {
    static func main() throws {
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
        print("8 release checks passed")
    }
}
