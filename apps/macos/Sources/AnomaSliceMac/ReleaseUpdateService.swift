import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif

struct ReleaseUpdateResult {
    let latestVersion: String
    let releaseURL: URL
    let updateAvailable: Bool
}

enum ReleaseUpdateService {
    private static let latestAPI = URL(string: "https://api.github.com/repos/get1024/AnomaSlice/releases/latest")!
    static let releasesURL = URL(string: "https://github.com/get1024/AnomaSlice/releases")!
    static let currentVersion = Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String ?? "未知"

    enum CheckError: LocalizedError {
        case unknownCurrentVersion, invalidRelease, network

        var errorDescription: String? {
            switch self {
            case .unknownCurrentVersion: "无法识别当前版本。你仍可查看 GitHub 发布页。"
            case .invalidRelease: "无法识别 GitHub 上的正式版本。请稍后重试或查看发布页。"
            case .network: "暂时无法连接 GitHub 检查更新。请稍后重试。"
            }
        }
    }

    static func check(
        currentVersion: String = ReleaseUpdateService.currentVersion,
        session: URLSession = .shared
    ) async throws -> ReleaseUpdateResult {
        guard versionParts(currentVersion) != nil else { throw CheckError.unknownCurrentVersion }
        var request = URLRequest(url: latestAPI, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: 12)
        request.setValue("application/vnd.github+json", forHTTPHeaderField: "Accept")
        request.setValue("AnomaSlice/\(currentVersion)", forHTTPHeaderField: "User-Agent")

        let response: (Data, URLResponse)
        do {
            response = try await session.data(for: request)
        } catch {
            try Task.checkCancellation()
            throw CheckError.network
        }
        guard (response.1 as? HTTPURLResponse)?.statusCode == 200 else { throw CheckError.network }
        return try interpret(response.0, currentVersion: currentVersion)
    }

    static func interpret(_ data: Data, currentVersion: String) throws -> ReleaseUpdateResult {
        guard let current = versionParts(currentVersion) else { throw CheckError.unknownCurrentVersion }
        struct Release: Decodable {
            let tag_name: String
            let draft: Bool
            let prerelease: Bool
        }
        guard let release = try? JSONDecoder().decode(Release.self, from: data),
              !release.draft, !release.prerelease,
              let latest = versionParts(release.tag_name)
        else { throw CheckError.invalidRelease }
        let version = latest.map(String.init).joined(separator: ".")
        return ReleaseUpdateResult(
            latestVersion: version,
            releaseURL: releasesURL.appendingPathComponent("tag").appendingPathComponent(release.tag_name),
            updateAvailable: current.lexicographicallyPrecedes(latest)
        )
    }

    private static func versionParts(_ string: String) -> [Int]? {
        let version = string.hasPrefix("v") ? string.dropFirst() : string[...]
        let parts = version.split(separator: ".", omittingEmptySubsequences: false)
        guard parts.count == 3, parts.allSatisfy({ part in
            !part.isEmpty && part.utf8.allSatisfy { (48...57).contains($0) }
        }) else { return nil }
        let numbers = parts.compactMap { Int32($0).map(Int.init) }
        return numbers.count == 3 ? numbers : nil
    }
}
