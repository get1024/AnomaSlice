import Foundation
import CryptoKit
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif

struct ReleaseUpdateResult {
    let latestVersion: String
    let releaseURL: URL
    let updateAvailable: Bool
    let metadata: Data
    let notes: String
}

struct UpdateAsset: Decodable {
    let asset_name: String
    let url: String
    let size: Int64
    let sha256: String
}

enum ReleaseUpdateService {
    private static let latestAPI = URL(string: "https://api.github.com/repos/get1024/AnomaSlice/releases/latest")!
    static let releasesURL = URL(string: "https://github.com/get1024/AnomaSlice/releases")!
    static let currentVersion = Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String ?? "未知"

    enum CheckError: LocalizedError {
        case unknownCurrentVersion, invalidRelease, network, verification

        var errorDescription: String? {
            switch self {
            case .unknownCurrentVersion: "无法识别当前版本。你仍可查看 GitHub 发布页。"
            case .invalidRelease: "无法识别 GitHub 上的正式版本。请稍后重试或查看发布页。"
            case .verification: "安装包大小或 SHA-256 校验失败，已停止更新。"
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
            let body: String?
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
            updateAvailable: current.lexicographicallyPrecedes(latest),
            metadata: data,
            notes: release.body?.components(separatedBy: "### 下载与升级").first?
                .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        )
    }

    static func download(_ asset: UpdateAsset, progress: @escaping @MainActor (Double) -> Void) async throws -> URL {
        guard let url = URL(string: asset.url), url.scheme == "https" else { throw CheckError.invalidRelease }
        var request = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: 60)
        request.setValue("AnomaSlice/\(currentVersion)", forHTTPHeaderField: "User-Agent")
        let (bytes, response) = try await URLSession.shared.bytes(for: request)
        guard (response as? HTTPURLResponse)?.statusCode == 200, response.url?.scheme == "https" else {
            throw CheckError.network
        }
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("AnomaSlice-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false,
                                                attributes: [.posixPermissions: 0o700])
        let file = directory.appendingPathComponent(asset.asset_name)
        do {
            try await writeVerified(bytes, to: file, asset: asset, progress: progress)
            return file
        } catch {
            try? FileManager.default.removeItem(at: directory)
            throw error
        }
    }

    static func writeVerified<S: AsyncSequence>(_ bytes: S, to file: URL, asset: UpdateAsset,
                                                progress: @escaping @MainActor (Double) -> Void) async throws where S.Element == UInt8 {
        try Data().write(to: file, options: .withoutOverwriting)
        let output = try FileHandle(forWritingTo: file)
        defer { try? output.close() }
        var digest = SHA256()
        var total: Int64 = 0
        var chunk = Data()
        for try await byte in bytes {
            total += 1
            guard total <= asset.size else { throw CheckError.verification }
            chunk.append(byte)
            if chunk.count == 65536 || total == asset.size {
                try Task.checkCancellation()
                digest.update(data: chunk)
                try output.write(contentsOf: chunk)
                chunk.removeAll(keepingCapacity: true)
                await progress(Double(total) / Double(asset.size))
            }
        }
        try Task.checkCancellation()
        let actual = digest.finalize().map { String(format: "%02x", $0) }.joined()
        guard total == asset.size, actual == asset.sha256 else { throw CheckError.verification }
        try output.synchronize()
    }

    // Wait outside the app bundle so Installer can replace it. Pass all paths as positional arguments.
    static func launchInstaller(_ package: URL, asset: UpdateAsset, version: String) throws {
        let helper = Process()
        helper.executableURL = URL(fileURLWithPath: "/bin/sh")
        helper.currentDirectoryURL = package.deletingLastPathComponent()
        helper.arguments = ["-c", #"""
            while kill -0 "$1" 2>/dev/null; do /bin/sleep 0.2; done
            digest=$(/usr/bin/shasum -a 256 < "$2")
            if [ "${digest%% *}" = "$3" ]; then
                /usr/bin/open -W -n -a /System/Library/CoreServices/Installer.app "$2"
            fi
            /bin/rm -f "$2"
            folder=$PWD
            cd /
            /bin/rmdir "$folder"
            app=/Applications/AnomaSlice.app
            installed=$(/usr/libexec/PlistBuddy -c 'Print :CFBundleShortVersionString' "$app/Contents/Info.plist")
            if [ "$installed" = "$4" ]; then
                /usr/bin/open "$app"
            else
                /usr/bin/open "$5" --args --update-incomplete
            fi
            """#, "AnomaSlice", String(ProcessInfo.processInfo.processIdentifier), package.path,
            asset.sha256, version, Bundle.main.bundleURL.path]
        try helper.run()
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
