using System.Net.Http.Headers;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Security.Cryptography;
using System.Diagnostics;

namespace AnomaSlice.Interop;

public sealed record ReleaseUpdateResult(string LatestVersion, Uri ReleaseUri, bool UpdateAvailable,
    JsonElement Metadata, string Notes);

public sealed record UpdateAsset(
    [property: JsonPropertyName("asset_name")] string Name,
    [property: JsonPropertyName("url")] string Url,
    [property: JsonPropertyName("size")] long Size,
    [property: JsonPropertyName("sha256")] string Sha256);

public static class ReleaseUpdateService
{
    private static readonly Uri LatestApi = new("https://api.github.com/repos/get1024/AnomaSlice/releases/latest");
    public static Uri ReleasesUri { get; } = new("https://github.com/get1024/AnomaSlice/releases");
    public static string CurrentVersion { get; } = typeof(ReleaseUpdateService).Assembly.GetName().Version?.ToString(3) ?? "未知";
    private static readonly HttpClient Client = new() { Timeout = TimeSpan.FromSeconds(12) };

    public static async Task<ReleaseUpdateResult> CheckAsync(CancellationToken cancellationToken = default)
    {
        if (!TryVersion(CurrentVersion, out _))
            throw new InvalidOperationException("无法识别当前版本。你仍可查看 GitHub 发布页。");

        using var request = new HttpRequestMessage(HttpMethod.Get, LatestApi);
        request.Headers.Accept.ParseAdd("application/vnd.github+json");
        request.Headers.UserAgent.ParseAdd($"AnomaSlice/{CurrentVersion}");
        request.Headers.CacheControl = new CacheControlHeaderValue { NoCache = true };
        string payload;
        try
        {
            using var response = await Client.SendAsync(request, cancellationToken).ConfigureAwait(false);
            response.EnsureSuccessStatusCode();
            payload = await response.Content.ReadAsStringAsync(cancellationToken).ConfigureAwait(false);
        }
        catch (Exception ex) when (ex is HttpRequestException or OperationCanceledException)
        {
            cancellationToken.ThrowIfCancellationRequested();
            throw new InvalidOperationException("暂时无法连接 GitHub 检查更新。请稍后重试。", ex);
        }
        return Interpret(payload, CurrentVersion);
    }

    public static ReleaseUpdateResult Interpret(string payload, string currentVersion)
    {
        if (!TryVersion(currentVersion, out var current))
            throw new InvalidOperationException("无法识别当前版本。你仍可查看 GitHub 发布页。");
        try
        {
            using var document = JsonDocument.Parse(payload);
            var root = document.RootElement;
            if (root.ValueKind == JsonValueKind.Object
                && root.TryGetProperty("draft", out var draft) && draft.ValueKind == JsonValueKind.False
                && root.TryGetProperty("prerelease", out var prerelease) && prerelease.ValueKind == JsonValueKind.False
                && root.TryGetProperty("tag_name", out var tag) && tag.ValueKind == JsonValueKind.String
                && TryVersion(tag.GetString()!, out var latest))
            {
                return new ReleaseUpdateResult(latest!.ToString(3),
                    new Uri($"{ReleasesUri}/tag/{tag.GetString()}"), latest.CompareTo(current) > 0,
                    root.Clone(), root.TryGetProperty("body", out var body) && body.ValueKind == JsonValueKind.String
                        ? body.GetString()!.Split("### 下载与升级")[0].Trim() : "");
            }
        }
        catch (JsonException ex)
        {
            throw new InvalidOperationException("无法识别 GitHub 上的正式版本。请稍后重试或查看发布页。", ex);
        }
        throw new InvalidOperationException("无法识别 GitHub 上的正式版本。请稍后重试或查看发布页。");
    }

    public static async Task<string> DownloadAsync(UpdateAsset asset, IProgress<int> progress, CancellationToken token)
    {
        using var request = new HttpRequestMessage(HttpMethod.Get, asset.Url);
        request.Headers.UserAgent.ParseAdd($"AnomaSlice/{CurrentVersion}");
        using var response = await Client.SendAsync(request, HttpCompletionOption.ResponseHeadersRead, token).ConfigureAwait(false);
        response.EnsureSuccessStatusCode();
        if (response.RequestMessage?.RequestUri?.Scheme != Uri.UriSchemeHttps)
            throw new InvalidDataException("更新地址无效。");
        await using var stream = await response.Content.ReadAsStreamAsync(token).ConfigureAwait(false);
        var dir = Directory.CreateDirectory(Path.Combine(UpdateCache, Guid.NewGuid().ToString("N")));
        var path = Path.Combine(dir.FullName, asset.Name);
        try
        {
            await using var output = new FileStream(path, FileMode.CreateNew, FileAccess.Write, FileShare.None, 81920, true);
            await CopyVerifiedAsync(stream, output, asset, progress, token).ConfigureAwait(false);
            return path;
        }
        catch
        {
            RemoveDownload(path);
            throw;
        }
    }

    public static async Task CopyVerifiedAsync(Stream input, Stream output, UpdateAsset asset, IProgress<int> progress, CancellationToken token)
    {
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        var buffer = new byte[81920];
        long total = 0;
        int lastPercent = -1;
        using var timeout = CancellationTokenSource.CreateLinkedTokenSource(token);
        while (true)
        {
            timeout.CancelAfter(TimeSpan.FromSeconds(60));
            var count = await input.ReadAsync(buffer, timeout.Token).ConfigureAwait(false);
            if (count == 0) break;
            total += count;
            if (total > asset.Size) throw new InvalidDataException("安装包大小不符。");
            hash.AppendData(buffer, 0, count);
            await output.WriteAsync(buffer.AsMemory(0, count), token).ConfigureAwait(false);
            int percent = (int)(100 * total / asset.Size);
            if (percent != lastPercent) progress.Report(lastPercent = percent);
        }
        token.ThrowIfCancellationRequested();
        if (total != asset.Size || !Convert.ToHexString(hash.GetHashAndReset()).Equals(asset.Sha256, StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("安装包大小或 SHA-256 校验失败，已停止更新。");
    }

    private static string UpdateCache => Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "AnomaSlice", "Updates");

    public static void CleanupPreviousInstaller(string? cacheId)
    {
        if (Guid.TryParseExact(cacheId, "N", out var id))
            RemoveDownload(Path.Combine(UpdateCache, id.ToString("N"), "AnomaSlice-Windows-x64-Setup.exe"));
    }

    public static void RemoveDownload(string path)
    {
        try
        {
            File.Delete(path);
            Directory.Delete(Path.GetDirectoryName(path)!);
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException) { }
    }

    public static void LaunchInstaller(string path)
    {
        var start = new ProcessStartInfo(path) { UseShellExecute = true };
        start.ArgumentList.Add("/SILENT");
        start.ArgumentList.Add("/NORESTART");
        start.ArgumentList.Add("/NOCLOSEAPPLICATIONS");
        start.ArgumentList.Add("/DIR=" + Path.TrimEndingDirectorySeparator(AppContext.BaseDirectory));
        start.ArgumentList.Add("/ANOMAUPDATE=" + Environment.ProcessId);
        start.ArgumentList.Add("/ANOMACACHE=" + Directory.GetParent(path)!.Name);
        using var installer = Process.Start(start) ?? throw new InvalidOperationException("未能启动安装程序。");
    }

    private static bool TryVersion(string value, out Version? version)
    {
        version = null;
        var normalized = value.StartsWith('v') ? value[1..] : value;
        var parts = normalized.Split('.');
        return parts.Length == 3
            && parts.All(part => part.Length > 0 && part.All(c => c is >= '0' and <= '9'))
            && Version.TryParse(normalized, out version);
    }
}
