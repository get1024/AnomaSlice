using System.Net.Http.Headers;
using System.Text.Json;

namespace AnomaSlice.Interop;

public sealed record ReleaseUpdateResult(string LatestVersion, Uri ReleaseUri, bool UpdateAvailable);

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
                    new Uri($"{ReleasesUri}/tag/{tag.GetString()}"), latest.CompareTo(current) > 0);
            }
        }
        catch (JsonException ex)
        {
            throw new InvalidOperationException("无法识别 GitHub 上的正式版本。请稍后重试或查看发布页。", ex);
        }
        throw new InvalidOperationException("无法识别 GitHub 上的正式版本。请稍后重试或查看发布页。");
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
