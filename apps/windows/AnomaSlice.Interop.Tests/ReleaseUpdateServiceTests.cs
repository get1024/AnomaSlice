using AnomaSlice.Interop;
using Xunit;

public sealed class ReleaseUpdateServiceTests
{
    [Theory]
    [InlineData("v2.0.10", "2.0.9", true)]
    [InlineData("v2.0.0", "2.0.0", false)]
    [InlineData("v2.0.0", "2.0.1", false)]
    public void StableReleaseComparisonIsNumeric(string tag, string current, bool updateAvailable)
    {
        var payload = $$"""{"tag_name":"{{tag}}","draft":false,"prerelease":false,"html_url":"https://example.com/"}""";
        var result = ReleaseUpdateService.Interpret(payload, current);
        Assert.Equal(tag[1..], result.LatestVersion);
        Assert.Equal($"https://github.com/get1024/AnomaSlice/releases/tag/{tag}", result.ReleaseUri.ToString());
        Assert.Equal(updateAvailable, result.UpdateAvailable);
    }

    [Theory]
    [InlineData("""{"tag_name":"v2.1.0","draft":true,"prerelease":false}""")]
    [InlineData("""{"tag_name":"v2.1.0","draft":false,"prerelease":true}""")]
    [InlineData("""{"tag_name":"v2.1.0-rc.1","draft":false,"prerelease":false}""")]
    [InlineData("""{"tag_name":"v2.1.0"}""")]
    [InlineData("invalid")]
    public void InvalidOrUnstablePayloadIsNotReportedAsUpToDate(string payload)
    {
        Assert.Throws<InvalidOperationException>(() => ReleaseUpdateService.Interpret(payload, "2.0.0"));
    }

    [Fact]
    public void SelectsOnlyVerifiedWindowsAssetThroughNativeBridge()
    {
        const string name = "AnomaSlice-Windows-x64-Setup.exe";
        var payload = $$"""
            {"tag_name":"v2.999.0","draft":false,"prerelease":false,"body":"Notes","assets":[
              {"name":"{{name}}","state":"uploaded","size":3,"digest":"sha256:{{new string('a', 64)}}",
               "browser_download_url":"https://github.com/get1024/AnomaSlice/releases/download/v2.999.0/{{name}}"}
            ]}
            """;
        using var engine = new AnomaEngineSession();
        var release = ReleaseUpdateService.Interpret(payload, "2.0.2");
        Assert.Equal("Notes", release.Notes);
        var asset = engine.SelectUpdate(release);
        Assert.Equal(name, asset.Name);
        Assert.Equal(3, asset.Size);
        foreach (var invalid in new[] { payload.Replace("github.com", "example.com"), payload.Replace("sha256:", "md5:"), payload.Replace("uploaded", "pending") })
            Assert.Throws<InvalidOperationException>(() => engine.SelectUpdate(ReleaseUpdateService.Interpret(invalid, "2.0.2")));
    }

    [Fact]
    public async Task RejectsCorruptOrIncompleteDownloadsAndHonorsCancellation()
    {
        var asset = new UpdateAsset("setup.exe", "", 3, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        using var output = new MemoryStream();
        async Task Copy(string value, CancellationToken token = default)
        {
            using var input = new MemoryStream(System.Text.Encoding.ASCII.GetBytes(value));
            await ReleaseUpdateService.CopyVerifiedAsync(input, output, asset, new Progress<int>(), token);
        }
        await Copy("abc");
        Assert.Equal("abc"u8.ToArray(), output.ToArray());
        foreach (var bad in new[] { "abd", "ab", "abcd" })
            await Assert.ThrowsAsync<InvalidDataException>(() => Copy(bad));
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => Copy("abc", new CancellationToken(true)));
    }
}
