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
}
