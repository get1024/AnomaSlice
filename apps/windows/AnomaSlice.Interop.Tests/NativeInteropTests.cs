using System.IO.Compression;
using System.Text;
using Xunit;

namespace AnomaSlice.Interop.Tests;

public sealed class NativeInteropTests : IDisposable
{
    private readonly string _tempRoot;

    public NativeInteropTests()
    {
        _tempRoot = Path.Combine(Path.GetTempPath(), "anomaslice-dotnet-test-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(_tempRoot);
    }

    public void Dispose()
    {
        try
        {
            if (Directory.Exists(_tempRoot))
            {
                Directory.Delete(_tempRoot, recursive: true);
            }
        }
        catch
        {
            // Ignore transient Windows file handle cleanup delay
        }
    }

    /// <summary>
    /// Write a minimal valid uncompressed 24-bit BMP of arbitrary size (including &gt;5120x5120!) without GDI+ dependencies.
    /// </summary>
    private static void WriteSolidBmp(string path, int width, int height, byte r = 40, byte g = 70, byte b = 110)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        var rowStride = ((width * 3 + 3) / 4) * 4;
        var pixelBytes = (long)rowStride * height;
        var fileSize = 54L + pixelBytes;

        using var fs = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.Read);
        using var bw = new BinaryWriter(fs);
        bw.Write((byte)'B');
        bw.Write((byte)'M');
        bw.Write((uint)fileSize);
        bw.Write((uint)0);
        bw.Write((uint)54);
        bw.Write((uint)40);
        bw.Write(width);
        bw.Write(-height); // top-down BMP
        bw.Write((ushort)1);
        bw.Write((ushort)24);
        bw.Write((uint)0);
        bw.Write((uint)pixelBytes);
        bw.Write(2835);
        bw.Write(2835);
        bw.Write((uint)0);
        bw.Write((uint)0);

        var row = new byte[rowStride];
        for (var x = 0; x < width; x++)
        {
            row[x * 3] = b;
            row[x * 3 + 1] = g;
            row[x * 3 + 2] = r;
        }
        for (var y = 0; y < height; y++)
        {
            bw.Write(row);
        }
    }

    [Fact]
    public async Task ViewModel_FullWorkflow_LargeImage_Annotation_Recall_And_Slicing()
    {
        var imgDir = Path.Combine(_tempRoot, "images", "test");
        var lblDir = Path.Combine(_tempRoot, "labels", "test");
        var predDir = Path.Combine(_tempRoot, "preds", "images", "test");
        Directory.CreateDirectory(imgDir);
        Directory.CreateDirectory(lblDir);
        Directory.CreateDirectory(predDir);

        // Create a 5200x5200 frame (> 5120x5120 typical industrial resolution) + a second frame
        var img1 = Path.Combine(imgDir, "样本_01.bmp");
        var img2 = Path.Combine(imgDir, "样本_02.bmp");
        WriteSolidBmp(img1, 5200, 5200);
        WriteSolidBmp(img2, 512, 512);

        await File.WriteAllTextAsync(
            Path.Combine(predDir, "样本_01.txt"),
            "1 0.500000 0.500000 0.100000 0.100000 0.9200\n",
            Encoding.UTF8);

        using var vm = new WorkspaceViewModel();
        await vm.OpenDatasetAsync(_tempRoot, gtSource: null, predictionSource: predDir);

        Assert.Equal(2, vm.Images.Count);
        Assert.True(vm.HasComparison);
        Assert.Equal(5200UL, vm.ImageWidth);
        Assert.Equal(5200UL, vm.ImageHeight);

        // Zero-copy overview decode of 5200x5200 frame capped at 2048px GPU mipmap
        using (var overview = vm.Engine.DecodeOverviewBgra8(vm.CurrentImagePath, maxDim: 2048))
        {
            Assert.Equal(2048UL, overview.Width);
            Assert.Equal(2048UL, overview.Height);
            Assert.Equal(5200UL, overview.OriginalWidth);
            Assert.Equal(2048 * 2048 * 4, overview.AsReadOnlySpan().Length);
        }

        // Alias typing decision ("2" -> immediate "划痕")
        var decision = vm.InspectTypedToken("2", out var resolved);
        Assert.Equal(LabelTypingDecision.AutoConfirmNow, decision);
        Assert.Equal("划痕", resolved);

        // Add overlapping GT box on 5200x5200 image -> live recall immediately jumps to 100.0%!
        vm.AddBox(2340, 2340, 520, 520, "2");
        Assert.Contains("100.0%", vm.RecallBadgeText);

        // Undo & Redo
        vm.Undo();
        Assert.Empty(vm.GtBoxes);
        vm.Redo();
        Assert.Single(vm.GtBoxes);

        // Navigate to next image -> auto-saves YOLO TXT in labels/test/样本_01.txt!
        vm.NavigateNext();
        var savedTxt = Path.Combine(lblDir, "样本_01.txt");
        Assert.True(File.Exists(savedTxt));

        // Slicing workflow on second 512x512 image
        vm.Mode = WorkMode.PatchSlicing;
        vm.PatchWidth = 256;
        vm.PatchHeight = 256;
        vm.Stride = 256;
        vm.RecordCellDefect(true);
        vm.RecordCellDefect(false);
        vm.RecordCellDefect(false);
        vm.RecordCellDefect(false);

        using (var overlay = vm.Engine.RenderMaskOverlayBgra8(vm.CurrentImagePath, maxDim: 512, opacityAlpha: 128))
        {
            Assert.Equal(512UL, overlay.Width);
            Assert.True(overlay.AsReadOnlySpan()[2] > 0); // Red channel nonzero in top-left cell
        }

        var sliceRes = vm.Engine.SliceImage(
            vm.CurrentIndex,
            256,
            256,
            256,
            0.01,
            vm.NormalDir,
            vm.AbnormalDir);
        Assert.Single(sliceRes.AbnormalPaths);
        Assert.Equal(3, sliceRes.NormalPaths.Count);
    }

    [Fact]
    public async Task LargeScaleDataset_1500Images_ParallelScan_And_RecallMetrics()
    {
        var imgDir = Path.Combine(_tempRoot, "scale_ds", "images", "val");
        var gtDir = Path.Combine(_tempRoot, "scale_ds", "labels", "val");
        var predDir = Path.Combine(_tempRoot, "scale_preds", "images", "val");
        Directory.CreateDirectory(imgDir);
        Directory.CreateDirectory(gtDir);
        Directory.CreateDirectory(predDir);

        // Create 1,500 images (> typical 1,000 image folder) + paired YOLO GT & predictions
        const int totalImages = 1500;
        Parallel.For(0, totalImages, i =>
        {
            var stem = $"cam_{i:D5}";
            WriteSolidBmp(Path.Combine(imgDir, $"{stem}.bmp"), 16, 16);
            File.WriteAllText(Path.Combine(gtDir, $"{stem}.txt"), "1 0.500000 0.500000 0.250000 0.250000\n", Encoding.UTF8);
            if (i % 3 != 0)
            {
                File.WriteAllText(Path.Combine(predDir, $"{stem}.txt"), "1 0.500000 0.500000 0.250000 0.250000 0.91\n", Encoding.UTF8);
            }
        });

        using var vm = new WorkspaceViewModel();
        await vm.OpenDatasetAsync(Path.Combine(_tempRoot, "scale_ds"), gtSource: null, predictionSource: Path.Combine(_tempRoot, "scale_preds"));

        Assert.Equal(totalImages, vm.Images.Count);
        Assert.Contains("1000 / 人工标注 1500", vm.RecallBadgeText);
        Assert.Contains("漏检 500", vm.RecallBadgeText);
    }
}
