using Xunit;

namespace AnomaSlice.Interop.Tests;

public sealed class WorkspaceActionsTests
{
    [Fact]
    public void PreviewingDefaultAliasesDoesNotModifyTheEditingCatalog()
    {
        using var vm = new WorkspaceViewModel();
        vm.Engine.SetCatalog([new("自定义", ["a"])]);
        var preview = vm.Engine.GetCatalog(previewDefaults: true);
        Assert.Equal(4, preview.Records.Count);
        Assert.Equal("自定义", vm.Engine.ResolveLabelToken("a").Resolved);
    }

    [Fact]
    public async Task ClearUndoRedoAreScopedToTheActiveModeAndNewEditsInvalidateRedo()
    {
        var path = Path.Combine(Path.GetTempPath(), $"anomaslice-history-{Guid.NewGuid():N}");
        Directory.CreateDirectory(path);
        try
        {
            // Two rows of two blue BGR pixels, each row padded to a 4-byte boundary.
            var bmp = Path.Combine(path, "sample.bmp");
            await File.WriteAllBytesAsync(bmp, Convert.FromHexString(
                "424D46000000000000003600000028000000020000000200000001001800" +
                "000000001000000000000000000000000000000000000000FF0000FF00000000FF0000FF00000000"));
            using var vm = new WorkspaceViewModel();
            await vm.OpenDatasetAsync(bmp);
            Assert.False(vm.CanUndo);
            Assert.False(vm.CanRedo);
            vm.AddBox(0, 0, 1, 1, "2");
            Assert.False(vm.PressClearShortcut(100, false));
            Assert.False(vm.PressClearShortcut(200, true)); // holding C
            Assert.False(vm.PressClearShortcut(240, false));
            Assert.False(vm.PressClearShortcut(741, false)); // expired
            vm.CancelClearShortcut(); // different key or input focus
            Assert.False(vm.PressClearShortcut(750, false));
            vm.Mode = WorkMode.PatchSlicing;
            Assert.False(vm.PressClearShortcut(800, false));
            vm.Mode = WorkMode.BoundingBoxAnnotation;
            Assert.False(vm.PressClearShortcut(900, false));
            Assert.Single(vm.GtBoxes);
            Assert.True(vm.PressClearShortcut(1400, false));
            Assert.True(vm.BoxesDirty);
            Assert.False(vm.PressClearShortcut(1410, false));
            Assert.Empty(vm.GtBoxes);
            Assert.True(vm.CanUndo);
            Assert.False(vm.CanRedo);
            vm.Undo();
            Assert.Single(vm.GtBoxes);
            Assert.True(vm.CanRedo);
            vm.Mode = WorkMode.PatchSlicing;
            Assert.False(vm.CanUndo);
            Assert.False(vm.CanRedo);
            Assert.False(vm.CanClearMask);
            vm.RecordCellDefect(true);
            Assert.True(vm.CanClearMask);
            vm.ClearMask();
            Assert.False(vm.CanClearMask);
            vm.Undo();
            Assert.True(vm.CanClearMask);
            Assert.True(vm.CanRedo);
            vm.Redo();
            Assert.False(vm.CanClearMask);
            vm.Mode = WorkMode.BoundingBoxAnnotation;
            Assert.Single(vm.GtBoxes);
            Assert.True(vm.CanRedo);
            vm.RenameBox(0, "3");
            Assert.False(vm.CanRedo);
        }
        finally { Directory.Delete(path, recursive: true); }
    }

    [Fact]
    public async Task EmptyLabelsAreDeletedOnLoadCloseAndBatchCleanup()
    {
        var path = Path.Combine(Path.GetTempPath(), $"anomaslice-empty-xml-{Guid.NewGuid():N}");
        var xmlDir = Path.Combine(path, "xml");
        Directory.CreateDirectory(xmlDir);
        try
        {
            var bmpBytes = Convert.FromHexString(
                "424D46000000000000003600000028000000020000000200000001001800" +
                "000000001000000000000000000000000000000000000000FF0000FF00000000FF0000FF00000000");
            var img1 = Path.Combine(path, "img1.bmp");
            var img2 = Path.Combine(path, "img2.bmp");
            var img3 = Path.Combine(path, "img3.bmp");
            await File.WriteAllBytesAsync(img1, bmpBytes);
            await File.WriteAllBytesAsync(img2, bmpBytes);
            await File.WriteAllBytesAsync(img3, bmpBytes);

            const string emptyXml =
                "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n<DefectDetection>\n  <RawCount>0</RawCount>\n  <Count>0</Count>\n  <Detections/>\n</DefectDetection>";
            const string nonEmptyXml =
                "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n<DefectDetection>\n  <RawCount>1</RawCount>\n  <Count>1</Count>\n  <Detections>\n    <Detection index=\"1\"><x>0</x><y>0</y><width>1</width><height>1</height><message>划痕</message></Detection>\n  </Detections>\n</DefectDetection>";

            var xml1 = Path.Combine(xmlDir, "img1.xml");
            var xml2 = Path.Combine(xmlDir, "img2.xml");
            var xml3 = Path.Combine(xmlDir, "img3.xml");
            await File.WriteAllTextAsync(xml1, emptyXml);
            await File.WriteAllTextAsync(xml2, emptyXml);
            await File.WriteAllTextAsync(xml3, nonEmptyXml);

            using var vm = new WorkspaceViewModel();
            await vm.OpenDatasetAsync(path);

            // img1 is opened initially -> its pre-existing empty XML is auto-deleted on load.
            Assert.False(File.Exists(xml1));
            Assert.Contains("已自动删除", vm.StatusMessage);
            Assert.False(vm.CanSaveAnnotations);

            // Batch cleanup deletes img2's empty XML while keeping img3's non-empty XML.
            var cleanup = await vm.CleanupEmptyLabelsAsync();
            Assert.Equal(1, cleanup.Deleted);
            Assert.False(File.Exists(xml2));
            Assert.True(File.Exists(xml3));

            // Navigate to img3, clear its box, and flush on window close -> img3.xml is deleted!
            vm.NavigateTo(2);
            Assert.Single(vm.GtBoxes);
            vm.ClearAllBoxes();
            Assert.True(vm.CanSaveAnnotations);
            Assert.True(File.Exists(xml3));
            vm.FlushPendingAnnotationsOnClose();
            Assert.False(File.Exists(xml3));
            Assert.False(vm.CanSaveAnnotations);
        }
        finally { Directory.Delete(path, recursive: true); }
    }
}
