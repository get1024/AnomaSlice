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
}
