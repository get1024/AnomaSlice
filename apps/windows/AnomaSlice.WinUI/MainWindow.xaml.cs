using System.Numerics;
using AnomaSlice.Interop;
using Microsoft.Graphics.Canvas;
using Microsoft.Graphics.Canvas.Geometry;
using Microsoft.Graphics.Canvas.Text;
using Microsoft.Graphics.Canvas.UI.Xaml;
using Microsoft.UI;
using Microsoft.UI.Dispatching;
using Microsoft.UI.Input;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Input;
using Windows.ApplicationModel.DataTransfer;
using Windows.Foundation;
using Windows.Graphics.DirectX;
using Windows.System;
using Windows.UI;

namespace AnomaSlice.WinUI;

public sealed partial class MainWindow : Window
{
    private const ulong GpuOverviewMaxDim = 4096;

    private readonly WorkspaceViewModel _vm = new();
    private readonly Microsoft.UI.Dispatching.DispatcherQueueTimer _aliasTimer;

    private CanvasBitmap? _overviewBitmap;
    private CanvasBitmap? _maskOverlayBitmap;
    private CanvasBitmap? _deepZoomTileBitmap;
    private Rect _deepZoomTileSceneRect;

    private double _zoom = 1.0;
    private double _fitZoom = 1.0;
    private Vector2 _panOffset = Vector2.Zero;
    private bool _userAdjustedView;

    private bool _isPanning;
    private Point _panLastPoint;
    private bool _isDrawingBox;
    private Point _boxStartScene;
    private Point _boxCurrentScene;
    private Rect? _pendingBoxScene;
    private int? _renamingBoxIndex;
    private bool _suppressListSync;
    private bool _openingDataset;
    private bool _slicing;
    private bool _exporting;
    private bool _cleaningEmptyLabels;
    private bool _forceClose;
    private bool _compact;
    private readonly WorkspacePreferences _preferences = WorkspacePreferences.Load();

    public MainWindow()
    {
        InitializeComponent();

        ExtendsContentIntoTitleBar = true;
        SetTitleBar(AppTitleBar);
        Activated += (_, _) => _vm.CancelClearShortcut();
        RootGrid.AddHandler(UIElement.PointerPressedEvent,
            new PointerEventHandler((_, _) => _vm.CancelClearShortcut()), true);
        AppWindow.Resize(new Windows.Graphics.SizeInt32(1460, 920));

        _aliasTimer = DispatcherQueue.CreateTimer();
        _aliasTimer.Interval = TimeSpan.FromMilliseconds(800);
        _aliasTimer.IsRepeating = false;
        _aliasTimer.Tick += (_, _) => CommitInlineLabel();

        GpuCanvas.CreateResources += (_, _) =>
        {
            // Device recreation invalidates every texture. Rebuild after the control is ready.
            DispatcherQueue.TryEnqueue(() =>
            {
                if (GpuCanvas.IsLoaded && GpuCanvas.ReadyToDraw && _vm.CurrentIndex >= 0)
                    ReloadCurrentImageTexture();
            });
        };

        _vm.PropertyChanged += (_, e) =>
        {
            DispatcherQueue.TryEnqueue(() => SyncUiFromViewModel(e.PropertyName));
        };

        RootGrid.RequestedTheme = _preferences.Appearance;
        ImageListView.ItemsSource = _vm.Images;
        SyncUiFromViewModel(nameof(WorkspaceViewModel.Mode));

        AppWindow.Closing += MainWindow_Closing;

        Closed += (_, _) =>
        {
            DisposeGpuResources();
            _vm.Dispose();
        };
    }

    public async void RunSmokeTestAndExit()
    {
        var cat = _vm.Engine.GetCatalog();
        if (cat.Records.Count < 4)
        {
            Environment.Exit(1);
        }
        if (Environment.GetEnvironmentVariable("ANOMASLICE_TEST_IMAGE") is string image)
        {
            void Trace(string step) => File.AppendAllText(Path.Combine(Path.GetTempPath(), "AnomaSlice-smoke.log"), step + Environment.NewLine);
            for (var i = 0; i < 100 && !GpuCanvas.ReadyToDraw; i++)
                await Task.Delay(80);
            if (!GpuCanvas.ReadyToDraw) throw new InvalidOperationException("Canvas not ready");
            Trace("Opening test image");
            await _vm.OpenDatasetAsync(image);
            ImageListView.ItemsSource = _vm.Images;
            for (var i = 0; i < 100 && _overviewBitmap == null; i++) await Task.Delay(80);
            Trace("Slicing");
            ModeCombo.SelectedIndex = 1;
            for (var i = 0; i < 100 && _maskOverlayBitmap == null; i++) await Task.Delay(80);
            if (_overviewBitmap == null || _maskOverlayBitmap == null || _vm.TotalCells < 2)
                throw new InvalidOperationException("Missing image or mask texture");
            for (ulong i = 0; i < Math.Min(12UL, _vm.TotalCells); i++)
            {
                RefreshMaskTexture(_vm.RecordCellDefect(i % 2 == 0));
                GpuCanvas.Invalidate();
                await Task.Delay(45);
            }
            Trace("Checking GPU pixels");
            if (_maskOverlayBitmap == null || _maskOverlayBitmap.GetPixelBytes(0, 0, 1, 1)[2] != 255)
                throw new InvalidOperationException("Missing marked pixel");
            _vm.Undo();
            RefreshMaskTexture();
            _vm.Redo();
            RefreshMaskTexture();
            await Task.Delay(150);
        }
        Close();
    }

    private void DisposeGpuResources()
    {
        _overviewBitmap?.Dispose();
        _overviewBitmap = null;
        _maskOverlayBitmap?.Dispose();
        _maskOverlayBitmap = null;
        _deepZoomTileBitmap?.Dispose();
        _deepZoomTileBitmap = null;
    }

    private void SyncUiFromViewModel(string? propertyName)
    {
        var hasData = _vm.Images.Count > 0;
        var slicing = _vm.Mode == WorkMode.PatchSlicing;
        EmptyCanvas.Visibility = hasData ? Visibility.Collapsed : Visibility.Visible;
        SwitchDatasetButton.Visibility = hasData ? Visibility.Visible : Visibility.Collapsed;
        StatusText.Text = _vm.StatusMessage;
        ToolTipService.SetToolTip(StatusText, _vm.StatusMessage);
        PositionLabel.Text = hasData ? _vm.PositionSummary : "预览";
        ExportMenu.IsEnabled = ExportTopButton.IsEnabled = ImageSearch.IsEnabled = FitButton.IsEnabled = hasData;
        CleanupEmptyLabelsMenu.IsEnabled = hasData && !_openingDataset && !_cleaningEmptyLabels;
        SaveMenu.IsEnabled = SaveXmlButton.IsEnabled = _vm.CanSaveAnnotations;
        PreviousButton.IsEnabled = _vm.CurrentIndex > 0;
        NextButton.IsEnabled = _vm.CurrentIndex >= 0 && _vm.CurrentIndex + 1 < _vm.Images.Count;
        UndoMenu.IsEnabled = UndoButton.IsEnabled = _vm.CanUndo;
        RedoMenu.IsEnabled = RedoButton.IsEnabled = _vm.CanRedo;
        DeleteButton.IsEnabled = _vm.SelectedBoxIndex.HasValue;
        RunSliceButton.IsEnabled = hasData && !_slicing;
        ClearButton.Visibility = slicing ? Visibility.Visible : Visibility.Collapsed;
        ClearButton.IsEnabled = _vm.CanClearMask;
        ClearHint.Visibility = slicing ? Visibility.Collapsed : Visibility.Visible;
        NormalButton.IsEnabled = DefectButton.IsEnabled = hasData && _vm.CurrentCellIndex < _vm.TotalCells;
        BoxCountText.Text = slicing ? "切图参数" : $"标注框 · {_vm.GtBoxes.Count}";
        EmptyBoxes.Visibility = _vm.GtBoxes.Count == 0 ? Visibility.Visible : Visibility.Collapsed;
        EmptyBoxes.Text = hasData ? "在图片上拖动以添加标注框" : "暂无标注";
        DatasetSummaryText.Text = $"{_vm.Images.Count} 张";
        EmptyDataset.Visibility = ImageListView.Items.Count == 0 ? Visibility.Visible : Visibility.Collapsed;
        RecallPanel.Visibility = _vm.HasComparison && !slicing ? Visibility.Visible : Visibility.Collapsed;
        RecallText.Text = _vm.RecallBadgeText;

        if (propertyName is null or nameof(WorkspaceViewModel.CurrentImagePath))
        {
            ReloadCurrentImageTexture();
            RefreshBoxListUi();
        }
        else if (propertyName == nameof(WorkspaceViewModel.SelectedBoxIndex))
        {
            _suppressListSync = true;
            BoxListView.SelectedIndex = _vm.SelectedBoxIndex ?? -1;
            _suppressListSync = false;
            GpuCanvas.Invalidate();
        }
        else if (propertyName is nameof(WorkspaceViewModel.CurrentCellIndex) or nameof(WorkspaceViewModel.TotalCells))
        {
            CellProgressText.Text = _vm.TotalCells > 0
                ? $"单元进度：{Math.Min(_vm.CurrentCellIndex + 1, _vm.TotalCells)} / {_vm.TotalCells}"
                : "单元进度：-/-";
            GpuCanvas.Invalidate();
        }
    }

    private void ReloadCurrentImageTexture()
    {
        DisposeGpuResources();
        if (string.IsNullOrEmpty(_vm.CurrentImagePath) || !GpuCanvas.IsLoaded || !GpuCanvas.ReadyToDraw)
        {
            GpuCanvas.Invalidate();
            return;
        }

        try
        {
            using var buffer = _vm.Engine.DecodeOverviewBgra8(_vm.CurrentImagePath, GpuOverviewMaxDim);
            _overviewBitmap = CanvasBitmap.CreateFromBytes(
                GpuCanvas,
                buffer.AsReadOnlySpan().ToArray(),
                (int)buffer.Width,
                (int)buffer.Height,
                DirectXPixelFormat.B8G8R8A8UIntNormalized);

            ResolutionInfoText.Text = $"{_vm.ImageWidth} × {_vm.ImageHeight} px";
            _userAdjustedView = false;
            FitImageToViewport();

            if (_vm.Mode == WorkMode.PatchSlicing)
            {
                RefreshMaskTexture();
            }
        }
        catch (Exception ex)
        {
            StatusText.Text = $"图片解码失败：{ex.Message}";
        }

        SyncListSelection();
        GpuCanvas.Invalidate();
    }

    private void RefreshMaskTexture(MaskGridStatusDto? cell = null)
    {
        if (_vm.Mode != WorkMode.PatchSlicing || string.IsNullOrEmpty(_vm.CurrentImagePath) || !GpuCanvas.IsLoaded || !GpuCanvas.ReadyToDraw)
        {
            return;
        }
        try
        {
            using var buf = _vm.Engine.RenderMaskOverlayBgra8(_vm.CurrentImagePath, GpuOverviewMaxDim, 255);
            if (cell != null && _maskOverlayBitmap != null && cell.CellW > 0 && cell.CellH > 0)
            {
                // Include the shared last pixel and round outwards at mip boundaries.
                double scale = Math.Max(1.0, Math.Max(_vm.ImageWidth, _vm.ImageHeight) / (double)GpuOverviewMaxDim);
                int left = Math.Max(0, (int)(cell.CellX / scale) - 1);
                int top = Math.Max(0, (int)(cell.CellY / scale) - 1);
                int right = Math.Min((int)buf.Width, (int)Math.Ceiling((cell.CellX + cell.CellW + 1) / scale) + 1);
                int bottom = Math.Min((int)buf.Height, (int)Math.Ceiling((cell.CellY + cell.CellH + 1) / scale) + 1);
                int pitch = (right - left) * 4;
                var bytes = new byte[pitch * (bottom - top)];
                var pixels = buf.AsReadOnlySpan();
                for (int y = top; y < bottom; y++)
                    pixels.Slice((y * (int)buf.Width + left) * 4, pitch).CopyTo(bytes.AsSpan((y - top) * pitch));
                using var patch = CanvasBitmap.CreateFromBytes(GpuCanvas, bytes, right - left, bottom - top,
                    DirectXPixelFormat.B8G8R8A8UIntNormalized);
                _maskOverlayBitmap.CopyPixelsFromBitmap(patch, left, top);
                return;
            }
            _maskOverlayBitmap?.Dispose();
            _maskOverlayBitmap = CanvasBitmap.CreateFromBytes(
                GpuCanvas,
                buf.AsReadOnlySpan().ToArray(),
                (int)buf.Width,
                (int)buf.Height,
                DirectXPixelFormat.B8G8R8A8UIntNormalized);
        }
        catch (Exception ex)
        {
            _maskOverlayBitmap?.Dispose();
            _maskOverlayBitmap = null;
            StatusText.Text = ex.Message;
            if (cell != null) RefreshMaskTexture();
        }
    }

    /// <summary>
    /// Dynamically stream a crisp 1:1 full-resolution Direct2D viewport tile when zoomed deep into &gt;5120x5120 / 16K+ images!
    /// </summary>
    private void UpdateDeepZoomTileIfNeeded()
    {
        if (_overviewBitmap == null
            || string.IsNullOrEmpty(_vm.CurrentImagePath)
            || (_vm.ImageWidth <= GpuOverviewMaxDim && _vm.ImageHeight <= GpuOverviewMaxDim))
        {
            _deepZoomTileBitmap?.Dispose();
            _deepZoomTileBitmap = null;
            return;
        }

        var overviewRatio = (double)_overviewBitmap.SizeInPixels.Width / Math.Max(1.0, _vm.ImageWidth);
        if (_zoom <= overviewRatio * 1.35)
        {
            _deepZoomTileBitmap?.Dispose();
            _deepZoomTileBitmap = null;
            return;
        }

        var vw = Math.Max(1.0, CanvasHost.ActualWidth);
        var vh = Math.Max(1.0, CanvasHost.ActualHeight);
        var tl = ScreenToScene(new Point(0, 0));
        var br = ScreenToScene(new Point(vw, vh));

        var x0 = (ulong)Math.Clamp(Math.Floor(tl.X), 0, Math.Max(0.0, _vm.ImageWidth - 1.0));
        var y0 = (ulong)Math.Clamp(Math.Floor(tl.Y), 0, Math.Max(0.0, _vm.ImageHeight - 1.0));
        var x1 = (ulong)Math.Clamp(Math.Ceiling(br.X), x0 + 1, _vm.ImageWidth);
        var y1 = (ulong)Math.Clamp(Math.Ceiling(br.Y), y0 + 1, _vm.ImageHeight);
        var rw = Math.Min(x1 - x0, GpuOverviewMaxDim);
        var rh = Math.Min(y1 - y0, GpuOverviewMaxDim);

        if (_deepZoomTileBitmap != null && x0 >= _deepZoomTileSceneRect.Left &&
            y0 >= _deepZoomTileSceneRect.Top && x0 + rw <= _deepZoomTileSceneRect.Right &&
            y0 + rh <= _deepZoomTileSceneRect.Bottom)
        {
            return;
        }

        // Keep a small margin for panning without another CPU crop and texture upload.
        var padX = Math.Min(rw / 6, (GpuOverviewMaxDim - rw) / 2);
        var padY = Math.Min(rh / 6, (GpuOverviewMaxDim - rh) / 2);
        x0 -= Math.Min(x0, padX);
        y0 -= Math.Min(y0, padY);
        rw = Math.Min(_vm.ImageWidth - x0, rw + 2 * padX);
        rh = Math.Min(_vm.ImageHeight - y0, rh + 2 * padY);
        var requested = new Rect(x0, y0, rw, rh);

        try
        {
            using var tileBuf = _vm.Engine.DecodeRegionBgra8(_vm.CurrentImagePath, x0, y0, rw, rh);
            _deepZoomTileBitmap?.Dispose();
            _deepZoomTileBitmap = CanvasBitmap.CreateFromBytes(
                GpuCanvas,
                tileBuf.AsReadOnlySpan().ToArray(),
                (int)tileBuf.Width,
                (int)tileBuf.Height,
                DirectXPixelFormat.B8G8R8A8UIntNormalized);
            _deepZoomTileSceneRect = requested;
        }
        catch
        {
            // Keep smooth overview mipmap on transient viewport edges
        }
    }

    private void FitImageToViewport()
    {
        if (_vm.ImageWidth == 0 || _vm.ImageHeight == 0 || CanvasHost.ActualWidth <= 4 || CanvasHost.ActualHeight <= 4)
        {
            return;
        }
        var sx = CanvasHost.ActualWidth / _vm.ImageWidth;
        var sy = CanvasHost.ActualHeight / _vm.ImageHeight;
        _fitZoom = Math.Max(0.0001, Math.Min(sx, sy));
        _zoom = _fitZoom;
        _panOffset = new Vector2(
            (float)((CanvasHost.ActualWidth - _vm.ImageWidth * _zoom) * 0.5),
            (float)((CanvasHost.ActualHeight - _vm.ImageHeight * _zoom) * 0.5));
        _deepZoomTileBitmap?.Dispose();
        _deepZoomTileBitmap = null;
        PositionInlineEditor();
        GpuCanvas.Invalidate();
    }

    private Point ScreenToScene(Point screen) =>
        new((screen.X - _panOffset.X) / _zoom, (screen.Y - _panOffset.Y) / _zoom);

    private Point SceneToScreen(Point scene) =>
        new(scene.X * _zoom + _panOffset.X, scene.Y * _zoom + _panOffset.Y);

    private Point ClampToImage(Point scene) =>
        new(
            Math.Clamp(scene.X, 0, _vm.ImageWidth),
            Math.Clamp(scene.Y, 0, _vm.ImageHeight));

    private void GpuCanvas_Draw(CanvasControl sender, CanvasDrawEventArgs args)
    {
        var ds = args.DrawingSession;
        if (_overviewBitmap == null || _vm.ImageWidth == 0 || _vm.ImageHeight == 0)
        {
            return;
        }

        var destRect = new Rect(_panOffset.X, _panOffset.Y, _vm.ImageWidth * _zoom, _vm.ImageHeight * _zoom);
        var interpolation = _zoom >= 2.0
            ? CanvasImageInterpolation.NearestNeighbor
            : CanvasImageInterpolation.HighQualityCubic;

        ds.DrawImage(_overviewBitmap, destRect, _overviewBitmap.Bounds, 1.0f, interpolation);

        if (_deepZoomTileBitmap != null)
        {
            var tileScreenTopLeft = SceneToScreen(new Point(_deepZoomTileSceneRect.X, _deepZoomTileSceneRect.Y));
            var tileDest = new Rect(
                tileScreenTopLeft.X,
                tileScreenTopLeft.Y,
                _deepZoomTileSceneRect.Width * _zoom,
                _deepZoomTileSceneRect.Height * _zoom);
            ds.DrawImage(_deepZoomTileBitmap, tileDest, _deepZoomTileBitmap.Bounds, 1.0f, interpolation);
        }

        if (_vm.Mode == WorkMode.BoundingBoxAnnotation)
        {
            DrawBoxes(ds);
        }
        else
        {
            DrawSlicingOverlays(ds, destRect);
        }
    }

    private void DrawBoxes(CanvasDrawingSession ds)
    {
        using var dashStyle = new CanvasStrokeStyle { DashStyle = CanvasDashStyle.Dash };
        using var labelFormat = new CanvasTextFormat
        {
            FontFamily = "Microsoft YaHei UI",
            FontSize = 12,
            WordWrapping = CanvasWordWrapping.NoWrap
        };

        var predColor = Color.FromArgb(255, 0x00, 0xD5, 0xE8);
        for (var i = 0; i < _vm.PredictionBoxes.Count; i++)
        {
            var b = _vm.PredictionBoxes[i];
            var screenRect = SceneRectToScreen(b.X, b.Y, b.Width, b.Height);
            ds.DrawRectangle(screenRect, predColor, 2.0f, dashStyle);
            if (_preferences.ShowPredictionText)
            {
                var prefix = _preferences.ShowBoxNumbers ? $"对照 {i + 1} · " : "对照 · ";
                DrawCaptionBadge(ds, labelFormat, screenRect, prefix + b.Label, predColor, below: true);
            }
        }

        for (var i = 0; i < _vm.GtBoxes.Count; i++)
        {
            var b = _vm.GtBoxes[i];
            var selected = _vm.SelectedBoxIndex == i;
            var color = ParseHexColor(b.Color, LabelPaletteColor(b.Label));
            var screenRect = SceneRectToScreen(b.X, b.Y, b.Width, b.Height);
            ds.FillRectangle(screenRect, Color.FromArgb((byte)(selected ? 38 : 14), color.R, color.G, color.B));
            ds.DrawRectangle(screenRect, selected ? Colors.White : color, selected ? 3.0f : 2.0f);
            var label = _preferences.ShowBoxNumbers ? $"{i + 1} · {b.Label}" : b.Label;
            DrawCaptionBadge(ds, labelFormat, screenRect, label, color, below: false);
        }

        if (_isDrawingBox || _pendingBoxScene.HasValue)
        {
            var r = _pendingBoxScene ?? NormalizeRect(_boxStartScene, _boxCurrentScene);
            var sr = SceneRectToScreen(r.X, r.Y, r.Width, r.Height);
            var draftColor = Color.FromArgb(255, 0x49, 0xBA, 0xFF);
            ds.FillRectangle(sr, Color.FromArgb(30, 0x49, 0xBA, 0xFF));
            ds.DrawRectangle(sr, draftColor, 2.0f, dashStyle);
        }
    }

    private void DrawSlicingOverlays(CanvasDrawingSession ds, Rect imageScreenRect)
    {
        if (_maskOverlayBitmap != null)
        {
            ds.DrawImage(_maskOverlayBitmap, imageScreenRect, _maskOverlayBitmap.Bounds, (_vm.MaskOpacityPercent * 255 / 100) / 255f, CanvasImageInterpolation.NearestNeighbor);
        }

        var step = Math.Max(1.0, _vm.Stride);
        var gridColor = Color.FromArgb(150, 0, 255, 255);
        for (double x = 0; x <= _vm.ImageWidth; x += step)
        {
            var sx = (float)(x * _zoom + _panOffset.X);
            ds.DrawLine(sx, (float)imageScreenRect.Top, sx, (float)imageScreenRect.Bottom, gridColor, 1.0f);
        }
        for (double y = 0; y <= _vm.ImageHeight; y += step)
        {
            var sy = (float)(y * _zoom + _panOffset.Y);
            ds.DrawLine((float)imageScreenRect.Left, sy, (float)imageScreenRect.Right, sy, gridColor, 1.0f);
        }

        var cols = (_vm.ImageWidth + _vm.Stride - 1) / _vm.Stride;
        if (cols > 0 && _vm.CurrentCellIndex < _vm.TotalCells)
        {
            var row = _vm.CurrentCellIndex / cols;
            var col = _vm.CurrentCellIndex % cols;
            var cx = col * _vm.Stride;
            var cy = row * _vm.Stride;
            var cw = Math.Min(_vm.Stride, _vm.ImageWidth - cx);
            var ch = Math.Min(_vm.Stride, _vm.ImageHeight - cy);
            var activeRect = SceneRectToScreen(cx, cy, cw, ch);
            ds.DrawRectangle(activeRect, Colors.Magenta, 3.0f);
        }
    }

    private static void DrawCaptionBadge(
        CanvasDrawingSession ds,
        CanvasTextFormat fmt,
        Rect boxScreen,
        string caption,
        Color accent,
        bool below)
    {
        using var layout = new CanvasTextLayout(ds, caption, fmt, 420, 26);
        var w = (float)layout.LayoutBounds.Width + 12f;
        var h = (float)layout.LayoutBounds.Height + 6f;
        var x = (float)boxScreen.Left;
        var y = below ? (float)boxScreen.Bottom + 2f : (float)boxScreen.Top - h - 2f;
        var badge = new Rect(x, y, w, h);
        ds.FillRectangle(badge, Color.FromArgb(225, 24, 28, 35));
        ds.FillRectangle(new Rect(x, y, 2.5, h), accent);
        ds.DrawTextLayout(layout, x + 6f, y + 3f, Colors.White);
    }

    private Rect SceneRectToScreen(double x, double y, double w, double h)
    {
        var tl = SceneToScreen(new Point(x, y));
        return new Rect(tl.X, tl.Y, Math.Max(1.0, w * _zoom), Math.Max(1.0, h * _zoom));
    }

    private static Rect NormalizeRect(Point a, Point b) =>
        new(Math.Min(a.X, b.X), Math.Min(a.Y, b.Y), Math.Abs(b.X - a.X), Math.Abs(b.Y - a.Y));

    private void CanvasHost_SizeChanged(object sender, SizeChangedEventArgs e)
    {
        if (!_userAdjustedView)
        {
            FitImageToViewport();
        }
        else
        {
            UpdateDeepZoomTileIfNeeded();
            PositionInlineEditor();
        }
    }

    private void CanvasHost_PointerWheelChanged(object sender, PointerRoutedEventArgs e)
    {
        if (_vm.ImageWidth == 0)
        {
            return;
        }
        var pt = e.GetCurrentPoint(CanvasHost);
        var delta = pt.Properties.MouseWheelDelta;
        if (delta == 0)
        {
            return;
        }

        var factor = Math.Pow(1.25, delta / 120.0);
        var targetZoom = Math.Clamp(_zoom * factor, _fitZoom * 0.1, Math.Max(64.0, _fitZoom * 30.0));
        var anchorScene = ScreenToScene(pt.Position);
        _zoom = targetZoom;
        _panOffset = new Vector2(
            (float)(pt.Position.X - anchorScene.X * _zoom),
            (float)(pt.Position.Y - anchorScene.Y * _zoom));
        _userAdjustedView = true;

        UpdateDeepZoomTileIfNeeded();
        PositionInlineEditor();
        GpuCanvas.Invalidate();
        e.Handled = true;
    }

    private void CanvasHost_PointerPressed(object sender, PointerRoutedEventArgs e)
    {
        if (_vm.ImageWidth == 0)
        {
            return;
        }
        var pt = e.GetCurrentPoint(CanvasHost);
        CanvasHost.Focus(FocusState.Programmatic);
        CanvasHost.CapturePointer(e.Pointer);

        if (pt.Properties.IsRightButtonPressed)
        {
            _isPanning = true;
            _panLastPoint = pt.Position;
            e.Handled = true;
            return;
        }

        if (pt.Properties.IsLeftButtonPressed)
        {
            var scene = ScreenToScene(pt.Position);
            if (_vm.Mode == WorkMode.PatchSlicing)
            {
                if (scene.X >= 0 && scene.Y >= 0 && scene.X < _vm.ImageWidth && scene.Y < _vm.ImageHeight)
                {
                    var cols = (_vm.ImageWidth + _vm.Stride - 1) / _vm.Stride;
                    _vm.CurrentCellIndex = ((ulong)scene.Y / _vm.Stride) * cols + ((ulong)scene.X / _vm.Stride);
                }
                e.Handled = true;
                return;
            }

            if (InlineLabelEditor.Visibility == Visibility.Visible)
            {
                if (!string.IsNullOrWhiteSpace(InlineLabelEditor.Text))
                {
                    CommitInlineLabel();
                }
                else
                {
                    CancelInlineEditor();
                }
            }

            if (scene.X >= 0 && scene.Y >= 0 && scene.X <= _vm.ImageWidth && scene.Y <= _vm.ImageHeight)
            {
                _isDrawingBox = true;
                _boxStartScene = ClampToImage(scene);
                _boxCurrentScene = _boxStartScene;
                GpuCanvas.Invalidate();
                e.Handled = true;
            }
        }
    }

    private void CanvasHost_PointerMoved(object sender, PointerRoutedEventArgs e)
    {
        var pt = e.GetCurrentPoint(CanvasHost);
        if (_isPanning)
        {
            var dx = (float)(pt.Position.X - _panLastPoint.X);
            var dy = (float)(pt.Position.Y - _panLastPoint.Y);
            _panOffset += new Vector2(dx, dy);
            _panLastPoint = pt.Position;
            _userAdjustedView = true;
            UpdateDeepZoomTileIfNeeded();
            PositionInlineEditor();
            GpuCanvas.Invalidate();
            e.Handled = true;
        }
        else if (_isDrawingBox)
        {
            _boxCurrentScene = ClampToImage(ScreenToScene(pt.Position));
            GpuCanvas.Invalidate();
            e.Handled = true;
        }
    }

    private void CanvasHost_PointerReleased(object sender, PointerRoutedEventArgs e)
    {
        CanvasHost.ReleasePointerCapture(e.Pointer);
        if (_isPanning)
        {
            _isPanning = false;
            e.Handled = true;
            return;
        }
        if (_isDrawingBox)
        {
            _isDrawingBox = false;
            var endScene = ClampToImage(ScreenToScene(e.GetCurrentPoint(CanvasHost).Position));
            var r = NormalizeRect(_boxStartScene, endScene);
            if (r.Width < 2 || r.Height < 2)
            {
                _vm.SelectedBoxIndex = HitTestBox(endScene);
                GpuCanvas.Invalidate();
            }
            else
            {
                _pendingBoxScene = new Rect(
                    Math.Floor(r.X),
                    Math.Floor(r.Y),
                    Math.Max(1, Math.Ceiling(r.Right) - Math.Floor(r.X)),
                    Math.Max(1, Math.Ceiling(r.Bottom) - Math.Floor(r.Y)));
                _renamingBoxIndex = null;
                ShowInlineEditor(string.Empty);
                GpuCanvas.Invalidate();
            }
            e.Handled = true;
        }
    }

    private void CanvasHost_DoubleTapped(object sender, DoubleTappedRoutedEventArgs e)
    {
        if (_vm.Mode != WorkMode.BoundingBoxAnnotation || _vm.ImageWidth == 0)
        {
            return;
        }
        var scene = ScreenToScene(e.GetPosition(CanvasHost));
        var hit = HitTestBox(scene);
        if (hit.HasValue)
        {
            _vm.SelectedBoxIndex = hit.Value;
            _renamingBoxIndex = hit.Value;
            _pendingBoxScene = null;
            ShowInlineEditor(_vm.GtBoxes[hit.Value].Label);
            e.Handled = true;
        }
    }

    private int? HitTestBox(Point scene)
    {
        for (var i = _vm.GtBoxes.Count - 1; i >= 0; i--)
        {
            var b = _vm.GtBoxes[i];
            if (scene.X >= b.X && scene.X <= b.X + b.Width && scene.Y >= b.Y && scene.Y <= b.Y + b.Height)
            {
                return i;
            }
        }
        return null;
    }

    private void ShowInlineEditor(string initialText)
    {
        _aliasTimer.Stop();
        InlineLabelEditor.Text = initialText;
        InlineLabelEditor.Visibility = Visibility.Visible;
        PositionInlineEditor();
        InlineLabelEditor.Focus(FocusState.Programmatic);
        InlineLabelEditor.SelectAll();
    }

    private void PositionInlineEditor()
    {
        if (InlineLabelEditor.Visibility != Visibility.Visible)
        {
            return;
        }
        Rect? target = _pendingBoxScene;
        if (!target.HasValue && _renamingBoxIndex is int idx && idx >= 0 && idx < _vm.GtBoxes.Count)
        {
            var b = _vm.GtBoxes[idx];
            target = new Rect(b.X, b.Y, b.Width, b.Height);
        }
        if (!target.HasValue)
        {
            return;
        }
        var screenPos = SceneToScreen(new Point(target.Value.X, target.Value.Y));
        var x = Math.Clamp(screenPos.X, 8, Math.Max(8, CanvasHost.ActualWidth - 268));
        var y = Math.Clamp(screenPos.Y - 40, 8, Math.Max(8, CanvasHost.ActualHeight - 44));
        Microsoft.UI.Xaml.Controls.Canvas.SetLeft(InlineLabelEditor, x);
        Microsoft.UI.Xaml.Controls.Canvas.SetTop(InlineLabelEditor, y);
    }

    private void CancelInlineEditor()
    {
        _aliasTimer.Stop();
        _pendingBoxScene = null;
        _renamingBoxIndex = null;
        InlineLabelEditor.Visibility = Visibility.Collapsed;
        InlineLabelEditor.Text = string.Empty;
        GpuCanvas.Invalidate();
    }

    private void CommitInlineLabel()
    {
        _aliasTimer.Stop();
        var raw = InlineLabelEditor.Text.Trim();
        if (string.IsNullOrEmpty(raw))
        {
            return;
        }
        try
        {
            if (_renamingBoxIndex is int idx)
            {
                _vm.RenameBox(idx, raw);
            }
            else if (_pendingBoxScene is Rect r)
            {
                _vm.AddBox(r.X, r.Y, r.Width, r.Height, raw);
            }
            CancelInlineEditor();
            RefreshBoxListUi();
        }
        catch (Exception ex)
        {
            StatusText.Text = ex.Message;
        }
    }

    private void InlineLabelEditor_TextChanged(object sender, TextChangedEventArgs e)
    {
        _aliasTimer.Stop();
        var decision = _vm.InspectTypedToken(InlineLabelEditor.Text, out _);
        if (decision == LabelTypingDecision.AutoConfirmNow)
        {
            CommitInlineLabel();
        }
        else if (decision == LabelTypingDecision.Wait800MsForLongerToken)
        {
            _aliasTimer.Start();
        }
    }

    private void InlineLabelEditor_KeyDown(object sender, KeyRoutedEventArgs e)
    {
        if (e.Key == VirtualKey.Enter)
        {
            CommitInlineLabel();
            e.Handled = true;
        }
        else if (e.Key == VirtualKey.Escape)
        {
            CancelInlineEditor();
            e.Handled = true;
        }
    }

    private void RootGrid_PreviewKeyDown(object sender, KeyRoutedEventArgs e)
    {
        static bool Down(VirtualKey key) =>
            (InputKeyboardSource.GetKeyStateForCurrentThread(key) & Windows.UI.Core.CoreVirtualKeyStates.Down) != 0;

        if (e.Key != VirtualKey.C || _vm.Mode != WorkMode.BoundingBoxAnnotation ||
            _openingDataset || _isDrawingBox || _isPanning || _overviewBitmap == null ||
            InlineLabelEditor.Visibility == Visibility.Visible ||
            FocusManager.GetFocusedElement(RootGrid.XamlRoot) is TextBox or RichEditBox or PasswordBox ||
            Down(VirtualKey.Control) || Down(VirtualKey.Menu) || Down(VirtualKey.Shift) ||
            Down(VirtualKey.LeftWindows) || Down(VirtualKey.RightWindows))
        {
            _vm.CancelClearShortcut();
            return;
        }

        e.Handled = true;
        if (_vm.PressClearShortcut(Environment.TickCount64, e.KeyStatus.WasKeyDown || e.KeyStatus.RepeatCount > 1))
            RefreshBoxListUi();
    }

    private void RootGrid_KeyDown(object sender, KeyRoutedEventArgs e)
    {
        if (_openingDataset || InlineLabelEditor.Visibility == Visibility.Visible ||
            FocusManager.GetFocusedElement(RootGrid.XamlRoot) is TextBox)
        {
            return;
        }
        if (e.Key == VirtualKey.A)
        {
            _vm.NavigatePrevious();
            e.Handled = true;
        }
        else if (e.Key == VirtualKey.D)
        {
            _vm.NavigateNext();
            e.Handled = true;
        }
        else if (e.Key is VirtualKey.Delete or VirtualKey.Back && _vm.Mode == WorkMode.BoundingBoxAnnotation)
        {
            _vm.DeleteSelectedBox();
            RefreshBoxListUi();
            e.Handled = true;
        }
        else if (e.Key == VirtualKey.Escape)
        {
            CancelInlineEditor();
            _vm.SelectedBoxIndex = null;
            e.Handled = true;
        }
    }

    private void RefreshBoxListUi()
    {
        _suppressListSync = true;
        BoxListView.Items.Clear();
        for (var i = 0; i < _vm.GtBoxes.Count; i++)
        {
            var b = _vm.GtBoxes[i];
            var conf = string.IsNullOrEmpty(b.Confidence) ? "" : $"   {b.Confidence}";
            BoxListView.Items.Add($"{i + 1} · {b.Label}{conf}  ({b.X:0}, {b.Y:0}, {b.Width:0}×{b.Height:0})");
        }
        BoxListView.SelectedIndex = _vm.SelectedBoxIndex ?? -1;
        BoxCountText.Text = _vm.Mode == WorkMode.PatchSlicing ? "切图参数" : $"标注框 · {_vm.GtBoxes.Count}";
        _suppressListSync = false;
        GpuCanvas.Invalidate();
    }

    private Grid PathField(TextBox field, bool allowFile = true)
    {
        var row = new Grid { ColumnSpacing = 6 };
        row.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        row.Children.Add(field);
        void AddPicker(string label, bool folder)
        {
            var button = new Button { Content = label, VerticalAlignment = VerticalAlignment.Bottom };
            Grid.SetColumn(button, row.ColumnDefinitions.Count);
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
            row.Children.Add(button);
            button.Click += async (_, _) =>
            {
                try
                {
                    var hwnd = WinRT.Interop.WindowNative.GetWindowHandle(this);
                    if (folder)
                    {
                        var picker = new Windows.Storage.Pickers.FolderPicker();
                        WinRT.Interop.InitializeWithWindow.Initialize(picker, hwnd);
                        picker.FileTypeFilter.Add("*");
                        var result = await picker.PickSingleFolderAsync();
                        if (result != null) field.Text = result.Path;
                    }
                    else
                    {
                        var picker = new Windows.Storage.Pickers.FileOpenPicker();
                        WinRT.Interop.InitializeWithWindow.Initialize(picker, hwnd);
                        picker.FileTypeFilter.Add("*");
                        var result = await picker.PickSingleFileAsync();
                        if (result != null) field.Text = result.Path;
                    }
                }
                catch (Exception ex)
                {
                    field.Description = $"无法打开选择器，请输入路径。{ex.Message}";
                }
            };
        }
        AddPicker("文件夹…", true);
        if (allowFile) AddPicker("文件…", false);
        return row;
    }

    private void Workspace_SizeChanged(object sender, SizeChangedEventArgs e)
    {
        var compact = e.NewSize.Width < 860;
        if (DatasetToggle == null || compact == _compact) return;
        _compact = compact;
        DatasetToggle.IsChecked = !compact;
        PaneToggle_Click(InspectorToggle, e);
    }

    private void PaneToggle_Click(object sender, RoutedEventArgs e)
    {
        if (_compact && DatasetToggle.IsChecked == true && InspectorToggle.IsChecked == true)
        {
            if (sender == DatasetToggle) InspectorToggle.IsChecked = false;
            else DatasetToggle.IsChecked = false;
        }
        DatasetPane.Visibility = DatasetToggle.IsChecked == true ? Visibility.Visible : Visibility.Collapsed;
        InspectorPane.Visibility = InspectorToggle.IsChecked == true ? Visibility.Visible : Visibility.Collapsed;
    }

    private void SyncListSelection()
    {
        _suppressListSync = true;
        try
        {
            var selected = _vm.CurrentIndex >= 0 && _vm.CurrentIndex < _vm.Images.Count
                ? _vm.Images[_vm.CurrentIndex] : null;
            ImageListView.SelectedItem = selected != null && ImageListView.Items.Contains(selected) ? selected : null;
            if (ImageListView.SelectedItem != null) ImageListView.ScrollIntoView(ImageListView.SelectedItem);
        }
        finally { _suppressListSync = false; }
    }

    private void ImageSearch_TextChanged(object sender, TextChangedEventArgs e)
    {
        if (ImageListView == null) return;
        var query = ImageSearch.Text.Trim();
        ImageListView.ItemsSource = query.Length == 0 ? _vm.Images :
            _vm.Images.Where(item => item.DisplayName.Contains(query, StringComparison.CurrentCultureIgnoreCase)).ToList();
        EmptyDataset.Text = query.Length == 0 ? "暂无图片" : "没有匹配的图片";
        EmptyDataset.Visibility = ImageListView.Items.Count == 0 ? Visibility.Visible : Visibility.Collapsed;
        SyncListSelection();
    }

    private void CanvasHost_DragOver(object sender, DragEventArgs e)
    {
        e.AcceptedOperation = !_openingDataset && e.DataView.Contains(StandardDataFormats.StorageItems)
            ? DataPackageOperation.Copy : DataPackageOperation.None;
        e.Handled = true;
    }

    private async void CanvasHost_Drop(object sender, DragEventArgs e)
    {
        if (_openingDataset || !e.DataView.Contains(StandardDataFormats.StorageItems)) return;
        e.Handled = true;
        string path;
        try
        {
            var items = await e.DataView.GetStorageItemsAsync();
            if (items.Count != 1 || string.IsNullOrWhiteSpace(items[0].Path))
            {
                _vm.StatusMessage = "请一次拖入一个本地文件或文件夹。";
                return;
            }
            path = items[0].Path;
        }
        catch (Exception ex) { _vm.StatusMessage = $"无法读取拖入的路径：{ex.Message}"; return; }
        await OpenDatasetAsync(path);
    }

    private async void OpenDatasetButton_Click(object sender, RoutedEventArgs e)
    {
        if (_openingDataset) return;
        var sourceBox = new TextBox { Header = "数据源", PlaceholderText = "图片、文件夹或 XML / YOLO 标签" };
        var gtBox = new TextBox { Header = "可编辑标签", PlaceholderText = "可选，留空自动匹配" };
        var predBox = new TextBox { Header = "只读对照标签", PlaceholderText = "可选，用于对照与检出率统计" };
        var panel = new StackPanel { Spacing = 12, MinWidth = 420 };
        panel.Children.Add(PathField(sourceBox));
        panel.Children.Add(PathField(gtBox));
        panel.Children.Add(PathField(predBox));
        var dlg = new ContentDialog
        {
            Title = "打开数据集",
            Content = panel,
            PrimaryButtonText = "打开",
            CloseButtonText = "取消",
            DefaultButton = ContentDialogButton.Primary,
            IsPrimaryButtonEnabled = false,
            XamlRoot = RootGrid.XamlRoot
        };
        sourceBox.TextChanged += (_, _) => dlg.IsPrimaryButtonEnabled = !string.IsNullOrWhiteSpace(sourceBox.Text);
        if (await dlg.ShowAsync() == ContentDialogResult.Primary)
        {
            await OpenDatasetAsync(sourceBox.Text.Trim(),
                string.IsNullOrWhiteSpace(gtBox.Text) ? null : gtBox.Text.Trim(),
                string.IsNullOrWhiteSpace(predBox.Text) ? null : predBox.Text.Trim());
        }
    }

    private async Task OpenDatasetAsync(string source, string? gt = null, string? prediction = null)
    {
        if (_openingDataset || _slicing || _cleaningEmptyLabels) return;
        _openingDataset = true;
        InteractionBar.IsHitTestVisible = WorkspaceGrid.IsHitTestVisible = false;
        try
        {
            CancelInlineEditor();
            StatusText.Text = "正在打开…";
            await _vm.OpenDatasetAsync(source, gt, prediction);
            ImageSearch.Text = "";
            SlicedFilesList.Items.Clear();
            SyncListSelection();
        }
        catch (Exception ex)
        {
            StatusText.Text = _vm.StatusMessage;
            await ShowMessageAsync("无法打开数据集", ex.Message);
        }
        finally
        {
            _openingDataset = false;
            InteractionBar.IsHitTestVisible = WorkspaceGrid.IsHitTestVisible = true;
        }
    }

    private async void ExportVisualsButton_Click(object sender, RoutedEventArgs e)
    {
        if (_vm.Images.Count == 0)
        {
            return;
        }
        var modeCombo = new ComboBox { Header = "导出范围", SelectedIndex = 0, HorizontalAlignment = HorizontalAlignment.Stretch };
        modeCombo.Items.Add("导出当前图片");
        modeCombo.Items.Add("导出全部图片（多核并行）");
        modeCombo.Items.Add("导出全部缺陷裁剪图（多核并行）");

        var outDirBox = new TextBox { Header = "输出文件夹路径", Text = Path.Combine(Path.GetDirectoryName(_vm.CurrentImagePath) ?? "", "Exports") };
        var panel = new StackPanel { Spacing = 12, MinWidth = 440 };
        panel.Children.Add(modeCombo);
        panel.Children.Add(PathField(outDirBox, false));

        var dlg = new ContentDialog
        {
            Title = "导出标注图片或缺陷裁剪图",
            Content = panel,
            PrimaryButtonText = "开始导出",
            CloseButtonText = "取消",
            DefaultButton = ContentDialogButton.Primary,
            XamlRoot = RootGrid.XamlRoot
        };

        if (await dlg.ShowAsync() == ContentDialogResult.Primary && !string.IsNullOrWhiteSpace(outDirBox.Text))
        {
            try
            {
                _exporting = true;
                var dir = outDirBox.Text.Trim();
                Directory.CreateDirectory(dir);
                var mode = modeCombo.SelectedIndex switch
                {
                    1 => "all_images",
                    2 => "all_crops",
                    _ => "current_image"
                };
                string[] layers = _vm.HasComparison ? ["gt", "prediction"] : ["gt"];
                var boxesSnapshot = _vm.GtBoxes.ToList();
                var curIdx = _vm.CurrentIndex;

                var summary = await Task.Run(() => _vm.Engine.ExportVisuals(
                    mode,
                    layers,
                    dir,
                    curIdx,
                    boxesSnapshot,
                    onProgress: (done, total) =>
                    {
                        DispatcherQueue.TryEnqueue(() =>
                        {
                            StatusText.Text = $"正在并行导出 PNG：{done} / {total}";
                        });
                    }));

                await ShowMessageAsync("导出完成", $"已导出 {summary.Written} 个 PNG 文件。\n目录：{dir}");
            }
            catch (Exception ex)
            {
                await ShowMessageAsync("导出失败", ex.Message);
            }
            finally { _exporting = false; }
        }
    }

    private void ModeCombo_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (AnnotationSidebar == null)
        {
            return;
        }
        var slicing = ModeCombo.SelectedIndex == 1;
        _vm.Mode = slicing ? WorkMode.PatchSlicing : WorkMode.BoundingBoxAnnotation;
        AnnotationSidebar.Visibility = slicing ? Visibility.Collapsed : Visibility.Visible;
        SlicingSidebar.Visibility = slicing ? Visibility.Visible : Visibility.Collapsed;
        CatalogButton.Visibility = DeleteButton.Visibility = SaveXmlButton.Visibility = AnnotationSidebar.Visibility;
        RunSliceButton.Visibility = SlicingSidebar.Visibility;
        InspectorToggle.IsChecked = true;
        PaneToggle_Click(InspectorToggle, e);
        RecallPanel.Visibility = !slicing && _vm.HasComparison ? Visibility.Visible : Visibility.Collapsed;
        if (slicing)
        {
            RefreshMaskTexture();
        }
        GpuCanvas.Invalidate();
    }

    private void RecallRuleCombo_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        _vm.MinCoverage = RecallRuleCombo.SelectedIndex == 1 ? 0.5 : 0.0;
    }

    private void ImageListView_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (!_openingDataset && !_suppressListSync && ImageListView.SelectedItem is DatasetItemDto image)
        {
            _vm.NavigateTo(image.Index);
        }
    }

    private void BoxListView_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (!_suppressListSync)
        {
            _vm.SelectedBoxIndex = BoxListView.SelectedIndex >= 0 ? BoxListView.SelectedIndex : null;
        }
    }

    private void FitImageButton_Click(object sender, RoutedEventArgs e) => FitImageToViewport();

    private void DeleteBoxButton_Click(object sender, RoutedEventArgs e)
    {
        _vm.DeleteSelectedBox();
        RefreshBoxListUi();
    }

    private async void ClearButton_Click(object sender, RoutedEventArgs e)
    {
        if (_openingDataset || !_vm.CanClearMask) return;
        var image = _vm.CurrentImagePath;
        var dlg = new ContentDialog
        {
            Title = "清空本图掩膜？",
            Content = "将移除本图的掩膜，不影响标注框或已导出的切片。可以撤销。",
            PrimaryButtonText = "清空本图掩膜",
            CloseButtonText = "取消",
            DefaultButton = ContentDialogButton.Close,
            XamlRoot = RootGrid.XamlRoot
        };
        if (await dlg.ShowAsync() != ContentDialogResult.Primary || image != _vm.CurrentImagePath || !_vm.CanClearMask) return;
        CancelInlineEditor();
        _vm.ClearMask();
        RefreshMaskTexture();
        GpuCanvas.Invalidate();
    }

    private void UndoButton_Click(object sender, RoutedEventArgs e)
    {
        if (_openingDataset || !_vm.CanUndo) return;
        CancelInlineEditor();
        _vm.Undo();
        RefreshBoxListUi();
        RefreshMaskTexture();
    }

    private void RedoButton_Click(object sender, RoutedEventArgs e)
    {
        if (_openingDataset || !_vm.CanRedo) return;
        CancelInlineEditor();
        _vm.Redo();
        RefreshBoxListUi();
        RefreshMaskTexture();
    }

    private async void MainWindow_Closing(
        Microsoft.UI.Windowing.AppWindow sender,
        Microsoft.UI.Windowing.AppWindowClosingEventArgs args)
    {
        if (_forceClose)
        {
            return;
        }
        CancelInlineEditor();
        if (!_vm.CanSaveAnnotations)
        {
            return;
        }
        try
        {
            _vm.FlushPendingAnnotationsOnClose();
        }
        catch (Exception ex)
        {
            args.Cancel = true;
            var dlg = new ContentDialog
            {
                Title = "关闭前保存标签失败",
                Content = $"{ex.Message}\n\n是否放弃未保存的标签修改并关闭窗口？",
                PrimaryButtonText = "仍要关闭",
                CloseButtonText = "取消",
                DefaultButton = ContentDialogButton.Close,
                XamlRoot = RootGrid.XamlRoot
            };
            if (await dlg.ShowAsync() == ContentDialogResult.Primary)
            {
                _forceClose = true;
                Close();
            }
        }
    }

    private async void CleanupEmptyLabels_Click(object sender, RoutedEventArgs e)
    {
        if (_vm.Images.Count == 0 || _openingDataset || _slicing || _exporting || _cleaningEmptyLabels)
        {
            return;
        }
        CancelInlineEditor();
        var confirm = new ContentDialog
        {
            Title = "清理当前数据集的空标签？",
            Content = "将扫描当前数据集中的全部可编辑 XML / YOLO TXT 标签，并删除没有缺陷框的文件（不影响只读对照标签和图片）。",
            PrimaryButtonText = "开始清理",
            CloseButtonText = "取消",
            DefaultButton = ContentDialogButton.Primary,
            XamlRoot = RootGrid.XamlRoot
        };
        if (await confirm.ShowAsync() != ContentDialogResult.Primary)
        {
            return;
        }

        _cleaningEmptyLabels = true;
        CleanupEmptyLabelsMenu.IsEnabled = false;
        StatusText.Text = "正在扫描并清理空标签…";
        try
        {
            var res = await _vm.CleanupEmptyLabelsAsync();
            var details = res.Deleted > 0
                ? $"已删除 {res.Deleted} 个无缺陷框的标签文件（共检查 {res.Scanned} 个标签文件）。"
                : $"未发现无缺陷框的标签文件（共检查 {res.Scanned} 个标签文件）。";
            if (res.Errors.Count > 0)
            {
                var sample = string.Join("\n", res.Errors.Take(5));
                details += $"\n\n有 {res.Errors.Count} 个文件无法处理：\n{sample}";
            }
            await ShowMessageAsync("清理空标签完成", details);
        }
        catch (Exception ex)
        {
            await ShowMessageAsync("清理空标签失败", ex.Message);
        }
        finally
        {
            _cleaningEmptyLabels = false;
            SyncUiFromViewModel(nameof(WorkspaceViewModel.CanSaveAnnotations));
        }
    }

    private async void SaveButton_Click(object sender, RoutedEventArgs e)
    {
        try
        {
            if (_vm.CurrentIndex >= 0)
            {
                _vm.SaveCurrentAnnotations();
            }
        }
        catch (Exception ex)
        {
            await ShowMessageAsync("保存失败", ex.Message);
        }
    }

    private void PrevImageButton_Click(object sender, RoutedEventArgs e) => _vm.NavigatePrevious();
    private void NextImageButton_Click(object sender, RoutedEventArgs e) => _vm.NavigateNext();

    private void SliceParam_ValueChanged(NumberBox sender, NumberBoxValueChangedEventArgs args)
    {
        if (double.IsNaN(args.NewValue))
        {
            return;
        }
        _vm.PatchWidth = (ulong)Math.Max(1, PatchWBox?.Value ?? 256);
        _vm.PatchHeight = (ulong)Math.Max(1, PatchHBox?.Value ?? 256);
        _vm.Stride = (ulong)Math.Max(1, StrideBox?.Value ?? 128);
        _vm.ThresholdPercent = (int)Math.Clamp(ThresholdBox?.Value ?? 1, 0, 100);
        GpuCanvas?.Invalidate();
    }

    private void MaskOpacitySlider_ValueChanged(object sender, Microsoft.UI.Xaml.Controls.Primitives.RangeBaseValueChangedEventArgs e)
    {
        _vm.MaskOpacityPercent = (byte)Math.Clamp(e.NewValue, 0, 100);
        GpuCanvas?.Invalidate();
    }

    private void MarkNormalCell_Click(object sender, RoutedEventArgs e)
    {
        if (_vm.Images.Count == 0) return;
        RefreshMaskTexture(_vm.RecordCellDefect(false));
        GpuCanvas.Invalidate();
    }

    private void MarkDefectCell_Click(object sender, RoutedEventArgs e)
    {
        if (_vm.Images.Count == 0) return;
        RefreshMaskTexture(_vm.RecordCellDefect(true));
        GpuCanvas.Invalidate();
    }

    private async void RunSlice_Click(object sender, RoutedEventArgs e)
    {
        if (_vm.CurrentIndex < 0)
        {
            return;
        }
        _slicing = true;
        RunSliceButton.IsEnabled = false;
        SliceProgressBar.Value = 0;
        try
        {
            var idx = _vm.CurrentIndex;
            var pw = _vm.PatchWidth;
            var ph = _vm.PatchHeight;
            var st = _vm.Stride;
            var th = _vm.ThresholdPercent / 100.0;
            var nd = _vm.NormalDir;
            var ad = _vm.AbnormalDir;

            var res = await Task.Run(() => _vm.Engine.SliceImage(
                idx,
                pw,
                ph,
                st,
                th,
                nd,
                ad,
                pct => DispatcherQueue.TryEnqueue(() => SliceProgressBar.Value = pct)));

            SlicedFilesList.Items.Clear();
            foreach (var p in res.AbnormalPaths)
            {
                SlicedFilesList.Items.Add($"[Abnormal] {Path.GetFileName(p)}");
            }
            foreach (var p in res.NormalPaths)
            {
                SlicedFilesList.Items.Add($"[Normal] {Path.GetFileName(p)}");
            }
            await ShowMessageAsync("并行切分完成", $"Normal: {res.NormalPaths.Count}\nAbnormal: {res.AbnormalPaths.Count}");
        }
        catch (Exception ex)
        {
            await ShowMessageAsync("切分失败", ex.Message);
        }
        finally
        {
            _slicing = false;
            RunSliceButton.IsEnabled = true;
        }
    }

    private async Task ShowMessageAsync(string title, string content)
    {
        var dlg = new ContentDialog
        {
            Title = title,
            Content = content,
            CloseButtonText = "确定",
            XamlRoot = RootGrid.XamlRoot
        };
        await dlg.ShowAsync();
    }

    private static Color LabelPaletteColor(string label) => label switch
    {
        "掉漆" => Colors.Yellow,
        "划痕" => Colors.Red,
        "污渍" => Colors.DodgerBlue,
        "其他" => Colors.LimeGreen,
        _ => Color.FromArgb(255, 73, 186, 255)
    };

    private static Color ParseHexColor(string hex, Color fallback)
    {
        var s = hex.Trim().TrimStart('#');
        if (s.Length == 6
            && byte.TryParse(s[0..2], System.Globalization.NumberStyles.HexNumber, null, out var r)
            && byte.TryParse(s[2..4], System.Globalization.NumberStyles.HexNumber, null, out var g)
            && byte.TryParse(s[4..6], System.Globalization.NumberStyles.HexNumber, null, out var b))
        {
            return Color.FromArgb(255, r, g, b);
        }
        return fallback;
    }
}
