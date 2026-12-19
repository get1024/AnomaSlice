using System.Collections.ObjectModel;
using System.ComponentModel;
using System.Runtime.CompilerServices;

namespace AnomaSlice.Interop;

public enum WorkMode
{
    BoundingBoxAnnotation = 0,
    PatchSlicing = 1
}

public enum LabelTypingDecision
{
    ManualEnterRequired,
    AutoConfirmNow,
    Wait800MsForLongerToken
}

/// <summary>
/// Platform-native Windows ViewModel driving <c>AnomaSlice.WinUI</c> over the zero-copy Rust <see cref="AnomaEngineSession"/>.
/// Supports arbitrary image resolutions (&gt;5120x5120 / 16K+) and virtualized 10,000+ image lists.
/// </summary>
public sealed class WorkspaceViewModel : INotifyPropertyChanged, IDisposable
{
    private readonly AnomaEngineSession _session;
    private readonly List<List<AnnotationBoxDto>> _boxUndoStack = [];
    private readonly List<List<AnnotationBoxDto>> _boxRedoStack = [];
    private CancellationTokenSource? _metricsCts;

    private MaskGridStatusDto? _maskStatus;
    private readonly HashSet<string> _editedMasks = new();
    public bool HasEditedMasks => _editedMasks.Count > 0;
    public bool CanUndo => Mode == WorkMode.BoundingBoxAnnotation ? _boxUndoStack.Count != 0 : _maskStatus?.CanUndo == true;
    public bool CanRedo => Mode == WorkMode.BoundingBoxAnnotation ? _boxRedoStack.Count != 0 : _maskStatus?.CanRedo == true;
    public bool CanClearMask => Mode == WorkMode.PatchSlicing && _maskStatus?.MarkedPixels > 0;

    private WorkMode _mode = WorkMode.BoundingBoxAnnotation;
    private int _currentIndex = -1;
    private string _currentImagePath = string.Empty;
    private ulong _imageWidth;
    private ulong _imageHeight;
    private int? _selectedBoxIndex;
    private bool _boxesDirty;
    private bool _annotationsLoaded;
    private bool _gtExistsOnDisk;
    private bool _gtCanRetryDelete;
    private string _gtPath = string.Empty;
    private bool _hasComparison;
    private string _statusMessage = "就绪";
    private string _recallBadgeText = string.Empty;
    private double _minCoverage;
    private ulong _patchWidth = 256;
    private ulong _patchHeight = 256;
    private ulong _stride = 128;
    private int _thresholdPercent = 1;
    private byte _maskOpacityPercent = 50;
    private ulong _currentCellIndex;
    private ulong _totalCells;
    private string _normalDir = string.Empty;
    private string _abnormalDir = string.Empty;

    private int _datasetMatched;
    private int _datasetTotalGt;
    private int _datasetTotalPred;
    private SingleImageMetricsDto _baselineCurrentImageMetrics = new(0, 0, 0);

    public WorkspaceViewModel(ulong cacheBudgetBytes = 1536UL * 1024 * 1024)
    {
        _session = new AnomaEngineSession(cacheBudgetBytes);
    }

    public AnomaEngineSession Engine => _session;

    public ObservableCollection<DatasetItemDto> Images { get; } = [];
    public ObservableCollection<AnnotationBoxDto> GtBoxes { get; } = [];
    public ObservableCollection<AnnotationBoxDto> PredictionBoxes { get; } = [];

    public event PropertyChangedEventHandler? PropertyChanged;

    public WorkMode Mode
    {
        get => _mode;
        set
        {
            if (_mode != value)
            {
                CancelClearShortcut();
                _mode = value;
                if (value == WorkMode.PatchSlicing) RefreshGridInfo();
                OnPropertyChanged();
            }
        }
    }

    public int CurrentIndex
    {
        get => _currentIndex;
        private set
        {
            if (_currentIndex != value)
            {
                _currentIndex = value;
                OnPropertyChanged();
                OnPropertyChanged(nameof(PositionSummary));
                OnPropertyChanged(nameof(CanSaveAnnotations));
            }
        }
    }

    public string CurrentImagePath
    {
        get => _currentImagePath;
        private set { CancelClearShortcut(); _currentImagePath = value; OnPropertyChanged(); }
    }

    public ulong ImageWidth
    {
        get => _imageWidth;
        private set { _imageWidth = value; OnPropertyChanged(); }
    }

    public ulong ImageHeight
    {
        get => _imageHeight;
        private set { _imageHeight = value; OnPropertyChanged(); }
    }

    public int? SelectedBoxIndex
    {
        get => _selectedBoxIndex;
        set
        {
            var normalized = value is >= 0 && value < GtBoxes.Count ? value : null;
            if (_selectedBoxIndex != normalized)
            {
                _selectedBoxIndex = normalized;
                OnPropertyChanged();
            }
        }
    }

    public bool BoxesDirty
    {
        get => _boxesDirty;
        private set
        {
            _boxesDirty = value;
            OnPropertyChanged();
            OnPropertyChanged(nameof(CanSaveAnnotations));
        }
    }

    public bool CanSaveAnnotations => _annotationsLoaded && CurrentIndex >= 0 && (BoxesDirty || _gtCanRetryDelete);

    public bool HasComparison
    {
        get => _hasComparison;
        private set { _hasComparison = value; OnPropertyChanged(); }
    }

    public string StatusMessage
    {
        get => _statusMessage;
        set { _statusMessage = value; OnPropertyChanged(); }
    }

    public string RecallBadgeText
    {
        get => _recallBadgeText;
        private set { _recallBadgeText = value; OnPropertyChanged(); }
    }

    public double MinCoverage
    {
        get => _minCoverage;
        set
        {
            if (Math.Abs(_minCoverage - value) > 1e-9)
            {
                _minCoverage = value;
                OnPropertyChanged();
                _ = RefreshDatasetMetricsAsync();
            }
        }
    }

    public ulong PatchWidth
    {
        get => _patchWidth;
        set { _patchWidth = Math.Max(1UL, value); OnPropertyChanged(); }
    }

    public ulong PatchHeight
    {
        get => _patchHeight;
        set { _patchHeight = Math.Max(1UL, value); OnPropertyChanged(); }
    }

    public ulong Stride
    {
        get => _stride;
        set
        {
            var next = Math.Max(1UL, value);
            if (_stride != next)
            {
                _stride = next;
                OnPropertyChanged();
                RefreshGridInfo();
            }
        }
    }

    public int ThresholdPercent
    {
        get => _thresholdPercent;
        set { _thresholdPercent = Math.Clamp(value, 0, 100); OnPropertyChanged(); }
    }

    public byte MaskOpacityPercent
    {
        get => _maskOpacityPercent;
        set { _maskOpacityPercent = Math.Clamp(value, (byte)0, (byte)100); OnPropertyChanged(); }
    }

    public ulong CurrentCellIndex
    {
        get => _currentCellIndex;
        set { _currentCellIndex = value; OnPropertyChanged(); }
    }

    public ulong TotalCells
    {
        get => _totalCells;
        private set { _totalCells = value; OnPropertyChanged(); }
    }

    public string NormalDir
    {
        get => _normalDir;
        set { _normalDir = value; OnPropertyChanged(); }
    }

    public string AbnormalDir
    {
        get => _abnormalDir;
        set { _abnormalDir = value; OnPropertyChanged(); }
    }

    public string PositionSummary =>
        Images.Count == 0 || CurrentIndex < 0
            ? "尚未打开数据集"
            : $"{Path.GetFileName(CurrentImagePath)}  ·  {CurrentIndex + 1} / {Images.Count}";

    public async Task OpenDatasetAsync(
        string sourcePath,
        string? gtSource = null,
        string? predictionSource = null,
        CancellationToken ct = default)
    {
        if (CanSaveAnnotations)
        {
            SaveCurrentAnnotations();
        }

        var result = await _session.OpenDatasetAsync(sourcePath, gtSource, predictionSource, ct);
        _editedMasks.Clear();
        Images.Clear();
        foreach (var item in result.Images)
        {
            Images.Add(item);
        }

        HasComparison = result.HasComparison;
        NormalDir = result.DefaultNormalDir;
        AbnormalDir = result.DefaultAbnormalDir;
        CurrentIndex = -1;

        if (Images.Count > 0)
        {
            LoadImageAtIndex(result.InitialIndex);
        }

        if (HasComparison)
        {
            await RefreshDatasetMetricsAsync();
        }
        else
        {
            RecallBadgeText = string.Empty;
        }
    }

    public void NavigateNext() => NavigateTo(CurrentIndex + 1);
    public void NavigatePrevious() => NavigateTo(CurrentIndex - 1);

    public void NavigateTo(int targetIndex)
    {
        if (targetIndex < 0 || targetIndex >= Images.Count || targetIndex == CurrentIndex)
        {
            return;
        }
        if (CanSaveAnnotations)
        {
            SaveCurrentAnnotations();
        }
        LoadImageAtIndex(targetIndex);
    }

    private void LoadImageAtIndex(int index)
    {
        _annotationsLoaded = false;
        _gtExistsOnDisk = false;
        _gtCanRetryDelete = false;
        _gtPath = string.Empty;
        GtBoxes.Clear();
        PredictionBoxes.Clear();
        _boxUndoStack.Clear();
        _boxRedoStack.Clear();
        BoxesDirty = false;
        SelectedBoxIndex = null;

        CurrentIndex = index;
        var item = Images[index];
        CurrentImagePath = item.Path;

        var loaded = _session.LoadAnnotations(index);
        ImageWidth = loaded.ImageWidth;
        ImageHeight = loaded.ImageHeight;
        _gtPath = loaded.GtPath;
        _gtExistsOnDisk = loaded.GtExists;

        foreach (var b in loaded.GtBoxes)
        {
            GtBoxes.Add(b);
        }

        foreach (var p in loaded.PredictionBoxes)
        {
            PredictionBoxes.Add(p);
        }

        _gtCanRetryDelete = _gtExistsOnDisk && GtBoxes.Count == 0 && !string.IsNullOrEmpty(loaded.GtCleanupError);
        _annotationsLoaded = true;

        if (HasComparison)
        {
            _baselineCurrentImageMetrics = AnomaEngineSession.EvaluateImageMetrics(
                GtBoxes.ToList(),
                PredictionBoxes.ToList(),
                MinCoverage);
        }

        RefreshGridInfo();
        CurrentCellIndex = 0;

        // Trigger asynchronous background decode of adjacent +-2 images for <5ms A/D switching!
        _session.PrefetchAround(index, radius: 2, overviewMaxDim: 4096);

        StatusMessage = !string.IsNullOrEmpty(loaded.GtCleanupError)
            ? $"当前无缺陷框，但自动删除 {Path.GetFileName(_gtPath)} 失败：{loaded.GtCleanupError}"
            : loaded.GtDeletedOnLoad
                ? $"当前无缺陷框，已自动删除 {Path.GetFileName(_gtPath)}。"
                : _gtExistsOnDisk
                    ? $"可编辑标签 · {Path.GetFileName(_gtPath)}（{GtBoxes.Count} 个框）"
                    : $"当前无标签（有框后保存为 {Path.GetFileName(_gtPath)}）";
        OnPropertyChanged(nameof(CanSaveAnnotations));
    }

    public LabelTypingDecision InspectTypedToken(string rawInput, out string resolvedLabel)
    {
        resolvedLabel = string.Empty;
        var token = rawInput.Trim();
        if (string.IsNullOrEmpty(token))
        {
            return LabelTypingDecision.ManualEnterRequired;
        }
        var res = _session.ResolveLabelToken(token);
        resolvedLabel = res.Resolved;
        if (!res.IsAlias)
        {
            return LabelTypingDecision.ManualEnterRequired;
        }
        return res.HasLongerToken
            ? LabelTypingDecision.Wait800MsForLongerToken
            : LabelTypingDecision.AutoConfirmNow;
    }

    public void AddBox(double x, double y, double width, double height, string rawLabel)
    {
        if (!_annotationsLoaded || CurrentIndex < 0)
        {
            throw new InvalidOperationException("当前图片标注尚未加载完成。");
        }
        var resolved = _session.ResolveLabelToken(rawLabel);
        if (string.IsNullOrWhiteSpace(resolved.Resolved))
        {
            throw new InvalidOperationException("标签不能为空");
        }
        PushBoxUndo();
        var clampedX = Math.Clamp(Math.Floor(x), 0, Math.Max(0, (double)ImageWidth - 1));
        var clampedY = Math.Clamp(Math.Floor(y), 0, Math.Max(0, (double)ImageHeight - 1));
        var clampedW = Math.Max(1, Math.Min(Math.Ceiling(width), ImageWidth - clampedX));
        var clampedH = Math.Max(1, Math.Min(Math.Ceiling(height), ImageHeight - clampedY));

        GtBoxes.Add(new AnnotationBoxDto
        {
            SourceId = null,
            Label = resolved.Resolved,
            Bbox = [clampedX, clampedY, clampedW, clampedH],
            Color = resolved.Color
        });
        SelectedBoxIndex = GtBoxes.Count - 1;
        OnBoxesMutated();
    }

    public void RenameBox(int index, string rawLabel, bool preserveIfUnmodified = false)
    {
        if (index < 0 || index >= GtBoxes.Count)
        {
            return;
        }
        var current = GtBoxes[index];
        var nextLabel = preserveIfUnmodified && rawLabel.Trim() == current.Label
            ? current.Label
            : _session.ResolveLabelToken(rawLabel).Resolved;
        if (nextLabel == current.Label)
        {
            return;
        }
        PushBoxUndo();
        GtBoxes[index] = current with { Label = nextLabel };
        SelectedBoxIndex = index;
        OnBoxesMutated();
    }

    public void DeleteSelectedBox()
    {
        if (SelectedBoxIndex is not int idx || idx < 0 || idx >= GtBoxes.Count)
        {
            return;
        }
        PushBoxUndo();
        GtBoxes.RemoveAt(idx);
        SelectedBoxIndex = null;
        OnBoxesMutated();
    }

    private long? _firstClearPress;

    public void CancelClearShortcut() => _firstClearPress = null;

    public bool PressClearShortcut(long nowMs, bool isRepeat)
    {
        var first = _firstClearPress;
        CancelClearShortcut();
        if (isRepeat || Mode != WorkMode.BoundingBoxAnnotation || CurrentIndex < 0 || GtBoxes.Count == 0)
            return false;

        if (first.HasValue && nowMs - first.Value is >= 0 and <= 500)
        {
            ClearAllBoxes();
            return true;
        }
        _firstClearPress = nowMs;
        return false;
    }

    public void ClearAllBoxes()
    {
        if (GtBoxes.Count == 0)
        {
            return;
        }
        PushBoxUndo();
        GtBoxes.Clear();
        SelectedBoxIndex = null;
        OnBoxesMutated();
    }

    public void Undo()
    {
        if (Mode == WorkMode.BoundingBoxAnnotation)
        {
            if (_boxUndoStack.Count == 0)
            {
                return;
            }
            _boxRedoStack.Add(GtBoxes.ToList());
            var prev = _boxUndoStack[^1];
            _boxUndoStack.RemoveAt(_boxUndoStack.Count - 1);
            ReplaceBoxes(prev);
            OnBoxesMutated();
        }
        else if (!string.IsNullOrEmpty(CurrentImagePath))
        {
            UpdateMask("undo");
        }
    }

    public void Redo()
    {
        if (Mode == WorkMode.BoundingBoxAnnotation)
        {
            if (_boxRedoStack.Count == 0)
            {
                return;
            }
            _boxUndoStack.Add(GtBoxes.ToList());
            var next = _boxRedoStack[^1];
            _boxRedoStack.RemoveAt(_boxRedoStack.Count - 1);
            ReplaceBoxes(next);
            OnBoxesMutated();
        }
        else if (!string.IsNullOrEmpty(CurrentImagePath))
        {
            UpdateMask("redo");
        }
    }

    public SaveAnnotationsResultDto SaveCurrentAnnotations()
    {
        if (CurrentIndex < 0 || !_annotationsLoaded)
        {
            throw new InvalidOperationException("尚未加载当前图片标注");
        }
        var res = _session.SaveAnnotations(CurrentIndex, GtBoxes.ToList());
        _gtExistsOnDisk = res.Exists;
        _gtCanRetryDelete = false;
        BoxesDirty = false;
        OnPropertyChanged(nameof(CanSaveAnnotations));
        StatusMessage = res.Deleted
            ? $"当前无标签，已删除 {Path.GetFileName(res.GtPath)}。"
            : res.Exists
                ? $"可编辑标签已保存，当前 {res.BoxCount} 个框。"
                : "当前无标签，未创建标签文件。";
        return res;
    }

    public void FlushPendingAnnotationsOnClose()
    {
        if (CanSaveAnnotations)
        {
            SaveCurrentAnnotations();
        }
    }

    public async Task<CleanupEmptyLabelsResultDto> CleanupEmptyLabelsAsync(CancellationToken ct = default)
    {
        if (Images.Count == 0)
        {
            return new CleanupEmptyLabelsResultDto(0, 0, [], [], false);
        }

        string? flushedDeletedPath = null;
        if (CanSaveAnnotations)
        {
            var saved = SaveCurrentAnnotations();
            if (saved.Deleted)
            {
                flushedDeletedPath = saved.GtPath;
            }
        }

        var raw = await _session.CleanupEmptyLabelsAsync(ct);
        var deletedPaths = new List<string>(raw.DeletedPaths);
        var scanned = raw.Scanned;
        if (!string.IsNullOrEmpty(flushedDeletedPath)
            && !deletedPaths.Contains(flushedDeletedPath, StringComparer.OrdinalIgnoreCase))
        {
            deletedPaths.Insert(0, flushedDeletedPath);
            scanned++;
        }

        var result = new CleanupEmptyLabelsResultDto(
            scanned,
            deletedPaths.Count,
            deletedPaths,
            raw.Errors,
            raw.Cancelled);

        if (CurrentIndex >= 0
            && !string.IsNullOrEmpty(_gtPath)
            && deletedPaths.Contains(_gtPath, StringComparer.OrdinalIgnoreCase))
        {
            _gtExistsOnDisk = false;
            _gtCanRetryDelete = false;
            OnPropertyChanged(nameof(CanSaveAnnotations));
        }

        StatusMessage = result.Deleted > 0
            ? result.Errors.Count == 0
                ? $"已清理 {result.Deleted} 个空标签文件（共检查 {result.Scanned} 个）。"
                : $"已清理 {result.Deleted} 个空标签文件，{result.Errors.Count} 个无法处理。"
            : result.Errors.Count == 0
                ? $"未发现空标签文件（共检查 {result.Scanned} 个）。"
                : $"空标签清理存在 {result.Errors.Count} 个异常：{result.Errors[0]}";
        return result;
    }

    public async Task RefreshDatasetMetricsAsync()
    {
        if (!HasComparison)
        {
            RecallBadgeText = string.Empty;
            return;
        }
        _metricsCts?.Cancel();
        _metricsCts?.Dispose();
        var cts = new CancellationTokenSource();
        _metricsCts = cts;
        RecallBadgeText = "数据集缺陷检出率  统计中…";

        try
        {
            var res = await _session.ScanDatasetMetricsAsync(MinCoverage, cts.Token);
            if (cts.IsCancellationRequested)
            {
                return;
            }
            _datasetMatched = res.TotalMatched;
            _datasetTotalGt = res.TotalGt;
            _datasetTotalPred = res.TotalPredicted;

            if (CurrentIndex >= 0)
            {
                _baselineCurrentImageMetrics = AnomaEngineSession.EvaluateImageMetrics(
                    GtBoxes.ToList(),
                    PredictionBoxes.ToList(),
                    MinCoverage);
            }
            FormatRecallBadge(res.ErrorCount);
        }
        catch (OperationCanceledException)
        {
        }
    }

    private MaskGridStatusDto UpdateMask(string action, ulong index = 0, byte value = 0)
    {
        _maskStatus = _session.MaskAction(action, CurrentImagePath, ImageWidth, ImageHeight, Stride, index, value);
        if (_maskStatus.Dirty) _editedMasks.Add(CurrentImagePath);
        else _editedMasks.Remove(CurrentImagePath);
        TotalCells = _maskStatus.TotalCells;
        OnPropertyChanged(nameof(CanUndo));
        OnPropertyChanged(nameof(CanRedo));
        OnPropertyChanged(nameof(CanClearMask));
        return _maskStatus;
    }

    public void ClearMask()
    {
        if (!CanClearMask) return;
        UpdateMask("clear");
        CurrentCellIndex = 0;
    }

    public MaskGridStatusDto RecordCellDefect(bool isDefect)
    {
        var status = UpdateMask("fill_cell", CurrentCellIndex, isDefect ? (byte)255 : (byte)0);
        if (CurrentCellIndex < TotalCells)
        {
            CurrentCellIndex++;
        }
        return status;
    }

    private void RefreshGridInfo()
    {
        if (string.IsNullOrEmpty(CurrentImagePath) || ImageWidth == 0 || ImageHeight == 0)
        {
            _maskStatus = null;
            TotalCells = 0;
            return;
        }
        if (Mode != WorkMode.PatchSlicing)
        {
            TotalCells = (1 + (ImageWidth - 1) / Stride) * (1 + (ImageHeight - 1) / Stride);
            return;
        }
        UpdateMask("init");
        if (CurrentCellIndex >= TotalCells) CurrentCellIndex = 0;
    }

    private void PushBoxUndo()
    {
        if (_boxUndoStack.Count >= 100)
        {
            _boxUndoStack.RemoveAt(0);
        }
        _boxUndoStack.Add(GtBoxes.ToList());
        _boxRedoStack.Clear();
    }

    private void ReplaceBoxes(List<AnnotationBoxDto> list)
    {
        GtBoxes.Clear();
        foreach (var item in list)
        {
            GtBoxes.Add(item);
        }
        SelectedBoxIndex = null;
    }

    private void OnBoxesMutated()
    {
        CancelClearShortcut();
        OnPropertyChanged(nameof(CanUndo));
        OnPropertyChanged(nameof(CanRedo));
        BoxesDirty = true;
        StatusMessage = GtBoxes.Count == 0 && _gtExistsOnDisk
            ? $"当前无标签，保存或切图后将删除 {Path.GetFileName(_gtPath)}。"
            : "有未保存的标签修改。";

        if (HasComparison)
        {
            var now = AnomaEngineSession.EvaluateImageMetrics(GtBoxes.ToList(), PredictionBoxes.ToList(), MinCoverage);
            _datasetMatched += now.Matched - _baselineCurrentImageMetrics.Matched;
            _datasetTotalGt += now.GtCount - _baselineCurrentImageMetrics.GtCount;
            _datasetTotalPred += now.PredCount - _baselineCurrentImageMetrics.PredCount;
            _baselineCurrentImageMetrics = now;
            FormatRecallBadge(0);
        }
    }

    private void FormatRecallBadge(int errorCount)
    {
        if (errorCount > 0)
        {
            RecallBadgeText = $"数据集缺陷检出率  —    {errorCount} 张图片无法统计";
            return;
        }
        var rate = _datasetTotalGt > 0
            ? $"{(double)_datasetMatched / _datasetTotalGt:P1}"
            : "—";
        var fn = Math.Max(0, _datasetTotalGt - _datasetMatched);
        var fp = Math.Max(0, _datasetTotalPred - _datasetMatched);
        RecallBadgeText = $"数据集缺陷检出率  {rate}    正确匹配 {_datasetMatched} / 人工标注 {_datasetTotalGt}    漏检 {fn}    多检 {fp}";
    }

    private void OnPropertyChanged([CallerMemberName] string? name = null) =>
        PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(name));

    public void Dispose()
    {
        _metricsCts?.Cancel();
        _metricsCts?.Dispose();
        _session.Dispose();
    }
}
