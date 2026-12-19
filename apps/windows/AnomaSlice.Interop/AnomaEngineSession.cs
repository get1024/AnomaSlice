using System.Text.Json;

namespace AnomaSlice.Interop;

/// <summary>
/// Zero-copy RAII wrapper around a Rust-owned BGRA8 image buffer (<see cref="RawImageBuffer"/>).
/// Directly exposes <see cref="AsReadOnlySpan"/> for GPU upload to Win2D CanvasBitmap / WriteableBitmap.
/// </summary>
public sealed unsafe class NativeBgraBuffer : IDisposable
{
    private RawImageBuffer* _ptr;

    internal NativeBgraBuffer(RawImageBuffer* ptr)
    {
        _ptr = ptr;
    }

    public ulong Width => _ptr != null ? _ptr->Width : 0;
    public ulong Height => _ptr != null ? _ptr->Height : 0;
    public ulong OriginalWidth => _ptr != null ? _ptr->OriginalWidth : 0;
    public ulong OriginalHeight => _ptr != null ? _ptr->OriginalHeight : 0;
    public int ByteLength => _ptr != null ? checked((int)_ptr->ByteLen) : 0;
    public nint DataPointer => _ptr != null ? (nint)_ptr->Data : 0;

    public ReadOnlySpan<byte> AsReadOnlySpan()
    {
        ObjectDisposedException.ThrowIf(_ptr == null, this);
        return new ReadOnlySpan<byte>(_ptr->Data, checked((int)_ptr->ByteLen));
    }

    public void Dispose()
    {
        var p = _ptr;
        _ptr = null;
        if (p != null)
        {
            NativeMethods.anomaslice_buffer_free(p);
        }
        GC.SuppressFinalize(this);
    }

    ~NativeBgraBuffer() => Dispose();
}

/// <summary>
/// Cancellable token bridging .NET <see cref="CancellationToken"/> to Rust Rayon parallel loops.
/// </summary>
public sealed class NativeCancelScope : IDisposable
{
    private nint _handle;
    private CancellationTokenRegistration _reg;

    public NativeCancelScope(CancellationToken ct = default)
    {
        _handle = NativeMethods.anomaslice_cancel_token_new();
        if (ct.CanBeCanceled)
        {
            _reg = ct.Register(() =>
            {
                var h = Volatile.Read(ref _handle);
                if (h != 0)
                {
                    NativeMethods.anomaslice_cancel_token_cancel(h);
                }
            });
        }
    }

    public nint Handle => _handle;

    public void Cancel()
    {
        var h = Volatile.Read(ref _handle);
        if (h != 0)
        {
            NativeMethods.anomaslice_cancel_token_cancel(h);
        }
    }

    public void Dispose()
    {
        _reg.Dispose();
        var h = Interlocked.Exchange(ref _handle, 0);
        if (h != 0)
        {
            NativeMethods.anomaslice_cancel_token_free(h);
        }
        GC.SuppressFinalize(this);
    }

    ~NativeCancelScope() => Dispose();
}

/// <summary>
/// High-level thread-safe C# session wrapping the Rust <c>AnomaEngine</c>.
/// </summary>
public sealed unsafe class AnomaEngineSession : IDisposable
{
    private static readonly JsonSerializerOptions JsonOpts = new()
    {
        PropertyNamingPolicy = null,
        PropertyNameCaseInsensitive = true
    };

    private nint _engine;

    public AnomaEngineSession(ulong cacheBudgetBytes = 1536UL * 1024 * 1024)
    {
        _engine = NativeMethods.anomaslice_engine_new(cacheBudgetBytes);
        if (_engine == 0)
        {
            throw new InvalidOperationException("Failed to initialize native AnomaSlice Rust engine.");
        }
    }

    private nint Handle
    {
        get
        {
            ObjectDisposedException.ThrowIf(_engine == 0, this);
            return _engine;
        }
    }

    private static T UnwrapEnvelope<T>(nint rawJsonPtr)
    {
        var json = NativeMethods.ConsumeRustString(rawJsonPtr);
        var env = JsonSerializer.Deserialize<FfiEnvelope<T>>(json, JsonOpts)
                  ?? throw new InvalidOperationException("Invalid empty FFI response from Rust core.");
        if (!env.Ok)
        {
            throw new InvalidOperationException(env.Error ?? "Unknown Rust engine error.");
        }
        return env.Data!;
    }

    public OpenDatasetResultDto OpenDataset(
        string sourcePath,
        string? gtSource = null,
        string? predictionSource = null,
        CancellationToken ct = default)
    {
        var payload = JsonSerializer.Serialize(new
        {
            source_path = sourcePath,
            gt_source = gtSource,
            prediction_source = predictionSource
        });
        var utf8 = NativeMethods.ToNullTerminatedUtf8(payload);
        using var cancel = new NativeCancelScope(ct);
        fixed (byte* p = utf8)
        {
            return UnwrapEnvelope<OpenDatasetResultDto>(
                NativeMethods.anomaslice_open_dataset_json(Handle, p, cancel.Handle));
        }
    }

    public Task<OpenDatasetResultDto> OpenDatasetAsync(
        string sourcePath,
        string? gtSource = null,
        string? predictionSource = null,
        CancellationToken ct = default) =>
        Task.Run(() => OpenDataset(sourcePath, gtSource, predictionSource, ct), ct);

    public void PrefetchAround(int centerIndex, int radius = 2, ulong overviewMaxDim = 4096)
    {
        if (centerIndex >= 0)
        {
            NativeMethods.anomaslice_prefetch_around(Handle, (nuint)centerIndex, (nuint)Math.Max(0, radius), overviewMaxDim);
        }
    }

    public NativeBgraBuffer DecodeOverviewBgra8(string imagePath, ulong maxDim = 4096)
    {
        var utf8 = NativeMethods.ToNullTerminatedUtf8(imagePath);
        fixed (byte* p = utf8)
        {
            var buf = NativeMethods.anomaslice_decode_overview_bgra8(Handle, p, maxDim, out var errPtr);
            if (buf == null)
            {
                var msg = NativeMethods.ConsumeRustString(errPtr);
                throw new InvalidOperationException(string.IsNullOrEmpty(msg) ? $"无法读取图片：{imagePath}" : msg);
            }
            return new NativeBgraBuffer(buf);
        }
    }

    public NativeBgraBuffer DecodeRegionBgra8(string imagePath, ulong x, ulong y, ulong width, ulong height)
    {
        var utf8 = NativeMethods.ToNullTerminatedUtf8(imagePath);
        fixed (byte* p = utf8)
        {
            var buf = NativeMethods.anomaslice_decode_region_bgra8(Handle, p, x, y, width, height, out var errPtr);
            if (buf == null)
            {
                var msg = NativeMethods.ConsumeRustString(errPtr);
                throw new InvalidOperationException(string.IsNullOrEmpty(msg) ? "视口裁剪失败" : msg);
            }
            return new NativeBgraBuffer(buf);
        }
    }

    public LoadedAnnotationsDto LoadAnnotations(int index) =>
        UnwrapEnvelope<LoadedAnnotationsDto>(NativeMethods.anomaslice_load_annotations_json(Handle, (nuint)index));

    public SaveAnnotationsResultDto SaveAnnotations(int index, IReadOnlyList<AnnotationBoxDto> boxes)
    {
        var json = JsonSerializer.Serialize(boxes, JsonOpts);
        var utf8 = NativeMethods.ToNullTerminatedUtf8(json);
        fixed (byte* p = utf8)
        {
            return UnwrapEnvelope<SaveAnnotationsResultDto>(
                NativeMethods.anomaslice_save_annotations_json(Handle, (nuint)index, p));
        }
    }

    public CleanupEmptyLabelsResultDto CleanupEmptyLabels(CancellationToken ct = default)
    {
        using var cancel = new NativeCancelScope(ct);
        return UnwrapEnvelope<CleanupEmptyLabelsResultDto>(
            NativeMethods.anomaslice_cleanup_empty_labels_json(Handle, cancel.Handle));
    }

    public Task<CleanupEmptyLabelsResultDto> CleanupEmptyLabelsAsync(CancellationToken ct = default) =>
        Task.Run(() => CleanupEmptyLabels(ct), ct);

    public DatasetMetricsResultDto ScanDatasetMetrics(double minCoverage = 0.0, CancellationToken ct = default)
    {
        using var cancel = new NativeCancelScope(ct);
        return UnwrapEnvelope<DatasetMetricsResultDto>(
            NativeMethods.anomaslice_scan_dataset_metrics_json(Handle, minCoverage, cancel.Handle));
    }

    public Task<DatasetMetricsResultDto> ScanDatasetMetricsAsync(double minCoverage = 0.0, CancellationToken ct = default) =>
        Task.Run(() => ScanDatasetMetrics(minCoverage, ct), ct);

    public static SingleImageMetricsDto EvaluateImageMetrics(
        IReadOnlyList<AnnotationBoxDto> gtBoxes,
        IReadOnlyList<AnnotationBoxDto> predBoxes,
        double minCoverage = 0.0)
    {
        var gtUtf8 = NativeMethods.ToNullTerminatedUtf8(JsonSerializer.Serialize(gtBoxes, JsonOpts));
        var prUtf8 = NativeMethods.ToNullTerminatedUtf8(JsonSerializer.Serialize(predBoxes, JsonOpts));
        fixed (byte* g = gtUtf8)
        fixed (byte* p = prUtf8)
        {
            return UnwrapEnvelope<SingleImageMetricsDto>(
                NativeMethods.anomaslice_evaluate_image_metrics_json(g, p, minCoverage));
        }
    }

    public CatalogResolveDto GetCatalog(bool previewDefaults = false)
    {
        var action = previewDefaults ? "preview_defaults" : "get";
        var utf8 = NativeMethods.ToNullTerminatedUtf8(JsonSerializer.Serialize(new { action }));
        fixed (byte* p = utf8)
        {
            return UnwrapEnvelope<CatalogResolveDto>(NativeMethods.anomaslice_catalog_action_json(Handle, p));
        }
    }

    public CatalogResolveDto ResolveLabelToken(string token)
    {
        var utf8 = NativeMethods.ToNullTerminatedUtf8(JsonSerializer.Serialize(new { action = "resolve", token }));
        fixed (byte* p = utf8)
        {
            return UnwrapEnvelope<CatalogResolveDto>(NativeMethods.anomaslice_catalog_action_json(Handle, p));
        }
    }

    public CatalogResolveDto SetCatalog(IReadOnlyList<LabelRecordDto> records)
    {
        var utf8 = NativeMethods.ToNullTerminatedUtf8(JsonSerializer.Serialize(new { action = "set", records }, JsonOpts));
        fixed (byte* p = utf8)
        {
            return UnwrapEnvelope<CatalogResolveDto>(NativeMethods.anomaslice_catalog_action_json(Handle, p));
        }
    }

    public UpdateAsset SelectUpdate(ReleaseUpdateResult release)
    {
        var payload = JsonSerializer.Serialize(new
        {
            action = "check_release",
            release_json = release.Metadata,
            current_version = ReleaseUpdateService.CurrentVersion,
            os_name = "windows",
            arch_name = System.Runtime.InteropServices.RuntimeInformation.ProcessArchitecture.ToString()
        });
        var utf8 = NativeMethods.ToNullTerminatedUtf8(payload);
        fixed (byte* p = utf8)
        {
            return UnwrapEnvelope<UpdateAsset>(NativeMethods.anomaslice_project_action_json(Handle, p));
        }
    }

    public MaskGridStatusDto MaskAction(
        string action,
        string imagePath,
        ulong width = 0,
        ulong height = 0,
        ulong stride = 128,
        ulong cellIndex = 0,
        byte value = 0)
    {
        var payload = JsonSerializer.Serialize(new
        {
            action,
            image_path = imagePath,
            width,
            height,
            stride,
            cell_index = cellIndex,
            value
        });
        var utf8 = NativeMethods.ToNullTerminatedUtf8(payload);
        fixed (byte* p = utf8)
        {
            return UnwrapEnvelope<MaskGridStatusDto>(NativeMethods.anomaslice_mask_action_json(Handle, p));
        }
    }

    public NativeBgraBuffer RenderMaskOverlayBgra8(string imagePath, ulong maxDim = 4096, byte opacityAlpha = 128)
    {
        var utf8 = NativeMethods.ToNullTerminatedUtf8(imagePath);
        fixed (byte* p = utf8)
        {
            var buf = NativeMethods.anomaslice_mask_overlay_bgra8(Handle, p, maxDim, opacityAlpha, out var errPtr);
            if (buf == null)
            {
                var msg = NativeMethods.ConsumeRustString(errPtr);
                throw new InvalidOperationException(string.IsNullOrEmpty(msg) ? "掩膜叠加渲染失败" : msg);
            }
            return new NativeBgraBuffer(buf);
        }
    }

    public SliceResultDto SliceImage(
        int index,
        ulong patchWidth,
        ulong patchHeight,
        ulong stride,
        double threshold,
        string normalDir,
        string abnormalDir,
        Action<int>? onProgress = null,
        CancellationToken ct = default)
    {
        var payload = JsonSerializer.Serialize(new
        {
            patch_w = patchWidth,
            patch_h = patchHeight,
            stride,
            threshold,
            normal_dir = normalDir,
            abnormal_dir = abnormalDir,
            save_mask = false
        });
        var utf8 = NativeMethods.ToNullTerminatedUtf8(payload);
        using var cancel = new NativeCancelScope(ct);
        NativeProgressCallback? cb = onProgress == null
            ? null
            : (completed, total, _) =>
            {
                var pct = total > 0 ? (int)((completed * 100UL) / total) : (int)completed;
                onProgress(Math.Clamp(pct, 0, 100));
            };
        fixed (byte* p = utf8)
        {
            var res = UnwrapEnvelope<SliceResultDto>(
                NativeMethods.anomaslice_slice_image_json(Handle, (nuint)index, p, cancel.Handle, cb, 0));
            GC.KeepAlive(cb);
            return res;
        }
    }

    public ExportResultDto ExportVisuals(
        string mode,
        IReadOnlyList<string> layers,
        string outputDirectory,
        int currentIndex,
        IReadOnlyList<AnnotationBoxDto>? currentGtBoxes = null,
        string filterLabel = "",
        Action<int, int>? onProgress = null,
        CancellationToken ct = default)
    {
        var payload = JsonSerializer.Serialize(new
        {
            mode,
            layers,
            directory = outputDirectory,
            current_index = currentIndex,
            current_gt = currentGtBoxes,
            label = filterLabel
        }, JsonOpts);
        var utf8 = NativeMethods.ToNullTerminatedUtf8(payload);
        using var cancel = new NativeCancelScope(ct);
        NativeProgressCallback? cb = onProgress == null
            ? null
            : (completed, total, _) => onProgress((int)completed, (int)total);
        fixed (byte* p = utf8)
        {
            var res = UnwrapEnvelope<ExportResultDto>(
                NativeMethods.anomaslice_export_visuals_json(Handle, p, cancel.Handle, cb, 0));
            GC.KeepAlive(cb);
            return res;
        }
    }

    public void Dispose()
    {
        var h = Interlocked.Exchange(ref _engine, 0);
        if (h != 0)
        {
            NativeMethods.anomaslice_engine_free(h);
        }
        GC.SuppressFinalize(this);
    }

    ~AnomaEngineSession() => Dispose();
}
