using System.Runtime.InteropServices;
using System.Text;

namespace AnomaSlice.Interop;

[StructLayout(LayoutKind.Sequential)]
public unsafe struct RawImageBuffer
{
    public byte* Data;
    public nuint ByteLen;
    public ulong Width;
    public ulong Height;
    public ulong OriginalWidth;
    public ulong OriginalHeight;
    public nint Internal;
}

[UnmanagedFunctionPointer(CallingConvention.Cdecl)]
public delegate void NativeProgressCallback(ulong completed, ulong total, nint userData);

internal static unsafe partial class NativeMethods
{
    public const string DllName = "anomaslice_ffi";

    [DllImport(DllName, CallingConvention = CallingConvention.Cdecl)]
    public static extern nint anomaslice_engine_new(ulong cacheBudgetBytes);

    [DllImport(DllName, CallingConvention = CallingConvention.Cdecl)]
    public static extern void anomaslice_engine_free(nint engine);

    [DllImport(DllName, CallingConvention = CallingConvention.Cdecl)]
    public static extern nint anomaslice_cancel_token_new();

    [DllImport(DllName, CallingConvention = CallingConvention.Cdecl)]
    public static extern void anomaslice_cancel_token_cancel(nint token);

    [DllImport(DllName, CallingConvention = CallingConvention.Cdecl)]
    public static extern void anomaslice_cancel_token_free(nint token);

    [DllImport(DllName, CallingConvention = CallingConvention.Cdecl)]
    public static extern void anomaslice_string_free(nint str);

    [DllImport(DllName, CallingConvention = CallingConvention.Cdecl)]
    public static extern void anomaslice_buffer_free(RawImageBuffer* buffer);

    [DllImport(DllName, CallingConvention = CallingConvention.Cdecl)]
    public static extern nint anomaslice_open_dataset_json(nint engine, byte* requestJson, nint cancelToken);

    [DllImport(DllName, CallingConvention = CallingConvention.Cdecl)]
    public static extern void anomaslice_prefetch_around(nint engine, nuint centerIndex, nuint radius, ulong overviewMaxDim);

    [DllImport(DllName, CallingConvention = CallingConvention.Cdecl)]
    public static extern RawImageBuffer* anomaslice_decode_overview_bgra8(nint engine, byte* imagePath, ulong maxDim, out nint outError);

    [DllImport(DllName, CallingConvention = CallingConvention.Cdecl)]
    public static extern RawImageBuffer* anomaslice_decode_region_bgra8(
        nint engine,
        byte* imagePath,
        ulong x,
        ulong y,
        ulong width,
        ulong height,
        out nint outError);

    [DllImport(DllName, CallingConvention = CallingConvention.Cdecl)]
    public static extern nint anomaslice_load_annotations_json(nint engine, nuint index);

    [DllImport(DllName, CallingConvention = CallingConvention.Cdecl)]
    public static extern nint anomaslice_save_annotations_json(nint engine, nuint index, byte* boxesJson);

    [DllImport(DllName, CallingConvention = CallingConvention.Cdecl)]
    public static extern nint anomaslice_cleanup_empty_labels_json(nint engine, nint cancelToken);

    [DllImport(DllName, CallingConvention = CallingConvention.Cdecl)]
    public static extern nint anomaslice_scan_dataset_metrics_json(nint engine, double minCoverage, nint cancelToken);

    [DllImport(DllName, CallingConvention = CallingConvention.Cdecl)]
    public static extern nint anomaslice_evaluate_image_metrics_json(byte* gtBoxesJson, byte* predBoxesJson, double minCoverage);

    [DllImport(DllName, CallingConvention = CallingConvention.Cdecl)]
    public static extern nint anomaslice_catalog_action_json(nint engine, byte* requestJson);

    [DllImport(DllName, CallingConvention = CallingConvention.Cdecl)]
    public static extern nint anomaslice_mask_action_json(nint engine, byte* requestJson);

    [DllImport(DllName, CallingConvention = CallingConvention.Cdecl)]
    public static extern RawImageBuffer* anomaslice_mask_overlay_bgra8(
        nint engine,
        byte* imagePath,
        ulong maxDim,
        byte opacityAlpha,
        out nint outError);

    [DllImport(DllName, CallingConvention = CallingConvention.Cdecl)]
    public static extern nint anomaslice_slice_image_json(
        nint engine,
        nuint index,
        byte* paramsJson,
        nint cancelToken,
        NativeProgressCallback? progressCb,
        nint userData);

    [DllImport(DllName, CallingConvention = CallingConvention.Cdecl)]
    public static extern nint anomaslice_export_visuals_json(
        nint engine,
        byte* requestJson,
        nint cancelToken,
        NativeProgressCallback? progressCb,
        nint userData);

    [DllImport(DllName, CallingConvention = CallingConvention.Cdecl)]
    public static extern nint anomaslice_project_action_json(nint engine, byte* requestJson);

    public static byte[] ToNullTerminatedUtf8(string value)
    {
        var byteCount = Encoding.UTF8.GetByteCount(value);
        var buf = new byte[byteCount + 1];
        Encoding.UTF8.GetBytes(value, 0, value.Length, buf, 0);
        buf[byteCount] = 0;
        return buf;
    }

    public static string ConsumeRustString(nint ptr)
    {
        if (ptr == 0)
        {
            return string.Empty;
        }
        try
        {
            return Marshal.PtrToStringUTF8(ptr) ?? string.Empty;
        }
        finally
        {
            anomaslice_string_free(ptr);
        }
    }
}
