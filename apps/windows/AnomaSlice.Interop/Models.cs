using System.Text.Json.Serialization;

namespace AnomaSlice.Interop;

public sealed record FfiEnvelope<T>(
    [property: JsonPropertyName("ok")] bool Ok,
    [property: JsonPropertyName("data")] T? Data,
    [property: JsonPropertyName("error")] string? Error
);

public sealed record AnnotationBoxDto
{
    [JsonPropertyName("source_id")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? SourceId { get; init; }

    [JsonPropertyName("label")]
    public string Label { get; init; } = string.Empty;

    [JsonPropertyName("bbox")]
    public double[] Bbox { get; init; } = [0, 0, 1, 1];

    [JsonPropertyName("color")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)]
    public string Color { get; init; } = string.Empty;

    [JsonPropertyName("confidence")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)]
    public string Confidence { get; init; } = string.Empty;

    [JsonIgnore]
    public double X => Bbox.Length > 0 ? Bbox[0] : 0;
    [JsonIgnore]
    public double Y => Bbox.Length > 1 ? Bbox[1] : 0;
    [JsonIgnore]
    public double Width => Bbox.Length > 2 ? Bbox[2] : 0;
    [JsonIgnore]
    public double Height => Bbox.Length > 3 ? Bbox[3] : 0;
}

public sealed record LabelRecordDto(
    [property: JsonPropertyName("name")] string Name,
    [property: JsonPropertyName("aliases")] List<string> Aliases
);

public sealed record DatasetItemDto(
    [property: JsonPropertyName("index")] int Index,
    [property: JsonPropertyName("path")] string Path,
    [property: JsonPropertyName("display_name")] string DisplayName,
    [property: JsonPropertyName("issue")] string Issue
);

public sealed record OpenDatasetResultDto(
    [property: JsonPropertyName("root_name")] string RootName,
    [property: JsonPropertyName("root_path")] string RootPath,
    [property: JsonPropertyName("images")] List<DatasetItemDto> Images,
    [property: JsonPropertyName("initial_index")] int InitialIndex,
    [property: JsonPropertyName("has_comparison")] bool HasComparison,
    [property: JsonPropertyName("default_normal_dir")] string DefaultNormalDir,
    [property: JsonPropertyName("default_abnormal_dir")] string DefaultAbnormalDir
);

public sealed record LoadedAnnotationsDto(
    [property: JsonPropertyName("gt_path")] string GtPath,
    [property: JsonPropertyName("gt_exists")] bool GtExists,
    [property: JsonPropertyName("gt_boxes")] List<AnnotationBoxDto> GtBoxes,
    [property: JsonPropertyName("gt_deleted_on_load")] bool GtDeletedOnLoad,
    [property: JsonPropertyName("gt_cleanup_error")] string? GtCleanupError,
    [property: JsonPropertyName("has_comparison")] bool HasComparison,
    [property: JsonPropertyName("prediction_path")] string? PredictionPath,
    [property: JsonPropertyName("prediction_exists")] bool PredictionExists,
    [property: JsonPropertyName("prediction_boxes")] List<AnnotationBoxDto> PredictionBoxes,
    [property: JsonPropertyName("prediction_error")] string? PredictionError,
    [property: JsonPropertyName("image_width")] ulong ImageWidth,
    [property: JsonPropertyName("image_height")] ulong ImageHeight
);

public sealed record SaveAnnotationsResultDto(
    [property: JsonPropertyName("gt_path")] string GtPath,
    [property: JsonPropertyName("exists")] bool Exists,
    [property: JsonPropertyName("box_count")] int BoxCount,
    [property: JsonPropertyName("deleted")] bool Deleted
);

public sealed record CleanupEmptyLabelsResultDto(
    [property: JsonPropertyName("scanned")] int Scanned,
    [property: JsonPropertyName("deleted")] int Deleted,
    [property: JsonPropertyName("deleted_paths")] List<string> DeletedPaths,
    [property: JsonPropertyName("errors")] List<string> Errors,
    [property: JsonPropertyName("cancelled")] bool Cancelled
);

public sealed record DatasetMetricsResultDto(
    [property: JsonPropertyName("total_matched")] int TotalMatched,
    [property: JsonPropertyName("total_gt")] int TotalGt,
    [property: JsonPropertyName("total_predicted")] int TotalPredicted,
    [property: JsonPropertyName("error_count")] int ErrorCount,
    [property: JsonPropertyName("sample_errors")] List<string> SampleErrors
);

public sealed record SingleImageMetricsDto(
    [property: JsonPropertyName("matched")] int Matched,
    [property: JsonPropertyName("gt_count")] int GtCount,
    [property: JsonPropertyName("pred_count")] int PredCount
);

public sealed record CatalogResolveDto(
    [property: JsonPropertyName("resolved")] string Resolved,
    [property: JsonPropertyName("is_alias")] bool IsAlias,
    [property: JsonPropertyName("has_longer_token")] bool HasLongerToken,
    [property: JsonPropertyName("color")] string Color,
    [property: JsonPropertyName("records")] List<LabelRecordDto> Records
);

public sealed record MaskGridStatusDto(
    [property: JsonPropertyName("columns")] ulong Columns,
    [property: JsonPropertyName("rows")] ulong Rows,
    [property: JsonPropertyName("total_cells")] ulong TotalCells,
    [property: JsonPropertyName("cell_x")] ulong CellX,
    [property: JsonPropertyName("cell_y")] ulong CellY,
    [property: JsonPropertyName("cell_w")] ulong CellW,
    [property: JsonPropertyName("cell_h")] ulong CellH,
    [property: JsonPropertyName("marked_pixels")] ulong MarkedPixels,
    [property: JsonPropertyName("dirty")] bool Dirty,
    [property: JsonPropertyName("can_undo")] bool CanUndo,
    [property: JsonPropertyName("can_redo")] bool CanRedo
);

public sealed record SliceResultDto(
    [property: JsonPropertyName("normal_paths")] List<string> NormalPaths,
    [property: JsonPropertyName("abnormal_paths")] List<string> AbnormalPaths
);

public sealed record ExportResultDto(
    [property: JsonPropertyName("written")] int Written,
    [property: JsonPropertyName("skipped")] int Skipped,
    [property: JsonPropertyName("errors")] List<string> Errors,
    [property: JsonPropertyName("cancelled")] bool Cancelled,
    [property: JsonPropertyName("directory")] string? Directory
);
