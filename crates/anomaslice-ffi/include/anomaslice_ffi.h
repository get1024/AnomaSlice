#ifndef ANOMASLICE_FFI_H
#define ANOMASLICE_FFI_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/// Opaque thread-safe engine handle managing dataset index, lossless XML/YOLO documents,
/// byte-budgeted LRU decoded image cache + background prefetcher, masks, and project state.
typedef struct AnomaEngine AnomaEngine;

/// Opaque cancellation token shared across background FFI tasks (dataset scan, metrics, slicing, export).
typedef struct AnomaCancelToken AnomaCancelToken;

/// Zero-copy 8-bit BGRA (`B, G, R, A`) pixel buffer owned by Rust and directly consumable by
/// Windows Direct2D / Win2D (`B8G8R8A8UIntNormalized`) and macOS CoreGraphics / Metal (`BGRA8Unorm`).
typedef struct AnomaImageBuffer {
    const uint8_t* data;
    size_t byte_len;
    uint64_t width;
    uint64_t height;
    uint64_t original_width;
    uint64_t original_height;
    void* _internal;
} AnomaImageBuffer;

/// Progress callback invoked from background Rayon operations (`completed` out of `total`, or `0..=100`).
typedef void (*AnomaProgressCallback)(uint64_t completed, uint64_t total, void* user_data);

/// Create a new engine instance with a decoded-image LRU cache byte budget (0 defaults to 1.5 GiB).
AnomaEngine* anomaslice_engine_new(uint64_t cache_budget_bytes);

/// Destroy an engine instance and release all cached images, documents, and masks.
void anomaslice_engine_free(AnomaEngine* engine);

/// Create a cancellation token (initially not cancelled).
AnomaCancelToken* anomaslice_cancel_token_new(void);

/// Signal cancellation to any running task observing this token.
void anomaslice_cancel_token_cancel(const AnomaCancelToken* token);

/// Destroy a cancellation token.
void anomaslice_cancel_token_free(AnomaCancelToken* token);

/// Free a UTF-8 JSON result string returned by any `anomaslice_*_json` function.
void anomaslice_string_free(char* str);

/// Free a zero-copy `AnomaImageBuffer` returned by `anomaslice_decode_*` or `anomaslice_mask_*`.
void anomaslice_buffer_free(AnomaImageBuffer* buffer);

/// Open and index a dataset folder, single image, or label file (with optional GT & prediction comparison sources).
/// Input JSON: `{ "source_path": "...", "gt_source": null|"...", "prediction_source": null|"..." }`
/// Output JSON: `{ "ok": true, "data": { "images": [...], "initial_index": 0, "has_comparison": bool, ... } }`
char* anomaslice_open_dataset_json(
    AnomaEngine* engine,
    const char* request_json,
    const AnomaCancelToken* cancel_token
);

/// Asynchronously prefetch and decode images in `[center_index - radius, center_index + radius]` on background threads.
void anomaslice_prefetch_around(
    AnomaEngine* engine,
    size_t center_index,
    size_t radius,
    uint64_t overview_max_dim
);

/// Decode (or fetch from LRU cache) a BGRA8 overview texture capped at `max_dim` (0 = full resolution).
/// On error, returns NULL and writes a UTF-8 error message to `*out_error` (free with `anomaslice_string_free`).
AnomaImageBuffer* anomaslice_decode_overview_bgra8(
    AnomaEngine* engine,
    const char* image_path,
    uint64_t max_dim,
    char** out_error
);

/// Extract a full-resolution 1:1 BGRA8 sub-rectangle `(x, y, width, height)` for deep zoom or patch unit review.
AnomaImageBuffer* anomaslice_decode_region_bgra8(
    AnomaEngine* engine,
    const char* image_path,
    uint64_t x,
    uint64_t y,
    uint64_t width,
    uint64_t height,
    char** out_error
);

/// Open editable GT annotations and optional read-only predictions for dataset image `index`.
char* anomaslice_load_annotations_json(AnomaEngine* engine, size_t index);

/// Save editable GT annotations for dataset image `index` losslessly (or delete label file when `boxes` is empty).
char* anomaslice_save_annotations_json(
    AnomaEngine* engine,
    size_t index,
    const char* boxes_json
);

/// Scan all images in the open dataset and delete existing editable GT label files that contain 0 boxes.
char* anomaslice_cleanup_empty_labels_json(
    AnomaEngine* engine,
    const AnomaCancelToken* cancel_token
);

/// Evaluate multi-core dataset recall metrics across the entire open comparison dataset.
char* anomaslice_scan_dataset_metrics_json(
    AnomaEngine* engine,
    double min_coverage,
    const AnomaCancelToken* cancel_token
);

/// Compute single-image `(tp, gt_count, pred_count)` and matched pairs for live toolbar updates while editing.
char* anomaslice_evaluate_image_metrics_json(
    const char* gt_boxes_json,
    const char* pred_boxes_json,
    double min_coverage
);

/// Get, update, or query alias resolution & prefix lookahead on the active `LabelCatalog`.
char* anomaslice_catalog_action_json(AnomaEngine* engine, const char* request_json);

/// Mutate or query the grayscale slicing mask for `image_path` (`init`, `fill_cell`, `clear`, `undo`, `redo`, `grid_info`).
char* anomaslice_mask_action_json(AnomaEngine* engine, const char* request_json);

/// Render the current grayscale slicing mask into a zero-copy premultiplied-alpha red BGRA8 overlay texture.
AnomaImageBuffer* anomaslice_mask_overlay_bgra8(
    AnomaEngine* engine,
    const char* image_path,
    uint64_t max_dim,
    uint8_t opacity_alpha,
    char** out_error
);

/// Run multi-core parallel patch slicing (`Normal` / `Abnormal` PNG export) with progress callback.
char* anomaslice_slice_image_json(
    AnomaEngine* engine,
    size_t index,
    const char* params_json,
    const AnomaCancelToken* cancel_token,
    AnomaProgressCallback progress_cb,
    void* user_data
);

/// Run multi-core parallel visual annotation / defect crop export with progress callback.
char* anomaslice_export_visuals_json(
    AnomaEngine* engine,
    const char* request_json,
    const AnomaCancelToken* cancel_token,
    AnomaProgressCallback progress_cb,
    void* user_data
);

/// Load or save v1.0 / v1.1 project JSON files (with lazy mask loading) or check GitHub releases.
char* anomaslice_project_action_json(AnomaEngine* engine, const char* request_json);

#ifdef __cplusplus
}
#endif

#endif /* ANOMASLICE_FFI_H */
