#ifndef ANOMASLICE_FFI_H
#define ANOMASLICE_FFI_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct AnomaEngine AnomaEngine;
typedef struct AnomaCancelToken AnomaCancelToken;

typedef struct AnomaImageBuffer {
    const uint8_t* data;
    size_t byte_len;
    uint64_t width;
    uint64_t height;
    uint64_t original_width;
    uint64_t original_height;
    void* _internal;
} AnomaImageBuffer;

typedef void (*AnomaProgressCallback)(uint64_t completed, uint64_t total, void* user_data);

AnomaEngine* anomaslice_engine_new(uint64_t cache_budget_bytes);
void anomaslice_engine_free(AnomaEngine* engine);

AnomaCancelToken* anomaslice_cancel_token_new(void);
void anomaslice_cancel_token_cancel(const AnomaCancelToken* token);
void anomaslice_cancel_token_free(AnomaCancelToken* token);

void anomaslice_string_free(char* str);
void anomaslice_buffer_free(AnomaImageBuffer* buffer);

char* anomaslice_open_dataset_json(
    AnomaEngine* engine,
    const char* request_json,
    const AnomaCancelToken* cancel_token
);

void anomaslice_prefetch_around(
    AnomaEngine* engine,
    size_t center_index,
    size_t radius,
    uint64_t overview_max_dim
);

AnomaImageBuffer* anomaslice_decode_overview_bgra8(
    AnomaEngine* engine,
    const char* image_path,
    uint64_t max_dim,
    char** out_error
);

AnomaImageBuffer* anomaslice_decode_region_bgra8(
    AnomaEngine* engine,
    const char* image_path,
    uint64_t x,
    uint64_t y,
    uint64_t width,
    uint64_t height,
    char** out_error
);

char* anomaslice_load_annotations_json(AnomaEngine* engine, size_t index);

char* anomaslice_save_annotations_json(
    AnomaEngine* engine,
    size_t index,
    const char* boxes_json
);

char* anomaslice_cleanup_empty_labels_json(
    AnomaEngine* engine,
    const AnomaCancelToken* cancel_token
);

char* anomaslice_scan_dataset_metrics_json(
    AnomaEngine* engine,
    double min_coverage,
    const AnomaCancelToken* cancel_token
);

char* anomaslice_evaluate_image_metrics_json(
    const char* gt_boxes_json,
    const char* pred_boxes_json,
    double min_coverage
);

char* anomaslice_catalog_action_json(AnomaEngine* engine, const char* request_json);
char* anomaslice_mask_action_json(AnomaEngine* engine, const char* request_json);

AnomaImageBuffer* anomaslice_mask_overlay_bgra8(
    AnomaEngine* engine,
    const char* image_path,
    uint64_t max_dim,
    uint8_t opacity_alpha,
    char** out_error
);

char* anomaslice_slice_image_json(
    AnomaEngine* engine,
    size_t index,
    const char* params_json,
    const AnomaCancelToken* cancel_token,
    AnomaProgressCallback progress_cb,
    void* user_data
);

char* anomaslice_export_visuals_json(
    AnomaEngine* engine,
    const char* request_json,
    const AnomaCancelToken* cancel_token,
    AnomaProgressCallback progress_cb,
    void* user_data
);

char* anomaslice_project_action_json(AnomaEngine* engine, const char* request_json);

#ifdef __cplusplus
}
#endif

#endif /* ANOMASLICE_FFI_H */
