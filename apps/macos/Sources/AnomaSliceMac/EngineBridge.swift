import CoreGraphics
import Foundation
import CAnomaSliceFFI

public struct FfiEnvelope<T: Decodable>: Decodable {
    public let ok: Bool
    public let data: T?
    public let error: String?
}

public struct AnnotationBoxModel: Codable, Equatable, Identifiable {
    public var id: UUID = UUID()
    public var source_id: Int?
    public var label: String
    public var bbox: [Double]
    public var color: String?
    public var confidence: String?

    enum CodingKeys: String, CodingKey {
        case source_id, label, bbox, color, confidence
    }

    public init(source_id: Int? = nil, label: String, bbox: [Double], color: String? = nil, confidence: String? = nil) {
        self.source_id = source_id
        self.label = label
        self.bbox = bbox
        self.color = color
        self.confidence = confidence
    }

    public var rect: CGRect {
        guard bbox.count == 4 else { return .zero }
        return CGRect(x: bbox[0], y: bbox[1], width: bbox[2], height: bbox[3])
    }
}

public struct LabelRecordModel: Codable, Equatable, Identifiable {
    public var id: String { name }
    public var name: String
    public var aliases: [String]
}

public struct DatasetItemModel: Decodable, Identifiable, Hashable {
    public var id: Int { index }
    public let index: Int
    public let path: String
    public let display_name: String
    public let issue: String
}

public struct OpenDatasetPayload: Decodable {
    public let root_name: String
    public let root_path: String
    public let images: [DatasetItemModel]
    public let initial_index: Int
    public let has_comparison: Bool
    public let default_normal_dir: String
    public let default_abnormal_dir: String
}

public struct LoadedAnnotationsPayload: Decodable {
    public let gt_path: String
    public let gt_exists: Bool
    public let gt_boxes: [AnnotationBoxModel]
    public let gt_deleted_on_load: Bool
    public let gt_cleanup_error: String?
    public let has_comparison: Bool
    public let prediction_path: String?
    public let prediction_exists: Bool
    public let prediction_boxes: [AnnotationBoxModel]
    public let prediction_error: String?
    public let image_width: UInt64
    public let image_height: UInt64
}

public struct SaveAnnotationsPayload: Decodable {
    public let gt_path: String
    public let exists: Bool
    public let box_count: Int
    public let deleted: Bool
}

public struct CleanupEmptyLabelsPayload: Decodable {
    public let scanned: Int
    public let deleted: Int
    public let deleted_paths: [String]
    public let errors: [String]
    public let cancelled: Bool
}

public struct DatasetMetricsPayload: Decodable {
    public let total_matched: Int
    public let total_gt: Int
    public let total_predicted: Int
    public let error_count: Int
    public let sample_errors: [String]
}

public struct SingleMetricsPayload: Decodable {
    public let matched: Int
    public let gt_count: Int
    public let pred_count: Int
}

public struct CatalogPayload: Decodable {
    public let resolved: String
    public let is_alias: Bool
    public let has_longer_token: Bool
    public let color: String
    public let records: [LabelRecordModel]
}

public struct MaskGridPayload: Decodable {
    public let columns: UInt64
    public let rows: UInt64
    public let total_cells: UInt64
    public let cell_x: UInt64
    public let cell_y: UInt64
    public let cell_w: UInt64
    public let cell_h: UInt64
    public let marked_pixels: UInt64
    public let dirty: Bool
    public let can_undo: Bool
    public let can_redo: Bool
}

public struct SliceResultPayload: Decodable {
    public let normal_paths: [String]
    public let abnormal_paths: [String]
}

public struct ExportSummaryPayload: Decodable {
    public let written: Int
    public let skipped: Int
    public let errors: [String]
    public let cancelled: Bool
    public let directory: String?
}

public enum AnomaBridgeError: LocalizedError {
    case engineFailure(String)

    public var errorDescription: String? {
        switch self {
        case .engineFailure(let msg):
            return msg
        }
    }
}

public final class CancelTokenHandle: @unchecked Sendable {
    let raw: OpaquePointer

    public init() {
        self.raw = anomaslice_cancel_token_new()!
    }

    public func cancel() {
        anomaslice_cancel_token_cancel(raw)
    }

    deinit {
        anomaslice_cancel_token_free(raw)
    }
}

/// Thread-safe zero-copy Swift bridge over the Rust `AnomaEngine`.
public final class AnomaEngineBridge: @unchecked Sendable {
    private let handle: OpaquePointer
    private let decoder = JSONDecoder()
    private let encoder = JSONEncoder()

    public init(cacheBudgetBytes: UInt64 = 1536 * 1024 * 1024) throws {
        guard let ptr = anomaslice_engine_new(cacheBudgetBytes) else {
            throw AnomaBridgeError.engineFailure("无法初始化 Rust 核心引擎")
        }
        self.handle = ptr
    }

    deinit {
        anomaslice_engine_free(handle)
    }

    private func consumeRustJson<T: Decodable>(_ ptr: UnsafeMutablePointer<CChar>?) throws -> T {
        guard let ptr = ptr else {
            throw AnomaBridgeError.engineFailure("Rust FFI 返回了空响应")
        }
        defer { anomaslice_string_free(ptr) }
        let jsonStr = String(cString: ptr)
        let env = try decoder.decode(FfiEnvelope<T>.self, from: Data(jsonStr.utf8))
        guard env.ok, let payload = env.data else {
            throw AnomaBridgeError.engineFailure(env.error ?? "未知引擎错误")
        }
        return payload
    }

    /// Wrap a Rust `AnomaImageBuffer` directly into a zero-copy `CGImage` whose `CGDataProvider`
    /// releases the Rust heap allocation only when CoreGraphics/Metal finishes using the texture!
    private static func wrapZeroCopyCGImage(
        _ bufPtr: UnsafeMutablePointer<AnomaImageBuffer>,
        premultipliedAlpha: Bool
    ) throws -> (image: CGImage, originalSize: CGSize) {
        let width = Int(bufPtr.pointee.width)
        let height = Int(bufPtr.pointee.height)
        let origSize = CGSize(
            width: Double(bufPtr.pointee.original_width),
            height: Double(bufPtr.pointee.original_height)
        )
        guard let dataPtr = bufPtr.pointee.data, width > 0, height > 0 else {
            anomaslice_buffer_free(bufPtr)
            throw AnomaBridgeError.engineFailure("图像缓冲区为空")
        }

        let provider = CGDataProvider(
            dataInfo: UnsafeMutableRawPointer(bufPtr),
            data: UnsafeRawPointer(dataPtr),
            size: bufPtr.pointee.byte_len,
            releaseData: { info, _, _ in
                if let rawInfo = info {
                    anomaslice_buffer_free(rawInfo.assumingMemoryBound(to: AnomaImageBuffer.self))
                }
            }
        )
        guard let cgProvider = provider else {
            anomaslice_buffer_free(bufPtr)
            throw AnomaBridgeError.engineFailure("无法创建 CoreGraphics 零拷贝数据提供器")
        }

        let alphaInfo: CGImageAlphaInfo = premultipliedAlpha ? .premultipliedFirst : .noneSkipFirst
        let bitmapInfo = CGBitmapInfo.byteOrder32Little.rawValue | alphaInfo.rawValue
        let colorSpace = CGColorSpaceCreateDeviceRGB()

        guard let cgImage = CGImage(
            width: width,
            height: height,
            bitsPerComponent: 8,
            bitsPerPixel: 32,
            bytesPerRow: width * 4,
            space: colorSpace,
            bitmapInfo: CGBitmapInfo(rawValue: bitmapInfo),
            provider: cgProvider,
            decode: nil,
            shouldInterpolate: true,
            intent: .defaultIntent
        ) else {
            throw AnomaBridgeError.engineFailure("无法构建 CGImage 硬件纹理")
        }

        return (cgImage, origSize)
    }

    public func openDataset(
        sourcePath: String,
        gtSource: String? = nil,
        predictionSource: String? = nil,
        cancelToken: CancelTokenHandle? = nil
    ) throws -> OpenDatasetPayload {
        struct Req: Encodable {
            let source_path: String
            let gt_source: String?
            let prediction_source: String?
        }
        let data = try encoder.encode(Req(source_path: sourcePath, gt_source: gtSource, prediction_source: predictionSource))
        let json = String(decoding: data, as: UTF8.self)
        return try json.withCString { cstr in
            try consumeRustJson(anomaslice_open_dataset_json(handle, cstr, cancelToken?.raw))
        }
    }

    public func prefetchAround(centerIndex: Int, radius: Int = 2, overviewMaxDim: UInt64 = 4096) {
        guard centerIndex >= 0 else { return }
        anomaslice_prefetch_around(handle, centerIndex, max(0, radius), overviewMaxDim)
    }

    public func decodeOverviewCGImage(path: String, maxDim: UInt64 = 4096) throws -> (image: CGImage, originalSize: CGSize) {
        var errPtr: UnsafeMutablePointer<CChar>?
        let bufPtr = path.withCString { cstr in
            anomaslice_decode_overview_bgra8(handle, cstr, maxDim, &errPtr)
        }
        guard let validBuf = bufPtr else {
            let msg: String
            if let ep = errPtr {
                msg = String(cString: ep)
                anomaslice_string_free(ep)
            } else {
                msg = "无法解码图片：\(path)"
            }
            throw AnomaBridgeError.engineFailure(msg)
        }
        return try Self.wrapZeroCopyCGImage(validBuf, premultipliedAlpha: false)
    }

    public func decodeRegionCGImage(path: String, x: UInt64, y: UInt64, width: UInt64, height: UInt64) throws -> CGImage {
        var errPtr: UnsafeMutablePointer<CChar>?
        let bufPtr = path.withCString { cstr in
            anomaslice_decode_region_bgra8(handle, cstr, x, y, width, height, &errPtr)
        }
        guard let validBuf = bufPtr else {
            if let ep = errPtr {
                let msg = String(cString: ep)
                anomaslice_string_free(ep)
                throw AnomaBridgeError.engineFailure(msg)
            }
            throw AnomaBridgeError.engineFailure("局部高清瓦片解码失败")
        }
        return try Self.wrapZeroCopyCGImage(validBuf, premultipliedAlpha: false).image
    }

    public func loadAnnotations(index: Int) throws -> LoadedAnnotationsPayload {
        try consumeRustJson(anomaslice_load_annotations_json(handle, index))
    }

    public func saveAnnotations(index: Int, boxes: [AnnotationBoxModel]) throws -> SaveAnnotationsPayload {
        let json = String(decoding: try encoder.encode(boxes), as: UTF8.self)
        return try json.withCString { cstr in
            try consumeRustJson(anomaslice_save_annotations_json(handle, index, cstr))
        }
    }

    public func cleanupEmptyLabels(cancelToken: CancelTokenHandle? = nil) throws -> CleanupEmptyLabelsPayload {
        try consumeRustJson(anomaslice_cleanup_empty_labels_json(handle, cancelToken?.raw))
    }

    public func scanDatasetMetrics(minCoverage: Double, cancelToken: CancelTokenHandle? = nil) throws -> DatasetMetricsPayload {
        try consumeRustJson(anomaslice_scan_dataset_metrics_json(handle, minCoverage, cancelToken?.raw))
    }

    public func evaluateSingleImageMetrics(
        gtBoxes: [AnnotationBoxModel],
        predBoxes: [AnnotationBoxModel],
        minCoverage: Double
    ) throws -> SingleMetricsPayload {
        let gtStr = String(decoding: try encoder.encode(gtBoxes), as: UTF8.self)
        let prStr = String(decoding: try encoder.encode(predBoxes), as: UTF8.self)
        return try gtStr.withCString { gPtr in
            try prStr.withCString { pPtr in
                try consumeRustJson(anomaslice_evaluate_image_metrics_json(gPtr, pPtr, minCoverage))
            }
        }
    }

    public func getCatalog(previewDefaults: Bool = false) throws -> CatalogPayload {
        let action = previewDefaults ? "preview_defaults" : "get"
        return try "{\"action\":\"\(action)\"}".withCString { cstr in
            try consumeRustJson(anomaslice_catalog_action_json(handle, cstr))
        }
    }

    public func resolveLabelToken(_ token: String) throws -> CatalogPayload {
        struct Req: Encodable { let action = "resolve"; let token: String }
        let json = String(decoding: try encoder.encode(Req(token: token)), as: UTF8.self)
        return try json.withCString { cstr in
            try consumeRustJson(anomaslice_catalog_action_json(handle, cstr))
        }
    }

    public func setCatalog(_ records: [LabelRecordModel]) throws -> CatalogPayload {
        struct Req: Encodable { let action = "set"; let records: [LabelRecordModel] }
        let json = String(decoding: try encoder.encode(Req(records: records)), as: UTF8.self)
        return try json.withCString { cstr in
            try consumeRustJson(anomaslice_catalog_action_json(handle, cstr))
        }
    }

    public func restoreDefaultCatalog() throws -> CatalogPayload {
        try "{\"action\":\"defaults\"}".withCString { cstr in
            try consumeRustJson(anomaslice_catalog_action_json(handle, cstr))
        }
    }

    func selectUpdate(_ release: ReleaseUpdateResult) throws -> UpdateAsset {
        #if arch(arm64)
        let arch = "arm64"
        #else
        let arch = "x86_64"
        #endif
        let request: [String: Any] = [
            "action": "check_release", "os_name": "macos", "arch_name": arch,
            "current_version": ReleaseUpdateService.currentVersion,
            "release_json": try JSONSerialization.jsonObject(with: release.metadata)
        ]
        let json = String(decoding: try JSONSerialization.data(withJSONObject: request), as: UTF8.self)
        return try json.withCString { try consumeRustJson(anomaslice_project_action_json(handle, $0)) }
    }

    public func maskAction(
        action: String,
        imagePath: String,
        width: UInt64 = 0,
        height: UInt64 = 0,
        stride: UInt64 = 128,
        cellIndex: UInt64 = 0,
        value: UInt8 = 0
    ) throws -> MaskGridPayload {
        struct Req: Encodable {
            let action: String
            let image_path: String
            let width: UInt64
            let height: UInt64
            let stride: UInt64
            let cell_index: UInt64
            let value: UInt8
        }
        let json = String(
            decoding: try encoder.encode(
                Req(action: action, image_path: imagePath, width: width, height: height, stride: stride, cell_index: cellIndex, value: value)
            ),
            as: UTF8.self
        )
        return try json.withCString { cstr in
            try consumeRustJson(anomaslice_mask_action_json(handle, cstr))
        }
    }

    public func renderMaskOverlayCGImage(path: String, maxDim: UInt64 = 4096, opacityAlpha: UInt8 = 128) throws -> CGImage {
        var errPtr: UnsafeMutablePointer<CChar>?
        let bufPtr = path.withCString { cstr in
            anomaslice_mask_overlay_bgra8(handle, cstr, maxDim, opacityAlpha, &errPtr)
        }
        guard let validBuf = bufPtr else {
            if let ep = errPtr {
                let msg = String(cString: ep)
                anomaslice_string_free(ep)
                throw AnomaBridgeError.engineFailure(msg)
            }
            throw AnomaBridgeError.engineFailure("掩膜图层生成失败")
        }
        return try Self.wrapZeroCopyCGImage(validBuf, premultipliedAlpha: true).image
    }

    public func sliceImage(
        index: Int,
        patchWidth: UInt64,
        patchHeight: UInt64,
        stride: UInt64,
        threshold: Double,
        normalDir: String,
        abnormalDir: String,
        cancelToken: CancelTokenHandle? = nil
    ) throws -> SliceResultPayload {
        struct Req: Encodable {
            let patch_w: UInt64
            let patch_h: UInt64
            let stride: UInt64
            let threshold: Double
            let normal_dir: String
            let abnormal_dir: String
            let save_mask: Bool
        }
        let json = String(
            decoding: try encoder.encode(
                Req(patch_w: patchWidth, patch_h: patchHeight, stride: stride, threshold: threshold, normal_dir: normalDir, abnormal_dir: abnormalDir, save_mask: false)
            ),
            as: UTF8.self
        )
        return try json.withCString { cstr in
            try consumeRustJson(anomaslice_slice_image_json(handle, index, cstr, cancelToken?.raw, nil, nil))
        }
    }

    public func exportVisuals(
        mode: String,
        layers: [String],
        directory: String,
        currentIndex: Int,
        currentGt: [AnnotationBoxModel],
        cancelToken: CancelTokenHandle? = nil
    ) throws -> ExportSummaryPayload {
        struct Req: Encodable {
            let mode: String
            let layers: [String]
            let directory: String
            let current_index: Int
            let current_gt: [AnnotationBoxModel]
        }
        let json = String(
            decoding: try encoder.encode(
                Req(mode: mode, layers: layers, directory: directory, current_index: currentIndex, current_gt: currentGt)
            ),
            as: UTF8.self
        )
        return try json.withCString { cstr in
            try consumeRustJson(anomaslice_export_visuals_json(handle, cstr, cancelToken?.raw, nil, nil))
        }
    }
}
