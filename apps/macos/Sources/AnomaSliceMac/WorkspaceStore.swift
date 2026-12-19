import AppKit
import CoreGraphics
import Foundation

public enum MacWorkMode: Int, CaseIterable, Identifiable {
    case annotation = 0
    case slicing = 1

    public var id: Int { rawValue }
    public var title: String {
        switch self {
        case .annotation: return "框选标注"
        case .slicing: return "切图分类"
        }
    }
}

public enum AliasInputOutcome {
    case waitEnter
    case confirmNow
    case debounce800ms
}

@MainActor
public final class WorkspaceStore: ObservableObject {
    public let bridge: AnomaEngineBridge

    @Published public var mode: MacWorkMode = .annotation {
        didSet {
            if mode == .slicing {
                refreshGridStatus()
                refreshMaskOverlay()
            } else {
                maskOverlayCGImage = nil
            }
        }
    }

    @Published var showingDatasetSheet = false
    @Published var showingCatalogSheet = false
    @Published var openingDataset = false
    @Published var cleaningEmptyLabels = false
    @Published var confirmingCleanupEmptyLabels = false
    @Published var showBoxNumbers = UserDefaults.standard.object(forKey: "showBoxNumbers") as? Bool ?? true {
        didSet { UserDefaults.standard.set(showBoxNumbers, forKey: "showBoxNumbers") }
    }
    @Published var showPredictionText = UserDefaults.standard.object(forKey: "showPredictionText") as? Bool ?? true {
        didSet { UserDefaults.standard.set(showPredictionText, forKey: "showPredictionText") }
    }

    @Published public var images: [DatasetItemModel] = []
    @Published public var currentIndex: Int = -1
    @Published public var currentImagePath: String = ""
    @Published public var overviewCGImage: CGImage?
    @Published public var maskOverlayCGImage: CGImage?
    @Published public var imageWidth: UInt64 = 0
    @Published public var imageHeight: UInt64 = 0

    @Published public var gtBoxes: [AnnotationBoxModel] = []
    @Published public var predictionBoxes: [AnnotationBoxModel] = []
    @Published public var selectedBoxIndex: Int?
    @Published public var boxesDirty: Bool = false
    @Published public var hasComparison: Bool = false
    @Published public var recallText: String = ""
    @Published public var minCoverage: Double = 0.0 {
        didSet {
            if oldValue != minCoverage {
                Task { await refreshDatasetMetrics() }
            }
        }
    }

    @Published public var statusMessage: String = "就绪"
    @Published public var catalogRecords: [LabelRecordModel] = []

    // Slicing parameters
    @Published public var patchWidth: UInt64 = 256
    @Published public var patchHeight: UInt64 = 256
    @Published public var stride: UInt64 = 128 {
        didSet {
            refreshGridStatus()
        }
    }
    @Published public var thresholdPercent: Double = 1.0
    @Published public var maskOpacityPercent: Double = 50.0
    @Published public var currentCellIndex: UInt64 = 0
    @Published public var totalCells: UInt64 = 0
    @Published public var normalDir: String = ""
    @Published public var abnormalDir: String = ""
    @Published public var slicedOutputs: [String] = []
    @Published public var fitTrigger: UUID = UUID()

    @Published private(set) var annotationsLoaded: Bool = false
    @Published private(set) var gtExistsOnDisk: Bool = false
    @Published private(set) var gtCanRetryDelete: Bool = false
    public var canSaveAnnotations: Bool { annotationsLoaded && currentIndex >= 0 && (boxesDirty || gtCanRetryDelete) }
    private var gtPath: String = ""
    private var undoStack: [[AnnotationBoxModel]] = []
    private var redoStack: [[AnnotationBoxModel]] = []
    var editingLabel = false
    @Published var activeExports = 0
    private var editedMasks: Set<String> = []
    var hasEditedMasks: Bool { !editedMasks.isEmpty }
    @Published private var maskStatus: MaskGridPayload? {
        didSet {
            guard let maskStatus else { return }
            if maskStatus.dirty { editedMasks.insert(currentImagePath) }
            else { editedMasks.remove(currentImagePath) }
        }
    }
    var canUndo: Bool { mode == .annotation ? !undoStack.isEmpty : maskStatus?.can_undo == true }
    var canRedo: Bool { mode == .annotation ? !redoStack.isEmpty : maskStatus?.can_redo == true }
    var canClearMask: Bool { mode == .slicing && (maskStatus?.marked_pixels ?? 0) > 0 }
    private var metricsCancelToken: CancelTokenHandle?

    private var datasetMatched: Int = 0
    private var datasetTotalGt: Int = 0
    private var datasetTotalPred: Int = 0
    private var baselineSingleMetrics = SingleMetricsPayload(matched: 0, gt_count: 0, pred_count: 0)

    public init() {
        self.bridge = try! AnomaEngineBridge()
        if let cat = try? bridge.getCatalog() {
            self.catalogRecords = cat.records
        }
    }

    public var positionSummary: String {
        guard !images.isEmpty, currentIndex >= 0, currentIndex < images.count else {
            return "尚未打开数据集"
        }
        let name = URL(fileURLWithPath: currentImagePath).lastPathComponent
        return "\(name)  ·  \(currentIndex + 1) / \(images.count)"
    }

    public func openDataset(sourcePath: String, gtSource: String? = nil, predictionSource: String? = nil) async throws {
        if canSaveAnnotations {
            try saveCurrentAnnotations()
        }
        let engine = self.bridge
        let payload = try await Task.detached(priority: .userInitiated) {
            try engine.openDataset(sourcePath: sourcePath, gtSource: gtSource, predictionSource: predictionSource)
        }.value

        editedMasks.removeAll()
        self.images = payload.images
        self.hasComparison = payload.has_comparison
        self.normalDir = payload.default_normal_dir
        self.abnormalDir = payload.default_abnormal_dir
        self.currentIndex = -1

        if !payload.images.isEmpty {
            loadImage(at: payload.initial_index)
        }
        if payload.has_comparison {
            await refreshDatasetMetrics()
        } else {
            recallText = ""
        }
    }

    public func navigateNext() {
        navigate(to: currentIndex + 1)
    }

    public func navigatePrevious() {
        navigate(to: currentIndex - 1)
    }

    public func navigate(to index: Int) {
        guard index >= 0, index < images.count, index != currentIndex else { return }
        if canSaveAnnotations {
            do {
                try saveCurrentAnnotations()
            } catch {
                statusMessage = "保存失败：\(error.localizedDescription)"
                return
            }
        }
        loadImage(at: index)
    }

    private func loadImage(at index: Int) {
        annotationsLoaded = false
        gtExistsOnDisk = false
        gtCanRetryDelete = false
        gtPath = ""
        gtBoxes = []
        predictionBoxes = []
        undoStack.removeAll()
        redoStack.removeAll()
        boxesDirty = false
        selectedBoxIndex = nil

        currentIndex = index
        let item = images[index]
        currentImagePath = item.path

        do {
            let decoded = try bridge.decodeOverviewCGImage(path: item.path, maxDim: 4096)
            overviewCGImage = decoded.image
            imageWidth = UInt64(decoded.originalSize.width)
            imageHeight = UInt64(decoded.originalSize.height)

            let loaded = try bridge.loadAnnotations(index: index)
            gtPath = loaded.gt_path
            gtExistsOnDisk = loaded.gt_exists
            gtBoxes = loaded.gt_boxes
            predictionBoxes = loaded.prediction_boxes
            gtCanRetryDelete = gtExistsOnDisk && gtBoxes.isEmpty && !(loaded.gt_cleanup_error ?? "").isEmpty
            annotationsLoaded = true

            if hasComparison, let single = try? bridge.evaluateSingleImageMetrics(gtBoxes: gtBoxes, predBoxes: predictionBoxes, minCoverage: minCoverage) {
                baselineSingleMetrics = single
            }

            currentCellIndex = 0
            refreshGridStatus()
            if mode == .slicing {
                refreshMaskOverlay()
            }
            updateWindowDocumentState()
            bridge.prefetchAround(centerIndex: index, radius: 2, overviewMaxDim: 4096)

            let labelFile = URL(fileURLWithPath: gtPath).lastPathComponent
            if let err = loaded.gt_cleanup_error, !err.isEmpty {
                statusMessage = "当前无缺陷框，但自动删除 \(labelFile) 失败：\(err)"
            } else if loaded.gt_deleted_on_load {
                statusMessage = "当前无缺陷框，已自动删除 \(labelFile)。"
            } else if gtExistsOnDisk {
                statusMessage = "可编辑标签 · \(labelFile)（\(gtBoxes.count) 个框）"
            } else {
                statusMessage = "当前无标签（有框后保存为 \(labelFile)）"
            }
            fitTrigger = UUID()
        } catch {
            overviewCGImage = nil
            updateWindowDocumentState()
            statusMessage = "读取失败：\(error.localizedDescription)"
        }
    }

    public func inspectTypedToken(_ raw: String) -> AliasInputOutcome {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, let res = try? bridge.resolveLabelToken(trimmed), res.is_alias else {
            return .waitEnter
        }
        return res.has_longer_token ? .debounce800ms : .confirmNow
    }

    public func addBox(rect: CGRect, rawLabel: String) throws {
        guard annotationsLoaded, currentIndex >= 0 else { return }
        let res = try bridge.resolveLabelToken(rawLabel)
        guard !res.resolved.isEmpty else { return }
        pushUndo()
        let x = max(0, floor(rect.origin.x))
        let y = max(0, floor(rect.origin.y))
        let w = max(1, min(ceil(rect.size.width), Double(imageWidth) - x))
        let h = max(1, min(ceil(rect.size.height), Double(imageHeight) - y))
        gtBoxes.append(AnnotationBoxModel(source_id: nil, label: res.resolved, bbox: [x, y, w, h], color: res.color))
        selectedBoxIndex = gtBoxes.count - 1
        onBoxesMutated()
    }

    public func renameBox(at index: Int, rawLabel: String) throws {
        guard index >= 0, index < gtBoxes.count else { return }
        let res = try bridge.resolveLabelToken(rawLabel)
        guard !res.resolved.isEmpty, res.resolved != gtBoxes[index].label else { return }
        pushUndo()
        gtBoxes[index].label = res.resolved
        selectedBoxIndex = index
        onBoxesMutated()
    }

    public func deleteSelectedBox() {
        guard let idx = selectedBoxIndex, idx >= 0, idx < gtBoxes.count else { return }
        pushUndo()
        gtBoxes.remove(at: idx)
        selectedBoxIndex = nil
        onBoxesMutated()
    }

    public func clearAllBoxes() {
        guard !gtBoxes.isEmpty else { return }
        pushUndo()
        gtBoxes.removeAll()
        selectedBoxIndex = nil
        onBoxesMutated()
    }

    public func undo() {
        if mode == .annotation {
            guard let prev = undoStack.popLast() else { return }
            redoStack.append(gtBoxes)
            gtBoxes = prev
            selectedBoxIndex = nil
            onBoxesMutated()
        } else if !currentImagePath.isEmpty {
            applyMaskAction("undo")
        }
    }

    public func redo() {
        if mode == .annotation {
            guard let next = redoStack.popLast() else { return }
            undoStack.append(gtBoxes)
            gtBoxes = next
            selectedBoxIndex = nil
            onBoxesMutated()
        } else if !currentImagePath.isEmpty {
            applyMaskAction("redo")
        }
    }

    @discardableResult
    public func saveCurrentAnnotations() throws -> SaveAnnotationsPayload {
        guard annotationsLoaded, currentIndex >= 0 else {
            throw AnomaBridgeError.engineFailure("尚未加载当前图片标注")
        }
        let saved = try bridge.saveAnnotations(index: currentIndex, boxes: gtBoxes)
        gtExistsOnDisk = saved.exists
        gtCanRetryDelete = false
        boxesDirty = false
        updateWindowDocumentState()
        let file = URL(fileURLWithPath: saved.gt_path).lastPathComponent
        if saved.deleted {
            statusMessage = "当前无标签，已删除 \(file)。"
        } else if saved.exists {
            statusMessage = "可编辑标签已保存（\(saved.box_count) 个框）。"
        } else {
            statusMessage = "当前无标签，未创建标签文件。"
        }
        return saved
    }

    @discardableResult
    public func flushPendingAnnotationsOnClose() -> Error? {
        guard canSaveAnnotations else { return nil }
        do {
            try saveCurrentAnnotations()
            return nil
        } catch {
            statusMessage = "保存失败：\(error.localizedDescription)"
            return error
        }
    }

    public func cleanupEmptyLabels() async throws -> CleanupEmptyLabelsPayload {
        guard !images.isEmpty else {
            return CleanupEmptyLabelsPayload(scanned: 0, deleted: 0, deleted_paths: [], errors: [], cancelled: false)
        }
        var flushedDeletedPath: String?
        if canSaveAnnotations {
            let saved = try saveCurrentAnnotations()
            if saved.deleted {
                flushedDeletedPath = saved.gt_path
            }
        }

        let engine = self.bridge
        let raw = try await Task.detached(priority: .userInitiated) {
            try engine.cleanupEmptyLabels()
        }.value

        var deletedPaths = raw.deleted_paths
        var scanned = raw.scanned
        if let flushed = flushedDeletedPath, !deletedPaths.contains(flushed) {
            deletedPaths.insert(flushed, at: 0)
            scanned += 1
        }

        let result = CleanupEmptyLabelsPayload(
            scanned: scanned,
            deleted: deletedPaths.count,
            deleted_paths: deletedPaths,
            errors: raw.errors,
            cancelled: raw.cancelled
        )

        if currentIndex >= 0, !gtPath.isEmpty, deletedPaths.contains(gtPath) {
            gtExistsOnDisk = false
            gtCanRetryDelete = false
            updateWindowDocumentState()
        }

        if result.deleted > 0 {
            statusMessage = result.errors.isEmpty
                ? "已清理 \(result.deleted) 个空标签文件（共检查 \(result.scanned) 个）。"
                : "已清理 \(result.deleted) 个空标签文件，\(result.errors.count) 个无法处理。"
        } else if result.errors.isEmpty {
            statusMessage = "未发现空标签文件（共检查 \(result.scanned) 个）。"
        } else {
            statusMessage = "空标签清理存在 \(result.errors.count) 个异常：\(result.errors[0])"
        }
        return result
    }

    public func refreshDatasetMetrics() async {
        guard hasComparison else {
            recallText = ""
            return
        }
        metricsCancelToken?.cancel()
        let token = CancelTokenHandle()
        metricsCancelToken = token
        recallText = "数据集缺陷检出率  统计中…"
        let cov = minCoverage
        let engine = bridge

        do {
            let res = try await Task.detached(priority: .utility) {
                try engine.scanDatasetMetrics(minCoverage: cov, cancelToken: token)
            }.value
            datasetMatched = res.total_matched
            datasetTotalGt = res.total_gt
            datasetTotalPred = res.total_predicted
            if currentIndex >= 0, let single = try? bridge.evaluateSingleImageMetrics(gtBoxes: gtBoxes, predBoxes: predictionBoxes, minCoverage: minCoverage) {
                baselineSingleMetrics = single
            }
            formatRecallBadge(errorCount: res.error_count)
        } catch {
            // Cancelled or interrupted scan
        }
    }

    public func recordCell(isDefect: Bool) {
        guard currentCellIndex < totalCells, !currentImagePath.isEmpty else { return }
        if let st = try? bridge.maskAction(
            action: "fill_cell",
            imagePath: currentImagePath,
            width: imageWidth,
            height: imageHeight,
            stride: stride,
            cellIndex: currentCellIndex,
            value: isDefect ? 255 : 0
        ) {
            maskStatus = st
            totalCells = st.total_cells
            if currentCellIndex < totalCells {
                currentCellIndex += 1
            }
            refreshMaskOverlay()
        }
    }

    public func clearMask() {
        guard canClearMask else { return }
        applyMaskAction("clear")
    }

    private func applyMaskAction(_ action: String) {
        do {
            maskStatus = try bridge.maskAction(action: action, imagePath: currentImagePath,
                                               width: imageWidth, height: imageHeight, stride: stride)
            if action == "clear" { currentCellIndex = 0 }
            refreshMaskOverlay()
        } catch { statusMessage = error.localizedDescription }
    }

    public func runParallelSlice() async throws -> SliceResultPayload {
        activeExports += 1
        defer { activeExports -= 1 }
        let idx = currentIndex
        let pw = patchWidth
        let ph = patchHeight
        let st = stride
        let th = thresholdPercent / 100.0
        let nd = normalDir
        let ad = abnormalDir
        let engine = bridge

        let out = try await Task.detached(priority: .userInitiated) {
            try engine.sliceImage(index: idx, patchWidth: pw, patchHeight: ph, stride: st, threshold: th, normalDir: nd, abnormalDir: ad)
        }.value

        slicedOutputs = out.abnormal_paths.map { "[Abnormal] " + URL(fileURLWithPath: $0).lastPathComponent }
            + out.normal_paths.map { "[Normal] " + URL(fileURLWithPath: $0).lastPathComponent }
        return out
    }

    private func refreshGridStatus() {
        maskStatus = nil
        guard !currentImagePath.isEmpty, imageWidth > 0, imageHeight > 0 else {
            totalCells = 0
            return
        }
        guard mode == .slicing else { totalCells = 0; return }
        if let st = try? bridge.maskAction(action: "init", imagePath: currentImagePath, width: imageWidth, height: imageHeight, stride: stride) {
            maskStatus = st
            totalCells = st.total_cells
            if currentCellIndex >= totalCells { currentCellIndex = 0 }
        } else { totalCells = 0 }
    }

    private func refreshMaskOverlay() {
        guard mode == .slicing, !currentImagePath.isEmpty else {
            maskOverlayCGImage = nil
            return
        }
        maskOverlayCGImage = try? bridge.renderMaskOverlayCGImage(path: currentImagePath, maxDim: 4096, opacityAlpha: 255)
    }

    private func pushUndo() {
        if undoStack.count >= 100 {
            undoStack.removeFirst()
        }
        undoStack.append(gtBoxes)
        redoStack.removeAll()
    }

    private func onBoxesMutated() {
        boxesDirty = true
        updateWindowDocumentState()
        let file = URL(fileURLWithPath: gtPath).lastPathComponent
        statusMessage = (gtBoxes.isEmpty && gtExistsOnDisk)
            ? "当前无标签，保存或切图后将删除 \(file)。"
            : "有未保存的标签修改。"

        if hasComparison, let now = try? bridge.evaluateSingleImageMetrics(gtBoxes: gtBoxes, predBoxes: predictionBoxes, minCoverage: minCoverage) {
            datasetMatched += now.matched - baselineSingleMetrics.matched
            datasetTotalGt += now.gt_count - baselineSingleMetrics.gt_count
            datasetTotalPred += now.pred_count - baselineSingleMetrics.pred_count
            baselineSingleMetrics = now
            formatRecallBadge(errorCount: 0)
        }
    }

    private func formatRecallBadge(errorCount: Int) {
        if errorCount > 0 {
            recallText = "数据集缺陷检出率  —   \(errorCount) 张无法统计"
            return
        }
        let rateStr = datasetTotalGt > 0
            ? String(format: "%.1f%%", Double(datasetMatched) * 100.0 / Double(datasetTotalGt))
            : "—"
        let fn = max(0, datasetTotalGt - datasetMatched)
        let fp = max(0, datasetTotalPred - datasetMatched)
        recallText = "检出率 \(rateStr)  ·  匹配 \(datasetMatched)/\(datasetTotalGt)  ·  漏检 \(fn)  ·  多检 \(fp)"
    }

    /// Native macOS window polish: red close-button edited dot (`isDocumentEdited`) and titlebar file proxy icon (`representedURL`)!
    private func updateWindowDocumentState() {
        guard let window = NSApp?.mainWindow ?? NSApp?.windows.first else { return }
        window.isDocumentEdited = canSaveAnnotations
        if !currentImagePath.isEmpty {
            window.representedURL = URL(fileURLWithPath: currentImagePath)
        }
    }
}

extension WorkspaceStore {
    func saveEdits() {
        guard canSaveAnnotations else { return }
        do { try saveCurrentAnnotations() }
        catch { statusMessage = "保存失败：\(error.localizedDescription)" }
    }
}
