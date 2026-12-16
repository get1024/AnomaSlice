import AppKit
import SwiftUI

public struct InteractiveAnnotationCanvas: NSViewRepresentable {
    @ObservedObject var store: WorkspaceStore

    public init(store: WorkspaceStore) {
        self.store = store
    }

    public func makeNSView(context: Context) -> AnnotationCanvasNSView {
        let view = AnnotationCanvasNSView()
        view.store = store
        return view
    }

    public func updateNSView(_ nsView: AnnotationCanvasNSView, context: Context) {
        nsView.store = store
        nsView.syncWithStore()
    }
}

/// Pure AppKit 120Hz ProMotion canvas supporting:
/// - Trackpad pinch-to-zoom (`magnify(with:)`) & smooth two-finger precise scroll (`scrollWheel(with:)`)
/// - Three-finger-drag / left-drag bounding box creation & right-drag panning
/// - Deep-zoom dynamic 1:1 full-resolution tile streaming for >5120x5120 / 16K+ line-scan images
/// - Inline floating `NSTextField` alias auto-confirm with 800ms prefix disambiguation
public final class AnnotationCanvasNSView: NSView, NSTextFieldDelegate {
    weak var store: WorkspaceStore?

    private var clearShortcut = ClearShortcut()
    private var inputMonitor: Any?
    private var lastLoadedPath: String = ""
    private var lastFitToken: UUID = UUID()
    private var zoom: CGFloat = 1.0
    private var fitZoom: CGFloat = 1.0
    private var panOffset: CGPoint = .zero
    private var userAdjustedView = false

    private var deepZoomTile: CGImage?
    private var deepZoomSceneRect: CGRect = .zero

    private var panLastScreen: CGPoint?
    private var dragStartScene: CGPoint?
    private var dragCurrentScene: CGPoint?
    private var pendingRectScene: CGRect?
    private var renamingIndex: Int?

    private let inlineField = NSTextField()
    private var aliasDebounceTask: Task<Void, Never>?

    override public var isFlipped: Bool { true }
    override public var acceptsFirstResponder: Bool { true }

    override public init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        setupView()
    }

    required init?(coder: NSCoder) {
        super.init(coder: coder)
        setupView()
    }

    private func setupView() {
        wantsLayer = true
        layerContentsRedrawPolicy = .onSetNeedsDisplay

        inlineField.placeholderString = "别名自动确认 · 自由文本按 Enter"
        inlineField.font = NSFont.systemFont(ofSize: 13, weight: .medium)
        inlineField.isBezeled = true
        inlineField.bezelStyle = .roundedBezel
        inlineField.isHidden = true
        inlineField.delegate = self
        addSubview(inlineField)
    }

    // Lists and toolbar controls can hold focus after opening or switching images.
    // Monitor only this workspace window and leave all text editing to AppKit.
    override public func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        clearShortcut.cancel()
        if let inputMonitor { NSEvent.removeMonitor(inputMonitor) }
        inputMonitor = nil
        guard window != nil else { return }
        inputMonitor = NSEvent.addLocalMonitorForEvents(
            matching: [.keyDown, .flagsChanged, .leftMouseDown, .rightMouseDown, .otherMouseDown]
        ) { [weak self] event in
            guard let self else { return event }
            return self.handleClearShortcut(event)
        }
    }

    private func handleClearShortcut(_ event: NSEvent) -> NSEvent? {
        guard event.type == .keyDown, let window, event.window === window, window.isKeyWindow,
              window.attachedSheet == nil, NSApp.modalWindow == nil,
              !(window.firstResponder is NSText), !(window.firstResponder is NSTextField),
              inlineField.isHidden, dragStartScene == nil, panLastScreen == nil,
              let store, store.mode == .annotation, !store.openingDataset,
              !store.showingDatasetSheet, !store.showingCatalogSheet,
              store.overviewCGImage != nil, !store.gtBoxes.isEmpty,
              event.modifierFlags.intersection([.command, .option, .control, .shift, .function]).isEmpty,
              event.charactersIgnoringModifiers?.lowercased() == "c" else {
            clearShortcut.cancel()
            return event
        }
        if clearShortcut.press(path: store.currentImagePath, at: event.timestamp, isRepeat: event.isARepeat) {
            store.clearAllBoxes()
        }
        return nil
    }

    func syncWithStore() {
        guard let store = store else { return }
        if store.mode != .annotation || store.openingDataset || store.gtBoxes.isEmpty {
            clearShortcut.cancel()
        }
        if store.currentImagePath != lastLoadedPath || store.fitTrigger != lastFitToken {
            clearShortcut.cancel()
            lastLoadedPath = store.currentImagePath
            lastFitToken = store.fitTrigger
            deepZoomTile = nil
            userAdjustedView = false
            cancelInlineEditor()
            fitImage()
        }
        needsDisplay = true
    }

    override public func setFrameSize(_ newSize: NSSize) {
        super.setFrameSize(newSize)
        if !userAdjustedView {
            fitImage()
        } else {
            updateDeepZoomTileIfNeeded()
            positionInlineField()
        }
    }

    func fitImage() {
        guard let store = store, store.imageWidth > 0, store.imageHeight > 0, bounds.width > 8, bounds.height > 8 else {
            return
        }
        let iw = CGFloat(store.imageWidth)
        let ih = CGFloat(store.imageHeight)
        fitZoom = max(0.0001, min(bounds.width / iw, bounds.height / ih))
        zoom = fitZoom
        panOffset = CGPoint(
            x: (bounds.width - iw * zoom) * 0.5,
            y: (bounds.height - ih * zoom) * 0.5
        )
        deepZoomTile = nil
        positionInlineField()
        needsDisplay = true
    }

    private func screenToScene(_ pt: CGPoint) -> CGPoint {
        CGPoint(x: (pt.x - panOffset.x) / zoom, y: (pt.y - panOffset.y) / zoom)
    }

    private func sceneToScreen(_ pt: CGPoint) -> CGPoint {
        CGPoint(x: pt.x * zoom + panOffset.x, y: pt.y * zoom + panOffset.y)
    }

    private func clampToImage(_ scene: CGPoint) -> CGPoint {
        guard let store = store else { return scene }
        return CGPoint(
            x: min(max(0, scene.x), CGFloat(store.imageWidth)),
            y: min(max(0, scene.y), CGFloat(store.imageHeight))
        )
    }

    private func zoomAt(screenPoint: CGPoint, factor: CGFloat) {
        let target = min(max(zoom * factor, fitZoom * 0.1), max(64.0, fitZoom * 30.0))
        guard target != zoom else { return }
        let anchor = screenToScene(screenPoint)
        zoom = target
        panOffset = CGPoint(
            x: screenPoint.x - anchor.x * zoom,
            y: screenPoint.y - anchor.y * zoom
        )
        userAdjustedView = true
        updateDeepZoomTileIfNeeded()
        positionInlineField()
        needsDisplay = true
    }

    private func updateDeepZoomTileIfNeeded() {
        guard let store = store,
              let overview = store.overviewCGImage,
              !store.currentImagePath.isEmpty,
              (store.imageWidth > 4096 || store.imageHeight > 4096) else {
            deepZoomTile = nil
            return
        }

        let overviewRatio = CGFloat(overview.width) / max(1.0, CGFloat(store.imageWidth))
        if zoom <= overviewRatio * 1.35 {
            deepZoomTile = nil
            return
        }

        let tl = screenToScene(.zero)
        let br = screenToScene(CGPoint(x: bounds.width, y: bounds.height))
        let x0 = UInt64(max(0, min(Double(store.imageWidth - 1), floor(Double(tl.x)))))
        let y0 = UInt64(max(0, min(Double(store.imageHeight - 1), floor(Double(tl.y)))))
        let x1 = UInt64(max(Double(x0 + 1), min(Double(store.imageWidth), ceil(Double(br.x)))))
        let y1 = UInt64(max(Double(y0 + 1), min(Double(store.imageHeight), ceil(Double(br.y)))))
        let rw = min(x1 - x0, 4096)
        let rh = min(y1 - y0, 4096)
        let visible = CGRect(x: CGFloat(x0), y: CGFloat(y0), width: CGFloat(rw), height: CGFloat(rh))
        if deepZoomTile != nil && deepZoomSceneRect.contains(visible) { return }

        let padX = min(rw / 6, (4096 - rw) / 2)
        let padY = min(rh / 6, (4096 - rh) / 2)
        let left = x0 - min(x0, padX)
        let top = y0 - min(y0, padY)
        let width = min(store.imageWidth - left, rw + 2 * padX)
        let height = min(store.imageHeight - top, rh + 2 * padY)
        let req = CGRect(x: CGFloat(left), y: CGFloat(top), width: CGFloat(width), height: CGFloat(height))
        if let tile = try? store.bridge.decodeRegionCGImage(path: store.currentImagePath, x: left, y: top, width: width, height: height) {
            deepZoomTile = tile
            deepZoomSceneRect = req
        }
    }

    // MARK: - Native macOS Trackpad & Mouse Handling

    override public func magnify(with event: NSEvent) {
        let local = convert(event.locationInWindow, from: nil)
        zoomAt(screenPoint: local, factor: max(0.2, 1.0 + event.magnification))
    }

    override public func scrollWheel(with event: NSEvent) {
        // Distinguish macOS precise trackpad two-finger pan from notched wheel zoom
        if event.hasPreciseScrollingDeltas || !event.phase.isEmpty || !event.momentumPhase.isEmpty {
            panOffset.x += event.scrollingDeltaX
            panOffset.y += event.scrollingDeltaY
            userAdjustedView = true
            updateDeepZoomTileIfNeeded()
            positionInlineField()
            needsDisplay = true
        } else if event.scrollingDeltaY != 0 {
            let local = convert(event.locationInWindow, from: nil)
            let factor = pow(1.25, event.scrollingDeltaY / 12.0)
            zoomAt(screenPoint: local, factor: factor)
        }
    }

    override public func rightMouseDown(with event: NSEvent) {
        panLastScreen = convert(event.locationInWindow, from: nil)
        NSCursor.closedHand.set()
    }

    override public func rightMouseDragged(with event: NSEvent) {
        guard let last = panLastScreen else { return }
        let cur = convert(event.locationInWindow, from: nil)
        panOffset.x += cur.x - last.x
        panOffset.y += cur.y - last.y
        panLastScreen = cur
        userAdjustedView = true
        updateDeepZoomTileIfNeeded()
        positionInlineField()
        needsDisplay = true
    }

    override public func rightMouseUp(with event: NSEvent) {
        panLastScreen = nil
        NSCursor.crosshair.set()
    }

    override public func mouseDown(with event: NSEvent) {
        guard let store = store, store.imageWidth > 0 else { return }
        let local = convert(event.locationInWindow, from: nil)
        let scene = screenToScene(local)

        if store.mode == .slicing {
            if scene.x >= 0 && scene.y >= 0 && scene.x < CGFloat(store.imageWidth) && scene.y < CGFloat(store.imageHeight) {
                let cols = (store.imageWidth + store.stride - 1) / store.stride
                store.currentCellIndex = (UInt64(scene.y) / store.stride) * cols + (UInt64(scene.x) / store.stride)
                needsDisplay = true
            }
            return
        }

        if event.clickCount == 2 {
            cancelInlineEditor()
            if let hit = hitTestBox(scene) {
                store.selectedBoxIndex = hit
                renamingIndex = hit
                openInlineEditor(text: store.gtBoxes[hit].label)
            }
            return
        }

        if !inlineField.isHidden {
            if !inlineField.stringValue.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                commitInlineEditor()
            } else {
                cancelInlineEditor()
            }
        }

        window?.makeFirstResponder(self)
        if scene.x >= 0 && scene.y >= 0 && scene.x <= CGFloat(store.imageWidth) && scene.y <= CGFloat(store.imageHeight) {
            dragStartScene = clampToImage(scene)
            dragCurrentScene = dragStartScene
            needsDisplay = true
        }
    }

    override public func mouseDragged(with event: NSEvent) {
        guard dragStartScene != nil else { return }
        let local = convert(event.locationInWindow, from: nil)
        dragCurrentScene = clampToImage(screenToScene(local))
        needsDisplay = true
    }

    override public func mouseUp(with event: NSEvent) {
        guard let start = dragStartScene, let store = store else { return }
        let local = convert(event.locationInWindow, from: nil)
        let end = clampToImage(screenToScene(local))
        dragStartScene = nil
        dragCurrentScene = nil

        let rect = CGRect(
            x: min(start.x, end.x),
            y: min(start.y, end.y),
            width: abs(end.x - start.x),
            height: abs(end.y - start.y)
        )
        if rect.width < 2 || rect.height < 2 {
            store.selectedBoxIndex = hitTestBox(end)
            needsDisplay = true
        } else {
            pendingRectScene = CGRect(
                x: floor(rect.minX),
                y: floor(rect.minY),
                width: max(1, ceil(rect.maxX) - floor(rect.minX)),
                height: max(1, ceil(rect.maxY) - floor(rect.minY))
            )
            renamingIndex = nil
            openInlineEditor(text: "")
            needsDisplay = true
        }
    }

    override public func keyDown(with event: NSEvent) {
        guard let store = store else { return }
        switch event.keyCode {
        case 0: // 'A'
            store.navigatePrevious()
        case 2: // 'D'
            store.navigateNext()
        case 51, 117: // Backspace or Forward Delete on Mac keyboards
            if store.mode == .annotation {
                store.deleteSelectedBox()
                needsDisplay = true
            }
        case 53: // Escape
            cancelInlineEditor()
            store.selectedBoxIndex = nil
            needsDisplay = true
        default:
            super.keyDown(with: event)
        }
    }

    private func hitTestBox(_ scene: CGPoint) -> Int? {
        guard let store = store else { return nil }
        for i in stride(from: store.gtBoxes.count - 1, through: 0, by: -1) {
            if store.gtBoxes[i].rect.contains(scene) {
                return i
            }
        }
        return nil
    }

    // MARK: - Inline Alias Auto-Confirm Editor

    private func openInlineEditor(text: String) {
        store?.editingLabel = true
        aliasDebounceTask?.cancel()
        inlineField.stringValue = text
        inlineField.isHidden = false
        positionInlineField()
        window?.makeFirstResponder(inlineField)
        inlineField.selectText(nil)
    }

    private func positionInlineField() {
        guard !inlineField.isHidden, let store = store else { return }
        let targetRect: CGRect? = pendingRectScene ?? (renamingIndex.flatMap { idx in
            idx < store.gtBoxes.count ? store.gtBoxes[idx].rect : nil
        })
        guard let r = targetRect else { return }
        let tl = sceneToScreen(r.origin)
        let w: CGFloat = 250
        let h: CGFloat = 30
        let x = min(max(8, tl.x), max(8, bounds.width - w - 8))
        let y = min(max(8, tl.y - h - 4), max(8, bounds.height - h - 8))
        inlineField.frame = CGRect(x: x, y: y, width: w, height: h)
    }

    private func cancelInlineEditor() {
        store?.editingLabel = false
        aliasDebounceTask?.cancel()
        pendingRectScene = nil
        renamingIndex = nil
        inlineField.isHidden = true
        inlineField.stringValue = ""
        needsDisplay = true
    }

    private func commitInlineEditor() {
        aliasDebounceTask?.cancel()
        guard let store = store else { return }
        let raw = inlineField.stringValue.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !raw.isEmpty else { return }
        do {
            if let idx = renamingIndex {
                try store.renameBox(at: idx, rawLabel: raw)
            } else if let r = pendingRectScene {
                try store.addBox(rect: r, rawLabel: raw)
            }
            cancelInlineEditor()
            window?.makeFirstResponder(self)
        } catch {
            store.statusMessage = error.localizedDescription
        }
    }

    public func controlTextDidChange(_ obj: Notification) {
        aliasDebounceTask?.cancel()
        guard let store = store else { return }
        switch store.inspectTypedToken(inlineField.stringValue) {
        case .confirmNow:
            commitInlineEditor()
        case .debounce800ms:
            aliasDebounceTask = Task { @MainActor [weak self] in
                try? await Task.sleep(nanoseconds: 800_000_000)
                guard !Task.isCancelled else { return }
                self?.commitInlineEditor()
            }
        case .waitEnter:
            break
        }
    }

    public func control(_ control: NSControl, textView: NSTextView, doCommandBy commandSelector: Selector) -> Bool {
        if commandSelector == #selector(NSResponder.insertNewline(_:)) {
            commitInlineEditor()
            return true
        }
        if commandSelector == #selector(NSResponder.cancelOperation(_:)) {
            cancelInlineEditor()
            window?.makeFirstResponder(self)
            return true
        }
        return false
    }

    // MARK: - CoreGraphics Drawing

    override public func draw(_ dirtyRect: NSRect) {
        guard let ctx = NSGraphicsContext.current?.cgContext else { return }
        ctx.setFillColor(NSColor(calibratedRed: 0.06, green: 0.075, blue: 0.095, alpha: 1.0).cgColor)
        ctx.fill(bounds)

        guard let store = store, let overview = store.overviewCGImage, store.imageWidth > 0, store.imageHeight > 0 else {
            return
        }

        let destRect = CGRect(
            x: panOffset.x,
            y: panOffset.y,
            width: CGFloat(store.imageWidth) * zoom,
            height: CGFloat(store.imageHeight) * zoom
        )

        ctx.saveGState()
        ctx.interpolationQuality = zoom >= 2.0 ? .none : .high
        // CGContext draws CGImages bottom-up in a flipped NSView unless locally flipped
        drawCGImageInFlippedView(ctx, image: overview, rect: destRect)

        if let tile = deepZoomTile {
            let tl = sceneToScreen(deepZoomSceneRect.origin)
            let tileRect = CGRect(
                x: tl.x,
                y: tl.y,
                width: deepZoomSceneRect.width * zoom,
                height: deepZoomSceneRect.height * zoom
            )
            drawCGImageInFlippedView(ctx, image: tile, rect: tileRect)
        }
        ctx.restoreGState()

        if store.mode == .annotation {
            drawAnnotationOverlays(ctx, store: store)
        } else {
            drawSlicingOverlays(ctx, store: store, imageRect: destRect)
        }
    }

    private func drawCGImageInFlippedView(_ ctx: CGContext, image: CGImage, rect: CGRect) {
        ctx.saveGState()
        ctx.translateBy(x: rect.minX, y: rect.maxY)
        ctx.scaleBy(x: 1.0, y: -1.0)
        ctx.draw(image, in: CGRect(origin: .zero, size: rect.size))
        ctx.restoreGState()
    }

    private func drawAnnotationOverlays(_ ctx: CGContext, store: WorkspaceStore) {
        let cyan = NSColor(calibratedRed: 0.0, green: 0.835, blue: 0.91, alpha: 1.0)
        for (i, pred) in store.predictionBoxes.enumerated() {
            let sr = sceneRectToScreen(pred.rect)
            ctx.saveGState()
            ctx.setStrokeColor(cyan.cgColor)
            ctx.setLineWidth(2.0)
            ctx.setLineDash(phase: 0, lengths: [6, 4])
            ctx.stroke(sr)
            ctx.restoreGState()
            if store.showPredictionText {
                let prefix = store.showBoxNumbers ? "对照 \(i + 1) · " : "对照 · "
                drawBadge(caption: prefix + pred.label, boxRect: sr, color: cyan, below: true)
            }
        }

        for (i, box) in store.gtBoxes.enumerated() {
            let selected = store.selectedBoxIndex == i
            let color = paletteColor(label: box.label, hex: box.color)
            let sr = sceneRectToScreen(box.rect)
            ctx.saveGState()
            ctx.setFillColor(color.withAlphaComponent(selected ? 0.16 : 0.06).cgColor)
            ctx.fill(sr)
            ctx.setStrokeColor((selected ? NSColor.white : color).cgColor)
            ctx.setLineWidth(selected ? 3.0 : 2.0)
            ctx.stroke(sr)
            ctx.restoreGState()
            let prefix = store.showBoxNumbers ? "\(i + 1) · " : ""
            drawBadge(caption: prefix + box.label, boxRect: sr, color: color, below: false)
        }

        if let draft = pendingRectScene ?? (dragStartScene.flatMap { s in
            dragCurrentScene.map { e in
                CGRect(x: min(s.x, e.x), y: min(s.y, e.y), width: abs(e.x - s.x), height: abs(e.y - s.y))
            }
        }) {
            let sr = sceneRectToScreen(draft)
            let accent = NSColor(calibratedRed: 0.286, green: 0.729, blue: 1.0, alpha: 1.0)
            ctx.saveGState()
            ctx.setFillColor(accent.withAlphaComponent(0.12).cgColor)
            ctx.fill(sr)
            ctx.setStrokeColor(accent.cgColor)
            ctx.setLineWidth(2.0)
            ctx.setLineDash(phase: 0, lengths: [6, 4])
            ctx.stroke(sr)
            ctx.restoreGState()
        }
    }

    private func drawSlicingOverlays(_ ctx: CGContext, store: WorkspaceStore, imageRect: CGRect) {
        if let maskImg = store.maskOverlayCGImage {
            ctx.saveGState()
            ctx.interpolationQuality = .none
            ctx.setAlpha(CGFloat(Int(store.maskOpacityPercent * 255 / 100)) / 255)
            drawCGImageInFlippedView(ctx, image: maskImg, rect: imageRect)
            ctx.restoreGState()
        }

        let step = CGFloat(max(1, store.stride))
        ctx.saveGState()
        ctx.setStrokeColor(NSColor.cyan.withAlphaComponent(0.55).cgColor)
        ctx.setLineWidth(1.0)
        var x: CGFloat = 0
        while x <= CGFloat(store.imageWidth) {
            let sx = x * zoom + panOffset.x
            ctx.move(to: CGPoint(x: sx, y: imageRect.minY))
            ctx.addLine(to: CGPoint(x: sx, y: imageRect.maxY))
            x += step
        }
        var y: CGFloat = 0
        while y <= CGFloat(store.imageHeight) {
            let sy = y * zoom + panOffset.y
            ctx.move(to: CGPoint(x: imageRect.minX, y: sy))
            ctx.addLine(to: CGPoint(x: imageRect.maxX, y: sy))
            y += step
        }
        ctx.strokePath()

        let cols = (store.imageWidth + store.stride - 1) / store.stride
        if cols > 0 && store.currentCellIndex < store.totalCells {
            let row = store.currentCellIndex / cols
            let col = store.currentCellIndex % cols
            let cx = col * store.stride
            let cy = row * store.stride
            let cw = min(store.stride, store.imageWidth - cx)
            let ch = min(store.stride, store.imageHeight - cy)
            let active = sceneRectToScreen(CGRect(x: CGFloat(cx), y: CGFloat(cy), width: CGFloat(cw), height: CGFloat(ch)))
            ctx.setStrokeColor(NSColor.magenta.cgColor)
            ctx.setLineWidth(3.0)
            ctx.stroke(active)
        }
        ctx.restoreGState()
    }

    private func drawBadge(caption: String, boxRect: CGRect, color: NSColor, below: Bool) {
        let attrs: [NSAttributedString.Key: Any] = [
            .font: NSFont(name: "PingFang SC", size: 11.5) ?? NSFont.systemFont(ofSize: 11.5, weight: .medium),
            .foregroundColor: NSColor.white
        ]
        let str = NSAttributedString(string: caption, attributes: attrs)
        let sz = str.size()
        let w = sz.width + 12
        let h = sz.height + 4
        let x = boxRect.minX
        let y = below ? boxRect.maxY + 2 : boxRect.minY - h - 2
        let badge = CGRect(x: x, y: y, width: w, height: h)

        NSColor(calibratedRed: 0.094, green: 0.11, blue: 0.137, alpha: 0.88).setFill()
        badge.fill()
        color.setFill()
        CGRect(x: x, y: y, width: 2.5, height: h).fill()
        str.draw(at: CGPoint(x: x + 6, y: y + 2))
    }

    private func sceneRectToScreen(_ r: CGRect) -> CGRect {
        let tl = sceneToScreen(r.origin)
        return CGRect(x: tl.x, y: tl.y, width: max(1, r.width * zoom), height: max(1, r.height * zoom))
    }

    private func paletteColor(label: String, hex: String?) -> NSColor {
        if let h = hex?.trimmingCharacters(in: CharacterSet(charactersIn: "# ")), h.count == 6,
           let val = UInt32(h, radix: 16) {
            return NSColor(
                calibratedRed: CGFloat((val >> 16) & 0xFF) / 255.0,
                green: CGFloat((val >> 8) & 0xFF) / 255.0,
                blue: CGFloat(val & 0xFF) / 255.0,
                alpha: 1.0
            )
        }
        switch label {
        case "掉漆": return .systemYellow
        case "划痕": return .systemRed
        case "污渍": return .systemBlue
        case "其他": return .systemGreen
        default: return .systemTeal
        }
    }
}
