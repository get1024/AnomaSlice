import AppKit
import SwiftUI

@main
struct AnomaSliceMacApp: App {
    @StateObject private var store = WorkspaceStore()

    init() {
        if CommandLine.arguments.contains("--smoke-test") {
            do {
                let bridge = try AnomaEngineBridge()
                let cat = try bridge.getCatalog()
                guard cat.records.count == 4, try bridge.resolveLabelToken("2").resolved == "划痕" else {
                    fputs("Smoke test catalog verification failed\n", stderr)
                    exit(1)
                }
                exit(0)
            } catch {
                fputs("Smoke test failed: \(error)\n", stderr)
                exit(1)
            }
        }
    }

    var body: some Scene {
        WindowGroup("AnomaSlice") {
            MainWorkspaceView(store: store)
                .frame(minWidth: 1120, minHeight: 720)
        }
        .commands {
            // Standard macOS Application Menu placement for "Check for Updates…"
            CommandGroup(after: .appInfo) {
                Button("检查更新…") {
                    NSWorkspace.shared.open(URL(string: "https://github.com/get1024/AnomaSlice/releases/latest")!)
                }
            }
            CommandGroup(replacing: .newItem) {
                Button("打开数据集…") {
                    promptOpenDataset()
                }
                .keyboardShortcut("i", modifiers: [.command])

                Button("保存可编辑标签") {
                    try? store.saveCurrentAnnotations()
                }
                .keyboardShortcut("s", modifiers: [.command])

                Divider()

                Button("导出图片或缺陷裁剪图…") {
                    promptExportVisuals()
                }
                .disabled(store.images.isEmpty)
            }
            CommandGroup(replacing: .undoRedo) {
                Button("撤销") { store.undo() }
                    .keyboardShortcut("z", modifiers: [.command])
                Button("重做") { store.redo() }
                    .keyboardShortcut("z", modifiers: [.command, .shift])
            }
        }

        // Standard macOS Settings Scene (⌘,) for Defect Classes & Aliases
        Settings {
            CatalogSettingsView(store: store)
                .frame(width: 480, height: 340)
        }
    }

    private func promptOpenDataset() {
        let panel = NSOpenPanel()
        panel.title = "选择图片文件夹、单张图片或 XML/YOLO 标签"
        panel.canChooseDirectories = true
        panel.canChooseFiles = true
        panel.allowsMultipleSelection = false
        if panel.runModal() == .OK, let url = panel.url {
            Task {
                try? await store.openDataset(sourcePath: url.path)
            }
        }
    }

    private func promptExportVisuals() {
        guard !store.images.isEmpty else { return }
        let panel = NSOpenPanel()
        panel.title = "选择导出 PNG 输出目录"
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.canCreateDirectories = true
        if panel.runModal() == .OK, let url = panel.url {
            let layers = store.hasComparison ? ["gt", "prediction"] : ["gt"]
            let idx = store.currentIndex
            let boxes = store.gtBoxes
            let engine = store.bridge
            Task.detached(priority: .userInitiated) {
                if let res = try? engine.exportVisuals(mode: "all_images", layers: layers, directory: url.path, currentIndex: idx, currentGt: boxes) {
                    await MainActor.run {
                        store.statusMessage = "已并行导出 \(res.written) 个 PNG 文件到 \(url.lastPathComponent)"
                    }
                }
            }
        }
    }
}

struct MainWorkspaceView: View {
    @ObservedObject var store: WorkspaceStore
    @State private var showingComparisonSheet = false
    @State private var sourceInput = ""
    @State private var gtInput = ""
    @State private var predInput = ""

    var body: some View {
        NavigationSplitView {
            // Translucent Vibrancy macOS Sidebar
            VStack(alignment: .leading, spacing: 12) {
                if store.mode == .annotation {
                    annotationSidebar
                } else {
                    slicingSidebar
                }
            }
            .padding(12)
            .navigationSplitViewColumnWidth(min: 260, ideal: 295, max: 360)
        } detail: {
            VStack(spacing: 0) {
                InteractiveAnnotationCanvas(store: store)
                Divider()
                HStack {
                    Text(store.statusMessage)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    Spacer()
                    if store.imageWidth > 0 {
                        Text("\(store.imageWidth) × \(store.imageHeight) px")
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(.secondary)
                    }
                    Text(store.positionSummary)
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(.secondary)
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 5)
                .background(.bar)
            }
        }
        .toolbar {
            ToolbarItemGroup(placement: .navigation) {
                Button {
                    showingComparisonSheet = true
                } label: {
                    Label("打开数据集", systemImage: "folder.badge.plus")
                }
                .help("打开图片目录及可选对照标签 (⌘I)")

                Picker("模式", selection: $store.mode) {
                    ForEach(MacWorkMode.allCases) { m in
                        Text(m.title).tag(m)
                    }
                }
                .pickerStyle(.segmented)
                .frame(width: 170)
            }

            ToolbarItemGroup(placement: .principal) {
                if store.hasComparison && store.mode == .annotation {
                    HStack(spacing: 8) {
                        Text(store.recallText)
                            .font(.callout.weight(.semibold))
                            .padding(.horizontal, 10)
                            .padding(.vertical, 3)
                            .background(.quaternary, in: Capsule())

                        Picker("条件", selection: $store.minCoverage) {
                            Text("有交集").tag(0.0)
                            Text("小框覆盖率 ≥ 50%").tag(0.5)
                        }
                        .frame(width: 165)
                    }
                }
            }

            ToolbarItemGroup(placement: .primaryAction) {
                Button {
                    store.fitTrigger = UUID()
                } label: {
                    Label("适应窗口", systemImage: "arrow.up.left.and.arrow.down.right")
                }

                Button {
                    store.navigatePrevious()
                } label: {
                    Label("上一张", systemImage: "chevron.left")
                }
                .disabled(store.currentIndex <= 0)

                Button {
                    store.navigateNext()
                } label: {
                    Label("下一张", systemImage: "chevron.right")
                }
                .disabled(store.currentIndex < 0 || store.currentIndex >= store.images.count - 1)
            }
        }
        .sheet(isPresented: $showingComparisonSheet) {
            openDatasetSheet
        }
    }

    private var annotationSidebar: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("图片列表（\(store.images.count)）")
                .font(.caption.weight(.semibold))
                .foregroundStyle(.secondary)

            // SwiftUI List on macOS 14+ uses lazy NSTableView cell virtualization for 10,000+ items
            List(store.images, selection: Binding(
                get: { store.currentIndex >= 0 ? store.currentIndex : nil },
                set: { if let idx = $0 { store.navigate(to: idx) } }
            )) { item in
                Text(item.display_name)
                    .font(.system(size: 12.5))
                    .lineLimit(1)
                    .truncationMode(.middle)
                    .tag(item.index)
            }
            .listStyle(.bordered)
            .frame(minHeight: 160)

            Text("当前图可编辑框（\(store.gtBoxes.count)）")
                .font(.caption.weight(.semibold))
                .foregroundStyle(.secondary)

            List(Array(store.gtBoxes.enumerated()), id: \.offset, selection: $store.selectedBoxIndex) { idx, box in
                HStack {
                    Text("\(idx + 1) · \(box.label)")
                        .font(.system(size: 12.5, weight: .medium))
                    Spacer()
                    if let conf = box.confidence, !conf.isEmpty {
                        Text(conf)
                            .font(.caption2.monospacedDigit())
                            .foregroundStyle(.secondary)
                    }
                }
                .tag(Optional(idx))
            }
            .listStyle(.bordered)

            HStack {
                Button("删除所选框") { store.deleteSelectedBox() }
                    .disabled(store.selectedBoxIndex == nil)
                Button("清空本图") { store.clearAllBoxes() }
                    .disabled(store.gtBoxes.isEmpty)
            }

            Button("保存可编辑标签 (⌘S)") {
                try? store.saveCurrentAnnotations()
            }
            .buttonStyle(.borderedProminent)
            .disabled(!store.boxesDirty)
        }
    }

    private var slicingSidebar: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("切图分类参数")
                .font(.headline)

            LabeledContent("Patch 宽") {
                TextField("", value: $store.patchWidth, format: .number)
                    .frame(width: 84)
            }
            LabeledContent("Patch 高") {
                TextField("", value: $store.patchHeight, format: .number)
                    .frame(width: 84)
            }
            LabeledContent("检视步长") {
                TextField("", value: $store.stride, format: .number)
                    .frame(width: 84)
            }
            LabeledContent("面积阈值(%)") {
                TextField("", value: $store.thresholdPercent, format: .number)
                    .frame(width: 84)
            }

            VStack(alignment: .leading, spacing: 4) {
                Text("掩膜透明度 \(Int(store.maskOpacityPercent))%")
                    .font(.caption)
                Slider(value: $store.maskOpacityPercent, in: 0...100)
            }

            Text("单元进度：\(min(store.currentCellIndex + 1, max(1, store.totalCells))) / \(store.totalCells)")
                .font(.callout.monospacedDigit())

            HStack {
                Button("无缺陷") { store.recordCell(isDefect: false) }
                Button("有缺陷") { store.recordCell(isDefect: true) }
                    .tint(.red)
            }

            HStack {
                Button("清除掩膜") { store.clearMask() }
                Button("并行切分导出") {
                    Task {
                        if let res = try? await store.runParallelSlice() {
                            store.statusMessage = "切分完成 · Normal \(res.normal_paths.count) / Abnormal \(res.abnormal_paths.count)"
                        }
                    }
                }
                .buttonStyle(.borderedProminent)
            }

            List(store.slicedOutputs, id: \.self) { line in
                Text(line).font(.caption)
            }
            .listStyle(.bordered)
        }
    }

    private var openDatasetSheet: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("打开标注与对照数据")
                .font(.headline)

            HStack {
                TextField("图片文件夹、单张图片或标签路径", text: $sourceInput)
                Button("浏览…") {
                    if let p = choosePath() { sourceInput = p }
                }
            }
            HStack {
                TextField("可编辑标签目录或文件（可选，留空自动匹配）", text: $gtInput)
                Button("浏览…") {
                    if let p = choosePath() { gtInput = p }
                }
            }
            HStack {
                TextField("只读对照标签目录或文件（可选，开启检出率统计）", text: $predInput)
                Button("浏览…") {
                    if let p = choosePath() { predInput = p }
                }
            }

            HStack {
                Spacer()
                Button("取消") { showingComparisonSheet = false }
                Button("打开") {
                    let src = sourceInput.trimmingCharacters(in: .whitespacesAndNewlines)
                    let gt = gtInput.trimmingCharacters(in: .whitespacesAndNewlines)
                    let pr = predInput.trimmingCharacters(in: .whitespacesAndNewlines)
                    showingComparisonSheet = false
                    Task {
                        try? await store.openDataset(
                            sourcePath: src,
                            gtSource: gt.isEmpty ? nil : gt,
                            predictionSource: pr.isEmpty ? nil : pr
                        )
                    }
                }
                .buttonStyle(.borderedProminent)
                .disabled(sourceInput.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            }
        }
        .padding(20)
        .frame(width: 540)
    }

    private func choosePath() -> String? {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = true
        return panel.runModal() == .OK ? panel.url?.path : nil
    }
}

struct CatalogSettingsView: View {
    @ObservedObject var store: WorkspaceStore
    @State private var editorText: String = ""
    @State private var errorMsg: String = ""

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("缺陷种类与别名（每行格式：类别名: 别名1, 别名2）")
                .font(.subheadline.weight(.medium))

            TextEditor(text: $editorText)
                .font(.system(.body, design: .monospaced))
                .border(Color.secondary.opacity(0.25))

            if !errorMsg.isEmpty {
                Text(errorMsg)
                    .font(.caption)
                    .foregroundStyle(.red)
            }

            HStack {
                Button("恢复默认四类") {
                    if let cat = try? store.bridge.restoreDefaultCatalog() {
                        store.catalogRecords = cat.records
                        populateFromStore()
                        errorMsg = ""
                    }
                }
                Spacer()
                Button("保存") {
                    saveEditedCatalog()
                }
                .buttonStyle(.borderedProminent)
            }
        }
        .padding(16)
        .onAppear(perform: populateFromStore)
    }

    private func populateFromStore() {
        editorText = store.catalogRecords
            .map { "\($0.name): \($0.aliases.joined(separator: ", "))" }
            .joined(separator: "\n")
    }

    private func saveEditedCatalog() {
        var next: [LabelRecordModel] = []
        for raw in editorText.split(whereSeparator: \.isNewline) {
            let parts = raw.split(separator: ":", maxSplits: 1)
            let name = parts[0].trimmingCharacters(in: .whitespaces)
            let aliases: [String] = parts.count > 1
                ? parts[1].split(whereSeparator: { $0 == "," || $0 == "，" })
                    .map { $0.trimmingCharacters(in: .whitespaces) }
                    .filter { !$0.isEmpty }
                : []
            if !name.isEmpty {
                next.append(LabelRecordModel(name: name, aliases: aliases))
            }
        }
        do {
            let updated = try store.bridge.setCatalog(next)
            store.catalogRecords = updated.records
            errorMsg = ""
        } catch {
            errorMsg = error.localizedDescription
        }
    }
}
