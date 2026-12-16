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
                .frame(minWidth: 940, minHeight: 600)
        }
        .defaultSize(width: 1320, height: 820)
        .windowToolbarStyle(.unified)
        .commands {
            SidebarCommands()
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

    @State private var query = ""
    @State private var inspecting = true
    @State private var opening = false

    private var matches: [DatasetItemModel] {
        query.isEmpty ? store.images : store.images.filter { $0.display_name.localizedStandardContains(query) }
    }

    var body: some View {
        NavigationSplitView {
            VStack(spacing: 0) {
                HStack {
                    Image(systemName: "magnifyingglass").foregroundStyle(.secondary)
                    TextField("搜索图片", text: $query).textFieldStyle(.plain)
                    if !query.isEmpty {
                        Button { query = "" } label: { Image(systemName: "xmark.circle.fill") }
                            .buttonStyle(.plain).help("清除搜索")
                    }
                }
                .padding(7)
                .background(.quaternary, in: RoundedRectangle(cornerRadius: 7))
                .padding(.horizontal, 12).padding(.vertical, 8)
                imageList
                Divider()
                HStack {
                    Text("\(store.images.count) 张图片").foregroundStyle(.secondary)
                    Spacer()
                    Button { showingComparisonSheet = true } label: {
                        Label("打开…", systemImage: "folder.badge.plus")
                    }.buttonStyle(.borderless)
                }.padding(12)
            }
            .navigationSplitViewColumnWidth(min: 180, ideal: 232, max: 350)
        } detail: {
            VStack(spacing: 0) {
                if store.hasComparison && store.mode == .annotation {
                    HStack {
                        Label(store.recallText, systemImage: "chart.bar").lineLimit(1)
                        Spacer()
                        Picker("匹配条件", selection: $store.minCoverage) {
                            Text("有交集").tag(0.0)
                            Text("小框覆盖率 ≥ 50%").tag(0.5)
                        }.fixedSize()
                    }.padding(10).background(.bar)
                }
                if store.images.isEmpty {
                    ContentUnavailableView {
                        Label("打开数据集", systemImage: "photo.on.rectangle.angled")
                    } description: {
                        Text("拖入图片、文件夹或 XML / YOLO 标签\n也可以选择两组标签进行对照")
                    } actions: {
                        Button("选择数据…") { showingComparisonSheet = true }
                            .buttonStyle(.borderedProminent).controlSize(.large)
                    }
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                } else {
                    InteractiveAnnotationCanvas(store: store)
                }
                Divider()
                HStack(spacing: 14) {
                    Text(store.statusMessage).lineLimit(1).truncationMode(.middle).help(store.statusMessage)
                    Spacer()
                    if store.imageWidth > 0 {
                        Text("\(store.imageWidth) × \(store.imageHeight) px").fixedSize()
                        Text("\(store.currentIndex + 1) / \(store.images.count)").fixedSize()
                    }
                }
                .font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                .padding(.horizontal, 14).padding(.vertical, 7).background(.bar)
            }
            .overlay { if opening { ProgressView().padding(18).background(.regularMaterial, in: RoundedRectangle(cornerRadius: 14)) } }
            .dropDestination(for: URL.self) { urls, _ in
                guard !opening, urls.count == 1, let url = urls.first, url.isFileURL else { return false }
                open(url.path)
                return true
            }
            .navigationTitle(store.currentImagePath.isEmpty ? "AnomaSlice" : URL(fileURLWithPath: store.currentImagePath).lastPathComponent)
            .inspector(isPresented: $inspecting) {
                Group {
                    if store.mode == .annotation { annotationInspector }
                    else { slicingSidebar }
                }
                .padding(14)
                .inspectorColumnWidth(min: 245, ideal: 270, max: 360)
            }
        }
        .onChange(of: store.mode) { _, _ in inspecting = true }
        .toolbar {
            ToolbarItemGroup(placement: .navigation) {
                Button { showingComparisonSheet = true } label: { Label("打开数据与对照", systemImage: "folder") }
                Button { store.navigatePrevious() } label: { Label("上一张", systemImage: "chevron.left") }
                    .disabled(store.currentIndex <= 0)
                Button { store.navigateNext() } label: { Label("下一张", systemImage: "chevron.right") }
                    .disabled(store.currentIndex < 0 || store.currentIndex >= store.images.count - 1)
            }
            ToolbarItem(placement: .principal) {
                Picker("模式", selection: $store.mode) {
                    ForEach(MacWorkMode.allCases) { m in Text(m.title).tag(m) }
                }.labelsHidden().pickerStyle(.segmented).frame(width: 176)
            }
            ToolbarItemGroup(placement: .primaryAction) {
                Button { store.fitTrigger = UUID() } label: {
                    Label("适应窗口", systemImage: "arrow.up.left.and.arrow.down.right")
                }.keyboardShortcut("0").disabled(store.images.isEmpty)
                Button { inspecting.toggle() } label: { Label("显示或隐藏检查器", systemImage: "sidebar.right") }
                    .keyboardShortcut("i", modifiers: [.command, .option])
            }
        }
        .sheet(isPresented: $showingComparisonSheet) { openDatasetSheet }
    }

    private func open(_ path: String, gt: String? = nil, prediction: String? = nil) {
        guard !opening else { return }
        opening = true
        Task {
            defer { opening = false }
            do {
                try await store.openDataset(sourcePath: path, gtSource: gt, predictionSource: prediction)
                query = ""
            } catch { store.statusMessage = error.localizedDescription }
        }
    }

    private var imageList: some View {
        ScrollViewReader { proxy in
            List(selection: Binding<Int?>(
                get: { store.currentIndex >= 0 ? store.currentIndex : nil },
                set: { if let idx = $0 { store.navigate(to: idx) } }
            )) {
                Section("数据集") {
                    ForEach(matches) { item in
                        Label(item.display_name, systemImage: "photo")
                            .lineLimit(1).truncationMode(.middle).help(item.display_name)
                            .tag(item.index).id(item.index)
                    }
                }
            }
            .listStyle(.sidebar)
            .onChange(of: store.currentIndex) { _, index in proxy.scrollTo(index) }
        }
    }

    private var annotationInspector: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Label("标注框", systemImage: "rectangle.dashed").font(.headline)
                Text("\(store.gtBoxes.count)").foregroundStyle(.secondary)
                Spacer()
                SettingsLink { Image(systemName: "gearshape") }.buttonStyle(.borderless).help("管理类别与别名")
            }
            List(Array(store.gtBoxes.enumerated()), id: \.offset, selection: $store.selectedBoxIndex) { idx, box in
                HStack {
                    Text("\(idx + 1)").font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                    Text(box.label).lineLimit(1)
                    Spacer()
                    if let conf = box.confidence, !conf.isEmpty {
                        Text(conf).font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                    }
                }.tag(idx)
            }
            .listStyle(.inset)
            .overlay {
                if store.gtBoxes.isEmpty {
                    Text(store.images.isEmpty ? "暂无标注" : "在图片上拖动以添加标注框")
                        .font(.callout).foregroundStyle(.secondary).allowsHitTesting(false)
                }
            }
            HStack {
                Button("删除所选框") { store.deleteSelectedBox() }.disabled(store.selectedBoxIndex == nil)
                Spacer()
                Button("清空本图", role: .destructive) { store.clearAllBoxes() }.disabled(store.gtBoxes.isEmpty)
            }
            Divider()
            Button {
                do { try store.saveCurrentAnnotations() }
                catch { store.statusMessage = error.localizedDescription }
            } label: { Text("保存标签   ⌘S").frame(maxWidth: .infinity) }
            .buttonStyle(.borderedProminent).controlSize(.large).disabled(!store.boxesDirty)
        }
    }

    private var slicingSidebar: some View {
        VStack(alignment: .leading, spacing: 10) {
            Label("切图参数", systemImage: "square.grid.3x3")
                .font(.headline)

            LabeledContent("切片宽度") {
                TextField("", value: $store.patchWidth, format: .number)
                    .frame(width: 84)
            }
            LabeledContent("切片高度") {
                TextField("", value: $store.patchHeight, format: .number)
                    .frame(width: 84)
            }
            LabeledContent("检视步长") {
                TextField("", value: Binding(get: { store.stride }, set: { store.stride = max(1, $0) }), format: .number)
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

            Divider()
            ProgressView(value: Double(min(store.currentCellIndex, store.totalCells)), total: Double(max(1, store.totalCells)))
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
                        do {
                            let res = try await store.runParallelSlice()
                            store.statusMessage = "切分完成 · Normal \(res.normal_paths.count) / Abnormal \(res.abnormal_paths.count)"
                        } catch { store.statusMessage = error.localizedDescription }
                    }
                }
                .buttonStyle(.borderedProminent)
            }
            .disabled(store.images.isEmpty)

            Divider()
            Text("导出结果").font(.headline)
            List(store.slicedOutputs, id: \.self) { line in
                Text(line).font(.caption)
            }
            .listStyle(.inset)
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
                Button("取消") { showingComparisonSheet = false }.keyboardShortcut(.cancelAction)
                Button("打开") {
                    let src = sourceInput.trimmingCharacters(in: .whitespacesAndNewlines)
                    let gt = gtInput.trimmingCharacters(in: .whitespacesAndNewlines)
                    let pr = predInput.trimmingCharacters(in: .whitespacesAndNewlines)
                    showingComparisonSheet = false
                    open(src, gt: gt.isEmpty ? nil : gt, prediction: pr.isEmpty ? nil : pr)
                }
                .keyboardShortcut(.defaultAction)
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
