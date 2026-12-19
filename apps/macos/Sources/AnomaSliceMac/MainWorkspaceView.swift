import AppKit
import SwiftUI

/// One set of rails for the sidebar, canvas and inspector. Keep the native
/// split view and inspector responsible for resizing, safe areas and vibrancy.
private struct Rail<Content: View>: View {
    enum Edge { case header, footer }
    let edge: Edge
    @ViewBuilder var content: () -> Content

    init(_ edge: Edge, @ViewBuilder content: @escaping () -> Content) {
        self.edge = edge
        self.content = content
    }

    var body: some View {
        HStack(spacing: 10, content: content)
            .padding(.horizontal, 14)
            .frame(maxWidth: .infinity, alignment: .leading)
            .frame(height: 52)
            .overlay(alignment: edge == .header ? .bottom : .top) { Divider() }
    }
}

struct MainWorkspaceView: View {
    @ObservedObject var store: WorkspaceStore
    @State private var query = ""
    @State private var inspecting = true
    @State private var confirmingClear = false
    @State private var slicing = false
    @State private var cleanupSummaryMessage: String?

    private var matches: [DatasetItemModel] {
        query.isEmpty ? store.images : store.images.filter { $0.display_name.localizedStandardContains(query) }
    }

    var body: some View {
        NavigationSplitView {
            datasetSidebar
                .navigationSplitViewColumnWidth(min: 180, ideal: 228, max: 350)
        } detail: {
            workspace
                .frame(minWidth: 325)
                .navigationTitle("AnomaSlice")
                .inspector(isPresented: $inspecting) {
                    inspector
                        .inspectorColumnWidth(min: 252, ideal: 280, max: 360)
                }
        }
        .disabled(store.openingDataset)
        .onChange(of: store.mode) { _, _ in inspecting = true }
        .toolbar { workspaceToolbar }
        .sheet(isPresented: $store.showingDatasetSheet) {
            DatasetSheet { path, gt, prediction in open(path, gt: gt, prediction: prediction) }
        }
        .sheet(isPresented: $store.showingCatalogSheet) { CatalogEditor(store: store) }
        .onReceive(NotificationCenter.default.publisher(for: NSWindow.willCloseNotification)) { note in
            if let window = note.object as? NSWindow, !(window is NSPanel), window.title == "AnomaSlice" {
                _ = store.flushPendingAnnotationsOnClose()
            }
        }
        .alert("清理当前数据集的空标签？", isPresented: $store.confirmingCleanupEmptyLabels) {
            Button("取消", role: .cancel) {}
            Button("开始清理", role: .destructive) { runCleanupEmptyLabels() }
        } message: {
            Text("将扫描当前数据集中的全部可编辑 XML / YOLO TXT 标签，并删除没有缺陷框的文件（不影响只读对照标签和图片）。")
        }
        .alert("清理空标签", isPresented: Binding(
            get: { cleanupSummaryMessage != nil },
            set: { if !$0 { cleanupSummaryMessage = nil } }
        )) {
            Button("确定", role: .cancel) { cleanupSummaryMessage = nil }
        } message: {
            Text(cleanupSummaryMessage ?? "")
        }
    }

    @ToolbarContentBuilder
    private var workspaceToolbar: some ToolbarContent {
        if !store.images.isEmpty {
            ToolbarItem(placement: .navigation) {
                Button { store.showingDatasetSheet = true } label: {
                    Label("切换数据集…", systemImage: "folder")
                }.help("切换数据集… (⌘I)")
            }
        }
        ToolbarItem(placement: .principal) {
            Picker("模式", selection: $store.mode) {
                ForEach(MacWorkMode.allCases) { mode in Text(mode.title).tag(mode) }
            }
            .labelsHidden().pickerStyle(.segmented).frame(width: 184)
        }
        ToolbarItemGroup(placement: .primaryAction) {
            SettingsLink { Label("设置", systemImage: "gearshape") }.help("设置 (⌘,)")
            Button { inspecting.toggle() } label: {
                Label("显示或隐藏检查器", systemImage: "sidebar.right")
            }.keyboardShortcut("i", modifiers: [.command, .option])
        }
    }

    private var datasetSidebar: some View {
        VStack(spacing: 0) {
            Rail(.header) {
                HStack(spacing: 6) {
                    Image(systemName: "magnifyingglass").foregroundStyle(.secondary)
                    TextField("搜索图片", text: $query)
                        .textFieldStyle(.plain)
                        .disabled(store.images.isEmpty)
                    if !query.isEmpty {
                        Button { query = "" } label: { Image(systemName: "xmark.circle.fill") }
                            .buttonStyle(.plain).help("清除搜索").accessibilityLabel("清除搜索")
                    }
                }
                .padding(.horizontal, 9).frame(height: 30)
                .background(.quaternary, in: RoundedRectangle(cornerRadius: 9))
            }
            ScrollViewReader { proxy in
                List(selection: Binding<Int?>(
                    get: { store.currentIndex >= 0 ? store.currentIndex : nil },
                    set: { if let index = $0 { store.navigate(to: index) } }
                )) {
                    ForEach(matches) { item in
                        Label(item.display_name, systemImage: "photo")
                            .lineLimit(1).truncationMode(.middle).help(item.display_name)
                            .tag(item.index).id(item.index)
                    }
                }
                .listStyle(.sidebar)
                .scrollContentBackground(.hidden)
                .overlay {
                    if store.images.isEmpty || (!query.isEmpty && matches.isEmpty) {
                        Text(query.isEmpty ? "暂无图片" : "没有匹配的图片")
                            .foregroundStyle(.secondary).allowsHitTesting(false)
                    }
                }
                .onChange(of: store.currentIndex) { _, index in proxy.scrollTo(index) }
            }
            Rail(.footer) {
                Label("数据集", systemImage: "photo.stack").lineLimit(1)
                Spacer()
                Text("\(store.images.count) 张").monospacedDigit()
            }
            .font(.callout).foregroundStyle(.secondary)
        }
    }

    private var workspace: some View {
        VStack(spacing: 0) {
            Rail(.header) {
                HStack(spacing: 4) {
                    Button { store.navigatePrevious() } label: { Label("上一张", systemImage: "chevron.left") }
                        .disabled(store.currentIndex <= 0).help("上一张 (A)")
                    Button { store.navigateNext() } label: { Label("下一张", systemImage: "chevron.right") }
                        .disabled(store.currentIndex < 0 || store.currentIndex >= store.images.count - 1)
                        .help("下一张 (D)")
                }.labelStyle(.iconOnly).buttonStyle(.borderless)
                Text(store.images.isEmpty ? "预览" : URL(fileURLWithPath: store.currentImagePath).lastPathComponent)
                    .lineLimit(1).truncationMode(.middle).help(store.currentImagePath)
                Spacer(minLength: 0)
                Button { store.fitTrigger = UUID() } label: {
                    Label("适应窗口", systemImage: "arrow.up.left.and.arrow.down.right")
                }
                .keyboardShortcut("0").disabled(store.images.isEmpty).help("适应窗口 (⌘0)")
            }
            if store.hasComparison && store.mode == .annotation {
                VStack(alignment: .leading, spacing: 6) {
                    Label(store.recallText, systemImage: "chart.bar")
                        .font(.callout.monospacedDigit()).lineLimit(2).help(store.recallText)
                    Picker("匹配条件", selection: $store.minCoverage) {
                        Text("有交集").tag(0.0)
                        Text("小框覆盖率 ≥ 50%").tag(0.5)
                    }.fixedSize()
                }
                .padding(.horizontal, 14).padding(.vertical, 8)
                .frame(maxWidth: .infinity, alignment: .leading).background(.bar)
            }
            Group {
                if store.images.isEmpty {
                    VStack(spacing: 12) {
                        Image(systemName: "photo.stack")
                            .font(.system(size: 44)).foregroundStyle(.secondary).accessibilityHidden(true)
                        Text("开始工作").font(.title2.weight(.semibold))
                        Text("拖入图片、文件夹或 XML / YOLO 标签\n也可以在打开时添加只读对照标签")
                            .multilineTextAlignment(.center).foregroundStyle(.secondary)
                        Button { store.showingDatasetSheet = true } label: {
                            Label("打开数据集…", systemImage: "folder")
                        }
                        .workspacePrimary().controlSize(.large).padding(.top, 6).help("打开数据集… (⌘I)")
                    }
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                    .background(Color(nsColor: .windowBackgroundColor))
                } else {
                    InteractiveAnnotationCanvas(store: store)
                }
            }
            .overlay {
                if store.openingDataset {
                    ProgressView("正在打开…").padding(18)
                        .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 14))
                }
            }
            .dropDestination(for: URL.self) { urls, _ in
                guard !store.openingDataset, !store.cleaningEmptyLabels, urls.count == 1, let url = urls.first, url.isFileURL else { return false }
                open(url.path)
                return true
            }
            Rail(.footer) {
                Text(store.statusMessage).lineLimit(1).truncationMode(.middle).help(store.statusMessage)
                Spacer(minLength: 0)
                if store.imageWidth > 0 && !store.images.isEmpty {
                    Text("\(store.imageWidth) × \(store.imageHeight) px").fixedSize()
                    Text("\(store.currentIndex + 1) / \(store.images.count)").fixedSize()
                }
            }.font(.caption.monospacedDigit()).foregroundStyle(.secondary)
        }
    }

    private func open(_ path: String, gt: String? = nil, prediction: String? = nil) {
        guard !store.openingDataset, !store.cleaningEmptyLabels else { return }
        store.openingDataset = true
        Task {
            defer { store.openingDataset = false }
            do {
                try await store.openDataset(sourcePath: path, gtSource: gt, predictionSource: prediction)
                query = ""
            } catch { store.statusMessage = error.localizedDescription }
        }
    }

    private var inspector: some View {
        VStack(spacing: 0) {
            Rail(.header) {
                if store.mode == .annotation {
                    Label("标注框", systemImage: "rectangle.dashed").font(.headline)
                    Text("\(store.gtBoxes.count)").foregroundStyle(.secondary).monospacedDigit()
                    Spacer(minLength: 0)
                    Button("类别与别名") { store.showingCatalogSheet = true }
                        .buttonStyle(.link).help("管理缺陷种类与别名")
                } else {
                    Label("切图参数", systemImage: "square.grid.3x3").font(.headline)
                }
            }
            HStack(spacing: 10) {
                Button { store.undo() } label: {
                    Label("撤销", systemImage: "arrow.uturn.backward").frame(maxWidth: .infinity)
                }.disabled(!store.canUndo).help("撤销上一步 (⌘Z)")
                Button { store.redo() } label: {
                    Label("重做", systemImage: "arrow.uturn.forward").frame(maxWidth: .infinity)
                }.disabled(!store.canRedo).help("恢复刚撤销的操作 (⇧⌘Z)")
            }
            .labelStyle(.titleAndIcon)
            .workspaceSecondary()
            .padding(.horizontal, 14).padding(.vertical, 10)
            if store.mode == .annotation { annotationList }
            else { slicingControls }
            HStack {
                if store.mode == .annotation {
                    Button("删除所选框") { store.deleteSelectedBox() }
                        .disabled(store.selectedBoxIndex == nil).help("删除选中标注框 (Delete)")
                }
                Spacer(minLength: 0)
                if store.mode == .annotation {
                    Text("连按两次 C 清空本图")
                        .font(.caption).foregroundStyle(.secondary)
                        .help("500 毫秒内连按两次 C 清空本图标注，可按 ⌘Z 撤销")
                } else {
                    clearMaskButton
                }
            }
            .padding(.horizontal, 14).padding(.vertical, 10)
            Rail(.footer) {
                if store.mode == .annotation {
                    Button { store.saveEdits() } label: {
                        Label("保存标签", systemImage: "square.and.arrow.down").frame(maxWidth: .infinity)
                    }
                    .workspacePrimary().help("保存标签 (⌘S)").disabled(!store.canSaveAnnotations || store.cleaningEmptyLabels)
                } else {
                    Button { exportSlices() } label: {
                        Label(slicing ? "正在导出…" : "并行切分导出", systemImage: "square.and.arrow.up")
                            .frame(maxWidth: .infinity)
                    }
                    .workspacePrimary().disabled(store.images.isEmpty || slicing)
                }
            }
        }
    }

    private var clearMaskButton: some View {
        Button(role: .destructive) { confirmingClear = true } label: {
            Label("清空本图掩膜…", systemImage: "trash")
        }
        .buttonStyle(.borderless)
        .tint(.red)
        .disabled(!store.canClearMask)
        .alert("清空本图掩膜？", isPresented: $confirmingClear) {
            Button("取消", role: .cancel) {}
            Button("清空本图掩膜", role: .destructive) { store.clearMask() }
        } message: {
            Text("将移除本图的掩膜，不影响标注框或已导出的切片。可以撤销。")
        }
    }

    private var annotationList: some View {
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
        .scrollContentBackground(.hidden)
        .overlay {
            if store.gtBoxes.isEmpty {
                Text(store.images.isEmpty ? "暂无标注" : "在图片上拖动以添加标注框")
                    .font(.callout).foregroundStyle(.secondary).allowsHitTesting(false)
            }
        }
    }

    private var slicingControls: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 12) {
                LabeledContent("切片宽度") {
                    TextField("切片宽度", value: $store.patchWidth, format: .number).labelsHidden().frame(width: 84)
                }
                LabeledContent("切片高度") {
                    TextField("切片高度", value: $store.patchHeight, format: .number).labelsHidden().frame(width: 84)
                }
                LabeledContent("检视步长") {
                    TextField("检视步长", value: Binding(get: { store.stride }, set: { store.stride = max(1, $0) }), format: .number)
                        .labelsHidden().frame(width: 84)
                }
                LabeledContent("面积阈值 (%)") {
                    TextField("面积阈值", value: $store.thresholdPercent, format: .number).labelsHidden().frame(width: 84)
                }
                Text("掩膜透明度 \(Int(store.maskOpacityPercent))%").font(.callout)
                Slider(value: $store.maskOpacityPercent, in: 0...100).accessibilityLabel("掩膜透明度")
                Divider()
                ProgressView(value: Double(min(store.currentCellIndex, store.totalCells)), total: Double(max(1, store.totalCells)))
                Text("单元进度：\(min(store.currentCellIndex + 1, store.totalCells)) / \(store.totalCells)")
                    .font(.callout.monospacedDigit())
                HStack {
                    Button("无缺陷") { store.recordCell(isDefect: false) }
                    Button("有缺陷") { store.recordCell(isDefect: true) }.tint(.red)
                }
                .disabled(store.currentCellIndex >= store.totalCells)
                Divider()
                Text("切图导出结果").font(.headline)
                LazyVStack(alignment: .leading) {
                    ForEach(store.slicedOutputs, id: \.self) { name in
                        Text(name).font(.caption).textSelection(.enabled)
                    }
                }
            }.padding(.horizontal, 14)
        }
    }

    private func exportSlices() {
        slicing = true
        Task {
            defer { slicing = false }
            do {
                let result = try await store.runParallelSlice()
                store.statusMessage = "切分完成 · Normal \(result.normal_paths.count) / Abnormal \(result.abnormal_paths.count)"
            } catch { store.statusMessage = error.localizedDescription }
        }
    }

    private func runCleanupEmptyLabels() {
        guard !store.images.isEmpty, !store.openingDataset, !store.cleaningEmptyLabels else { return }
        store.cleaningEmptyLabels = true
        store.statusMessage = "正在扫描并清理空标签…"
        Task {
            defer { store.cleaningEmptyLabels = false }
            do {
                let res = try await store.cleanupEmptyLabels()
                var details = res.deleted > 0
                    ? "已删除 \(res.deleted) 个无缺陷框的标签文件（共检查 \(res.scanned) 个标签文件）。"
                    : "未发现无缺陷框的标签文件（共检查 \(res.scanned) 个标签文件）。"
                if !res.errors.isEmpty {
                    let sample = res.errors.prefix(5).joined(separator: "\n")
                    details += "\n\n有 \(res.errors.count) 个文件无法处理：\n\(sample)"
                }
                cleanupSummaryMessage = details
            } catch {
                cleanupSummaryMessage = "清理空标签失败：\(error.localizedDescription)"
            }
        }
    }
}
