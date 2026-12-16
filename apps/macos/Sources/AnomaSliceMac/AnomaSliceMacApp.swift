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

    @StateObject private var updates = UpdateStatus()
    @AppStorage("appearance") private var appearance = WorkspaceAppearance.system

    var body: some Scene {
        WindowGroup("AnomaSlice") {
            MainWorkspaceView(store: store)
                .frame(minWidth: 940, minHeight: 600)
                .preferredColorScheme(appearance.scheme)
        }
        .defaultSize(width: 1320, height: 820)
        .windowToolbarStyle(.unified)
        .commands {
            SidebarCommands()
            UpdateCommands(updates: updates)
            CommandGroup(replacing: .newItem) {
                Button("打开数据集…") { store.showingDatasetSheet = true }
                    .keyboardShortcut("i")
                    .disabled(store.openingDataset || store.showingCatalogSheet)
                Button("保存可编辑标签") { store.saveEdits() }
                    .keyboardShortcut("s")
                    .disabled(!store.boxesDirty || store.openingDataset)
                Divider()
                Button("导出图片或缺陷裁剪图…") { promptExportVisuals() }
                    .disabled(store.images.isEmpty || store.openingDataset)
            }
            CommandGroup(replacing: .undoRedo) {
                Button("撤销") { store.undo() }
                    .keyboardShortcut("z")
                    .disabled(!store.canUndo || store.openingDataset)
                Button("重做") { store.redo() }
                    .keyboardShortcut("z", modifiers: [.command, .shift])
                    .disabled(!store.canRedo || store.openingDataset)
                Divider()
                Button("缺陷种类与别名…") { store.showingCatalogSheet = true }
                    .disabled(store.openingDataset || store.showingDatasetSheet)
            }
        }
        Settings {
            WorkspaceSettings(store: store, updates: updates, appearance: $appearance)
                .preferredColorScheme(appearance.scheme)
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
