import AppKit
import SwiftUI

final class AnomaAppDelegate: NSObject, NSApplicationDelegate {
    var onShouldTerminate: (@MainActor () -> NSApplication.TerminateReply)?

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        guard let handler = onShouldTerminate else { return .terminateNow }
        return MainActor.assumeIsolated { handler() }
    }
}

@main
struct AnomaSliceMacApp: App {
    @NSApplicationDelegateAdaptor(AnomaAppDelegate.self) private var appDelegate
    @StateObject private var store = WorkspaceStore()

    init() {
        if CommandLine.arguments.contains("--update-incomplete") {
            DispatchQueue.main.async {
                let alert = NSAlert()
                alert.messageText = "更新未完成"
                alert.informativeText = "安装已取消或未成功。可在设置中重新检查更新。"
                alert.runModal()
            }
        }
        if CommandLine.arguments.contains("--smoke-test") {
            do {
                let bridge = try AnomaEngineBridge()
                #if arch(arm64)
                let arch = "arm64"
                #else
                let arch = "x86_64"
                #endif
                let name = "AnomaSlice-macOS-\(arch).pkg"
                let payload = Data("""
                    {"tag_name":"v99.0.0","draft":false,"prerelease":false,"assets":[
                        {"name":"\(name)","state":"uploaded","size":3,"digest":"sha256:\(String(repeating: "a", count: 64))",
                         "browser_download_url":"https://github.com/get1024/AnomaSlice/releases/download/v99.0.0/\(name)"}
                    ]}
                    """.utf8)
                let release = try ReleaseUpdateService.interpret(payload, currentVersion: ReleaseUpdateService.currentVersion)
                guard try bridge.selectUpdate(release).asset_name == name else { exit(1) }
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
                .onAppear {
                    appDelegate.onShouldTerminate = {
                        guard let err = store.flushPendingAnnotationsOnClose() else {
                            return .terminateNow
                        }
                        let alert = NSAlert()
                        alert.messageText = "退出前保存标签失败"
                        alert.informativeText = "\(err.localizedDescription)\n\n是否放弃未保存的标签修改并退出？"
                        alert.addButton(withTitle: "取消")
                        alert.addButton(withTitle: "仍要退出")
                        return alert.runModal() == .alertSecondButtonReturn ? .terminateNow : .terminateCancel
                    }
                }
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
                    .disabled(!store.canSaveAnnotations || store.openingDataset || store.cleaningEmptyLabels)
                Button("清理空标签…") { store.confirmingCleanupEmptyLabels = true }
                    .disabled(store.images.isEmpty || store.openingDataset || store.cleaningEmptyLabels)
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
            store.activeExports += 1
            Task.detached(priority: .userInitiated) {
                if let res = try? engine.exportVisuals(mode: "all_images", layers: layers, directory: url.path, currentIndex: idx, currentGt: boxes) {
                    await MainActor.run {
                        store.statusMessage = "已并行导出 \(res.written) 个 PNG 文件到 \(url.lastPathComponent)"
                    }
                }
                await MainActor.run { store.activeExports -= 1 }
            }
        }
    }
}
