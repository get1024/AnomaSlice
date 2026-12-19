import SwiftUI
import AppKit

enum WorkspaceAppearance: String {
    case system, light, dark

    var scheme: ColorScheme? {
        switch self {
        case .system: return nil
        case .light: return .light
        case .dark: return .dark
        }
    }
}

/// Let SwiftUI draw the system glass, never an approximation over image pixels.
private struct WorkspaceButtonStyle: ViewModifier {
    let primary: Bool
    @Environment(\.accessibilityReduceTransparency) private var reduceTransparency

    @ViewBuilder func body(content: Content) -> some View {
        #if compiler(>=6.2)
        if #available(macOS 26.0, *), !reduceTransparency {
            if primary { content.buttonStyle(.glassProminent) }
            else { content.buttonStyle(.glass) }
        } else {
            fallback(content)
        }
        #else
        fallback(content)
        #endif
    }

    @ViewBuilder private func fallback(_ content: Content) -> some View {
        if primary { content.buttonStyle(.borderedProminent) }
        else { content.buttonStyle(.bordered) }
    }
}

extension View {
    func workspacePrimary() -> some View { modifier(WorkspaceButtonStyle(primary: true)) }
    func workspaceSecondary() -> some View { modifier(WorkspaceButtonStyle(primary: false)) }
}

@MainActor
final class UpdateStatus: ObservableObject {
    @Published private(set) var checking = false
    @Published private(set) var result: ReleaseUpdateResult?
    @Published private(set) var message = "仅在点击检查时连接 GitHub，确认后才会安装。"
    @Published private(set) var progress: Double?
    private var download: Task<Void, Never>?

    func cancel() { download?.cancel() }

    func update(_ store: WorkspaceStore) {
        guard let release = result, release.updateAvailable, !checking, download == nil else { return }
        progress = 0
        message = "正在下载并校验安装包…"
        download = Task {
            defer { progress = nil; download = nil }
            do {
                let asset = try store.bridge.selectUpdate(release)
                let file = try await ReleaseUpdateService.download(asset) { self.progress = $0 }
                var launched = false
                defer {
                    if !launched { try? FileManager.default.removeItem(at: file.deletingLastPathComponent()) }
                }
                try Task.checkCancellation()
                guard !store.openingDataset, !store.cleaningEmptyLabels, store.activeExports == 0, !store.showingCatalogSheet,
                      !store.showingDatasetSheet, !store.editingLabel else {
                    message = "请先完成当前编辑、数据加载或导出，再更新。"
                    return
                }
                let alert = NSAlert()
                alert.messageText = "安装 AnomaSlice \(release.latestVersion)？"
                var details = "校验已通过。应用将退出，请在系统安装器中完成安装。关闭安装器后应用将重新打开。"
                if store.canSaveAnnotations {
                    details += "\n退出前将保存本图标注。若已清空本图，保存会删除对应标签文件。"
                }
                if store.hasEditedMasks {
                    details += "\n未保存的切图掩膜将丢失。若还需要这些掩膜，请先取消并完成切图。"
                }
                alert.informativeText = details
                alert.addButton(withTitle: "取消")
                alert.addButton(withTitle: store.canSaveAnnotations ? "保存并安装" : "退出并安装")
                guard alert.runModal() == .alertSecondButtonReturn else {
                    message = "已取消安装。"
                    return
                }
                try Task.checkCancellation()
                if store.canSaveAnnotations { _ = try store.saveCurrentAnnotations() }
                try ReleaseUpdateService.launchInstaller(file, asset: asset, version: release.latestVersion)
                launched = true
                NSApp.terminate(nil)
            } catch {
                message = Task.isCancelled ? "已取消下载。" : "更新未完成：\(error.localizedDescription)"
            }
        }
    }

    func check() {
        guard !checking, download == nil else { return }
        checking = true
        message = "正在检查更新…"
        result = nil
        Task {
            defer { checking = false }
            do {
                let release = try await ReleaseUpdateService.check()
                result = release
                message = release.updateAvailable
                    ? "发现新版本 \(release.latestVersion)"
                    : "已是最新版本。"
            } catch { message = error.localizedDescription }
        }
    }
}

struct UpdateCommands: Commands {
    @ObservedObject var updates: UpdateStatus
    @Environment(\.openSettings) private var openSettings

    var body: some Commands {
        CommandGroup(after: .appInfo) {
            Button("检查更新…") {
                openSettings()
                updates.check()
            }.disabled(updates.checking || updates.progress != nil)
        }
    }
}

struct WorkspaceSettings: View {
    @ObservedObject var store: WorkspaceStore
    @ObservedObject var updates: UpdateStatus
    @Binding var appearance: WorkspaceAppearance

    var body: some View {
        Form {
            Section("通用") {
                Picker("外观", selection: $appearance) {
                    Text("跟随系统").tag(WorkspaceAppearance.system)
                    Text("浅色").tag(WorkspaceAppearance.light)
                    Text("深色").tag(WorkspaceAppearance.dark)
                }.pickerStyle(.segmented)
            }
            Section("标注") {
                Toggle("显示标注编号", isOn: $store.showBoxNumbers)
                Toggle("显示对照标签文字", isOn: $store.showPredictionText)
                Text("只改变画布显示，不修改标签和导出内容。")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Section("关于与更新") {
                LabeledContent("AnomaSlice") { Text("当前版本 \(ReleaseUpdateService.currentVersion)") }
                HStack {
                    Button("检查更新") { updates.check() }
                        .workspacePrimary().disabled(updates.checking || updates.progress != nil)
                    if updates.checking { ProgressView().controlSize(.small) }
                    Spacer()
                    Link(updates.result?.updateAvailable == true ? "查看新版本 ↗" : "GitHub 发布页 ↗",
                         destination: updates.result?.releaseURL ?? ReleaseUpdateService.releasesURL)
                }
                if let value = updates.progress {
                    HStack {
                        ProgressView(value: value)
                        Text(value, format: .percent.precision(.fractionLength(0))).monospacedDigit()
                        Button("取消下载") { updates.cancel() }
                    }
                } else if updates.result?.updateAvailable == true {
                    Button("下载并更新…") { updates.update(store) }.workspacePrimary()
                }
                Text(updates.message).foregroundStyle(.secondary).font(.callout)
                    .textSelection(.enabled).fixedSize(horizontal: false, vertical: true)
            }
            if let release = updates.result, release.updateAvailable, !release.notes.isEmpty {
                Section("更新说明") {
                    Text(verbatim: release.notes).font(.callout).textSelection(.enabled)
                }
            }
        }
        .onDisappear { updates.cancel() }
        .formStyle(.grouped)
        .frame(width: 480, height: 510)
        .navigationTitle("设置")
    }
}
