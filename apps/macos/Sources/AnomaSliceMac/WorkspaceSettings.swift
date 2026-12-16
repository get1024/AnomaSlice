import SwiftUI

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
    @Published private(set) var message = "仅在你点击检查时连接 GitHub，不会自动安装。"

    func check() {
        guard !checking else { return }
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
            }.disabled(updates.checking)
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
                        .workspacePrimary().disabled(updates.checking)
                    if updates.checking { ProgressView().controlSize(.small) }
                    Spacer()
                    Link(updates.result?.updateAvailable == true ? "查看新版本 ↗" : "GitHub 发布页 ↗",
                         destination: updates.result?.releaseURL ?? ReleaseUpdateService.releasesURL)
                }
                Text(updates.message).foregroundStyle(.secondary).font(.callout)
                    .textSelection(.enabled).fixedSize(horizontal: false, vertical: true)
            }
        }
        .formStyle(.grouped)
        .frame(width: 480, height: 444)
        .navigationTitle("设置")
    }
}
