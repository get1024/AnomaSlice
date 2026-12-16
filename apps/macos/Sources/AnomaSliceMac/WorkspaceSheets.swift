import AppKit
import SwiftUI

struct DatasetSheet: View {
    var open: (String, String?, String?) -> Void
    @Environment(\.dismiss) private var dismiss
    @State private var source = ""
    @State private var gt = ""
    @State private var prediction = ""

    var body: some View {
        VStack(alignment: .leading, spacing: 18) {
            Label("打开数据集", systemImage: "folder").font(.title2.weight(.semibold))
            pathField("数据源", "图片文件夹、单张图片或 XML / YOLO 标签", $source)
            pathField("可编辑标签", "可选，留空自动匹配", $gt)
            pathField("只读对照标签", "可选，用于对照与检出率统计", $prediction)
            HStack {
                Spacer()
                Button("取消") { dismiss() }.keyboardShortcut(.cancelAction)
                Button("打开") {
                    guard let path = trimmed(source) else { return }
                    dismiss()
                    open(path, trimmed(gt), trimmed(prediction))
                }
                .keyboardShortcut(.defaultAction).workspacePrimary()
                .disabled(trimmed(source) == nil)
            }
        }.padding(24).frame(width: 550)
    }

    private func trimmed(_ text: String) -> String? {
        let value = text.trimmingCharacters(in: .whitespacesAndNewlines)
        return value.isEmpty ? nil : value
    }

    private func pathField(_ title: String, _ prompt: String, _ value: Binding<String>) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(title).font(.headline)
            HStack {
                TextField(prompt, text: value).accessibilityLabel(title)
                Button("浏览…") {
                    let panel = NSOpenPanel()
                    panel.title = title
                    panel.canChooseDirectories = true
                    panel.canChooseFiles = true
                    if panel.runModal() == .OK, let url = panel.url { value.wrappedValue = url.path }
                }.accessibilityLabel("浏览\(title)")
            }
        }
    }
}

struct CatalogEditor: View {
    struct Entry: Identifiable {
        let id = UUID()
        var name: String
        var aliases: String

        init(_ record: LabelRecordModel? = nil) {
            name = record?.name ?? ""
            aliases = record?.aliases.joined(separator: ", ") ?? ""
        }

        var record: LabelRecordModel {
            LabelRecordModel(name: name.trimmingCharacters(in: .whitespaces),
                             aliases: aliases.split(whereSeparator: { $0 == "," || $0 == "，" })
                                .map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty })
        }
    }

    @ObservedObject var store: WorkspaceStore
    @Environment(\.dismiss) private var dismiss
    @State private var rows: [Entry] = []
    @State private var errorMessage = ""

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Label("缺陷种类与别名", systemImage: "tag").font(.title2.weight(.semibold))
            Text("多个别名用逗号分隔。输入别名即可确认标注，数字别名不是 YOLO 类别编号。")
                .foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            HStack {
                Text("类别名称").frame(width: 150, alignment: .leading)
                Text("别名")
            }.font(.headline)
            ScrollViewReader { proxy in
                ScrollView {
                    VStack(spacing: 10) {
                        ForEach($rows) { $row in
                            HStack {
                                TextField("类别名称", text: $row.name).frame(width: 150)
                                TextField("例如：1, drop_paint", text: $row.aliases).accessibilityLabel("别名")
                                Button {
                                    rows.removeAll { $0.id == row.id }
                                } label: { Image(systemName: "minus.circle") }
                                .buttonStyle(.borderless).help("移除此类别").accessibilityLabel("移除\(row.name)")
                            }.id(row.id)
                        }
                    }.padding(.vertical, 4)
                }
                HStack {
                    Button {
                        let entry = Entry()
                        rows.append(entry)
                        DispatchQueue.main.async { proxy.scrollTo(entry.id) }
                    } label: { Label("添加类别", systemImage: "plus") }
                    Spacer()
                    Button("恢复默认四类") { load(previewDefaults: true) }
                }
            }
            if !errorMessage.isEmpty {
                Text(errorMessage).font(.callout).foregroundStyle(.red)
            }
            Divider()
            HStack {
                Spacer()
                Button("取消") { dismiss() }.keyboardShortcut(.cancelAction)
                Button("保存") {
                    do {
                        store.catalogRecords = try store.bridge.setCatalog(rows.map(\.record)).records
                        dismiss()
                    } catch { errorMessage = error.localizedDescription }
                }.keyboardShortcut(.defaultAction).workspacePrimary()
            }
        }
        .padding(24).frame(width: 550, height: 424)
        .onAppear { load(previewDefaults: false) }
    }

    private func load(previewDefaults: Bool) {
        do {
            rows = try store.bridge.getCatalog(previewDefaults: previewDefaults).records.map { Entry($0) }
            errorMessage = ""
        } catch { errorMessage = error.localizedDescription }
    }
}
