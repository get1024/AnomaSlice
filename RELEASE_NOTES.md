## v1.11.0 — 支持 YOLO TXT 标签格式

- 新增 YOLO `.txt` 标签读写支持，兼容标准 5 列格式（`class_id cx cy w h`）、含置信度的 6 列格式（`class_id cx cy w h confidence`）以及表示无缺陷的空文件。
- 支持直接打开标准 YOLO 数据集目录（`images/` 与 `labels/`，含 `train` / `val` / `test` 子目录）、图片旁或 `labels/` / `txt/` 子目录中的 `.txt` 文件，也可在可编辑标签和只读对照标签中自由混用 XML 与 TXT。
- 类别编号自动优先从邻近的 `classes.txt` 或 `dataset.yaml` / `data.yaml` 解析，缺失时按“缺陷种类与别名”列表的 0-based 顺序映射（默认 `0 掉漆、1 划痕、2 污渍、3 其他`）；编辑保存时无损保留未改动行、置信度、换行符与并发修改保护。
- 检出率统计、标注图与缺陷裁剪图导出、工程保存/恢复均完整支持 TXT 标签。

| 电脑 | 下载文件 |
| --- | --- |
| Windows x64 | `AnomaSlice.exe` |
| Mac · Apple 芯片（M 系列） | `AnomaSlice-macOS-arm64.zip` |
| Mac · Intel 处理器 | `AnomaSlice-macOS-x86_64.zip` |

Windows 下载后双击 EXE。Mac 需要 macOS 14 或更新版本，解压 ZIP 后将 `AnomaSlice.app` 拖入「应用程序」。两个平台均无需安装 Python。

Mac 版使用 ⌘S 保存、⌘Z 撤销，支持用笔记本的 Delete 键删除选中的框。若首次打开时系统提示无法验证开发者，应用尚未经 Apple 公证，请参阅 [Apple 的打开说明](https://support.apple.com/zh-cn/102445)。
