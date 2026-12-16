## v1.12.0 — 一键清除当前图标签与空标签自动删文件

- 新增左侧 **清除当前图标签** 按钮，可一键清空当前图片的全部可编辑框（不影响只读对照标签及其他图片），并支持 **Ctrl+Z**（Mac 为 **⌘Z**）随时撤回。
- 当当前图片剩余 0 个可编辑框时，保存（**Ctrl+S**）或切图自动保存（**A / D** / 下拉切图）将自动删除对应的 `.xml` 或 `.txt` 标签文件，不再生成或保留 `Count=0` / 空文件。
- 删除标签文件同样具备文件锁与并发修改保护；删除后仍可通过撤销并再次保存无损恢复原文件内容与元数据。

| 电脑 | 下载文件 |
| --- | --- |
| Windows x64 | `AnomaSlice.exe` |
| Mac · Apple 芯片（M 系列） | `AnomaSlice-macOS-arm64.zip` |
| Mac · Intel 处理器 | `AnomaSlice-macOS-x86_64.zip` |

Windows 下载后双击 EXE。Mac 需要 macOS 14 或更新版本，解压 ZIP 后将 `AnomaSlice.app` 拖入「应用程序」。两个平台均无需安装 Python。

Mac 版使用 ⌘S 保存、⌘Z 撤销，支持用笔记本的 Delete 键删除选中的框。若首次打开时系统提示无法验证开发者，应用尚未经 Apple 公证，请参阅 [Apple 的打开说明](https://support.apple.com/zh-cn/102445)。
