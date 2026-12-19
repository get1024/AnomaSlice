## v2.0.4 自动清理无缺陷框标签与一键清理

- 打开无缺陷框的可编辑 XML（如仅有 `<DefectDetection><Count>0</Count><Detections/></DefectDetection>` 等文本）或空白 YOLO TXT 时，自动安全删除该标签文件。
- 清空当前图片所有缺陷框后，保存、切换图片、切换数据集或关闭窗口/退出应用时均会自动删除对应的可编辑标签文件；保存失败时会提示确认，不会静默丢失修改。
- 新增「文件 → 清理空标签…」菜单，支持一键扫描并删除当前数据集中全部无缺陷框的可编辑 XML / YOLO TXT 标签。
- 严格保护正常标签：仅在标签解析为合法的 `DefectDetection` XML 且 `<Count>` 为 0、`<Detections>` 无任何子节点（或 YOLO TXT 仅含空白）时才自动清理；不影响有缺陷框的标签、只读对照标签、格式异常或非缺陷检测 XML 以及图片文件。

### 下载与升级

已安装 v2.0.3 的用户可在「设置 → 关于与更新」中直接应用内更新。

| 平台 | 安装包 |
| --- | --- |
| Windows 11 x64 | `AnomaSlice-Windows-x64-Setup.exe` |
| macOS 14+ · Apple 芯片 | `AnomaSlice-macOS-arm64.pkg` |
| macOS 14+ · Intel | `AnomaSlice-macOS-x86_64.pkg` |

升级前请保存标注并退出旧版。安装包 SHA-256 见 `SHA256SUMS.txt`。Windows 安装包未使用受信任的发布者签名，macOS 安装包未经 Apple 公证。
