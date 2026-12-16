## v2.0.2 连按两次 C 清空本图标注

- 在 Windows 和 macOS 的框选标注模式下，500 毫秒内连按两次 C 直接清空本图的可编辑标注框，取代原来的按钮和确认弹窗。
- 单按、长按、组合键以及在搜索框或标签输入框中输入文字不会触发清空。只读对照和切图掩膜不受影响。
- 如需恢复，请在切换图片前按 Ctrl+Z 或 ⌘Z 撤销。清空后保存或切换图片会删除对应的可编辑标签文件。

### 下载与升级

| 平台 | 安装包 |
| --- | --- |
| Windows 11 x64 | `AnomaSlice-Windows-x64-Setup.exe` |
| macOS 14+ · Apple 芯片 | `AnomaSlice-macOS-arm64.pkg` |
| macOS 14+ · Intel | `AnomaSlice-macOS-x86_64.pkg` |

升级前请保存标注并退出旧版。安装包 SHA-256 见 `SHA256SUMS.txt`。Windows 安装包未使用受信任的发布者签名，macOS 安装包未经 Apple 公证。
