## v2.0.3 恢复应用内更新

- 在设置的「关于与更新」中检查新版本、查看更新说明、下载并安装。支持 Windows x64、Apple 芯片 Mac 和 Intel Mac。
- 自动匹配安装包，显示下载进度，支持取消。官方地址、文件大小或 SHA-256 校验不通过时停止更新。
- 更新前保存当前图片标注，保存失败时停止安装。若已清空本图，保存会删除对应标签文件。未保存的切图掩膜在重启后会丢失，请先完成切图。
- Windows 安装成功后自动重启应用。macOS 需在系统安装器中完成授权和安装，关闭安装器后重新打开应用。

**从 2.0.2 或更早的 2.x 升级时，请手动下载安装本版一次。之后可直接在应用内更新。**

### 下载与升级

| 平台 | 安装包 |
| --- | --- |
| Windows 11 x64 | `AnomaSlice-Windows-x64-Setup.exe` |
| macOS 14+ · Apple 芯片 | `AnomaSlice-macOS-arm64.pkg` |
| macOS 14+ · Intel | `AnomaSlice-macOS-x86_64.pkg` |

升级前请保存标注并退出旧版。安装包 SHA-256 见 `SHA256SUMS.txt`。Windows 安装包未使用受信任的发布者签名，macOS 安装包未经 Apple 公证。
