## v2.0.0 正式版

AnomaSlice 从 2.0 起采用 Rust 图像引擎与双端原生界面，停止维护和发布 Qt 1.x。

- macOS 使用 SwiftUI 和 AppKit，支持拖入数据、搜索图片和收起右侧检查器。
- Windows 使用 WinUI 3 和 Win2D，新增系统文件选择器、画布导航栏和局部纹理更新。
- 大图预览并行生成。切图标记只记录变化区域，调节掩膜透明度时复用纹理。

### 安装与升级

| 系统 | 安装包 |
| --- | --- |
| Windows x64 | [AnomaSlice-Windows-x64-Setup.exe](https://github.com/get1024/AnomaSlice/releases/download/v2.0.0/AnomaSlice-Windows-x64-Setup.exe) |
| macOS 14+ · Apple 芯片 | [AnomaSlice-macOS-arm64.pkg](https://github.com/get1024/AnomaSlice/releases/download/v2.0.0/AnomaSlice-macOS-arm64.pkg) |
| macOS 14+ · Intel | [AnomaSlice-macOS-x86_64.pkg](https://github.com/get1024/AnomaSlice/releases/download/v2.0.0/AnomaSlice-macOS-x86_64.pkg) |

从 1.x 升级时，请先保存工作并关闭旧版，手动下载对应安装包。无需安装 Python 或 .NET。Windows 安装后从开始菜单启动，Mac 安装后从“应用程序”启动。请保留原工程备份。

Windows 安装包尚未做受信任的代码签名，macOS 安装包尚未通过 Apple 公证。系统可能提示或阻止运行。可用同页的 SHA256SUMS.txt 核对安装包。
