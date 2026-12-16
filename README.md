# AnomaSlice 2.x

用于图片框选标注、标签对照和切图分类的原生桌面应用。两端共用 Rust 引擎，Windows 使用 WinUI 3 与 Win2D，macOS 使用 SwiftUI 与 AppKit。

## [下载最新正式版](https://github.com/get1024/AnomaSlice/releases/latest)

| 系统 | 安装包 |
| --- | --- |
| Windows x64 | [AnomaSlice-Windows-x64-Setup.exe](https://github.com/get1024/AnomaSlice/releases/latest/download/AnomaSlice-Windows-x64-Setup.exe) |
| macOS 14+ · Apple 芯片 | [AnomaSlice-macOS-arm64.pkg](https://github.com/get1024/AnomaSlice/releases/latest/download/AnomaSlice-macOS-arm64.pkg) |
| macOS 14+ · Intel | [AnomaSlice-macOS-x86_64.pkg](https://github.com/get1024/AnomaSlice/releases/latest/download/AnomaSlice-macOS-x86_64.pkg) |

从 1.x 升级请保存工作、关闭旧版并手动安装。1.x 已停止维护。当前安装包没有受信任的发布者签名，Mac 版未经 Apple 公证，系统可能提示或阻止运行。请核对发布页附带的 SHA256SUMS.txt。

## 使用

打开图片、目录或 XML / YOLO 标签后，拖动鼠标框选，输入类别或别名。打开时可以另选只读标签用于对照。切换到切图分类模式后，可调整切片大小、步长和面积阈值，逐格标记并导出。

- Windows 从开始菜单启动。Ctrl+I 打开数据集，Ctrl+S 保存标签。导航和适应窗口位于画布上方。
- macOS 从“应用程序”启动。支持拖入数据和在侧栏搜索图片。⌘I 打开，⌘S 保存，⌘0 适应窗口，⌥⌘I 显示或隐藏检查器。

## 开发与发布

[原生版构建、签名和性能测试](docs/NATIVE_ARCHITECTURE.md) · [自动构建](https://github.com/get1024/AnomaSlice/actions/workflows/release.yml)

新功能和修复只进入 2.x。正式发布使用 v2.x.x 标签，Windows 和两种 Mac 架构的安装测试通过后自动发布安装包与校验清单。
