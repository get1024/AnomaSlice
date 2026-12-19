# AnomaSlice

在同一张图上核对人工标注和模型预测。**实线框可以改，虚线框只作对照**。两组标签可以分别用 XML 和 YOLO TXT，无需先转换格式。

AnomaSlice 是一款面向工业图像的桌面工具。除了画框和复核，你还可以逐格标记缺陷，把大图切成正常、异常两组 PNG。图片和标签在本机处理。

[下载正式版](https://github.com/get1024/AnomaSlice/releases/latest) · [快速开始](#快速开始) · [标签对照](#标签对照) · [切图分类](#切图分类) · [快捷键](#快捷键) · [设置与更新](#设置与更新) · [从源码构建](#从源码构建)

## 安装

| 系统 | 安装包 | 安装后从这里打开 |
| --- | --- | --- |
| Windows 10（内部版本 19041 起）或 Windows 11 · x64 | [AnomaSlice-Windows-x64-Setup.exe](https://github.com/get1024/AnomaSlice/releases/latest/download/AnomaSlice-Windows-x64-Setup.exe) | 开始菜单 |
| macOS 14+ · Apple 芯片 | [AnomaSlice-macOS-arm64.pkg](https://github.com/get1024/AnomaSlice/releases/latest/download/AnomaSlice-macOS-arm64.pkg) | 应用程序 |
| macOS 14+ · Intel | [AnomaSlice-macOS-x86_64.pkg](https://github.com/get1024/AnomaSlice/releases/latest/download/AnomaSlice-macOS-x86_64.pkg) | 应用程序 |

安装包已包含运行所需的组件，不用另装 Python、Rust 或 .NET。**从 1.x 升级**时，先保存并备份工程和标签，退出旧版，再手动安装 2.x。Qt 版 1.x 已停止维护。

<details>
<summary>系统提示发布者未知，如何核对安装包？</summary>

公开构建未使用受信任的发布者签名，macOS 安装包也未经 Apple 公证。在下载目录运行对应命令，将结果与同一版本的 [SHA256SUMS.txt](https://github.com/get1024/AnomaSlice/releases/latest/download/SHA256SUMS.txt) 对照。校验值不一致时不要安装。

**Windows · PowerShell**

```powershell
Get-FileHash .\AnomaSlice-Windows-x64-Setup.exe -Algorithm SHA256
```

**macOS · 终端**（Intel 机型把 `arm64` 换成 `x86_64`）

```sh
shasum -a 256 AnomaSlice-macOS-arm64.pkg
```

</details>

本文介绍 v2.0.1 起的双端原生界面。已安装 2.0.0 的用户可从上方下载对应安装包升级。

## 快速开始

1. 在空白画布上点「打开数据集…」，选择图片或文件夹。第一次试用可先复制一张 `part.png` 到空文件夹，两个标签路径都留空。也可以把单个文件或文件夹直接拖到画布上。
2. 在「框选标注」中拖出一个框，输入 `2`，默认会自动确认成「划痕」。也可以输入类别名后按回车。双击已有的实线框可改类别。
3. 按 `Ctrl+S` 或 `⌘S` 保存。上例中会生成 `xml/part.xml`。已有标签时，先看底部状态栏确认写入的文件名。
4. 在左侧列表搜索或切换图片，在右侧检查器查看当前图的标注。要换一组图片，点工具栏的「切换数据集…」。

> [!WARNING]
> 切换图片、切换数据集或关闭应用前，应用会自动保存已修改的标注。**打开原本就无缺陷框的可编辑 XML / TXT 文件时会自动删除；删掉最后一个框或清空本图标注后，保存、切图或关窗时也会删除对应文件**（不会删除原图或只读对照）。如需一次性清理整个数据集里已有的空标签，可在「文件」菜单选择「清理空标签…」。误操作请在切换图片或关闭前撤销。

## 标签对照

例如，你有一批人工审核的 XML 和一次模型推理输出的 TXT。打开数据集时，选择 `images/` 作为图片目录，「可编辑标签」选 `gt/`，「只读对照标签」选 `predictions/`：

```text
review/
├── images/            图片
│   └── part.png
├── gt/                可编辑标签（人工标注）
│   └── part.xml
└── predictions/       只读对照标签（模型预测）
    ├── classes.txt
    └── part.txt
```

图片和标签按不含扩展名的文件名配对。有重名图片时，让两组标签保留与图片一致的相对子目录。也可以直接打开能唯一匹配到图片的 XML 或 TXT 文件。

要把复核结果发给同事，可在「文件」菜单导出带框的 PNG。macOS 会导出全部图片；Windows 还可选择只导出当前图片，或按缺陷框裁剪。

### 怎么读检出率

工具只在同一张图内按位置做一对一匹配，不要求类别相同。可选「有交集」或「小框覆盖率 ≥ 50%」。小框覆盖率的分母是两个框中较小的面积，不是并集。

例如，10 个标注框、9 个预测框，匹配上 8 对，则检出率为 **8 / 10 = 80%**，漏检 2 个，多检 1 个。要评估模型，请先排除尚未审核的图片；缺失标签可能被当成空标注。这里的检出率不能代替分类准确率或 mAP。

<details>
<summary>支持哪些格式？如何检查类别编号与坐标？</summary>

常用图片格式包括 PNG、JPEG、BMP、TIFF 和 WebP。两种标签都使用 UTF-8。下面两个例子在一张 **100 × 100** 的图上标出同一处划痕，左上角为 (15, 15)，宽高各 20 像素。

**XML** 使用 `DefectDetection` 结构和像素坐标，不是 Pascal VOC XML。保存为 `gt/part.xml`：

```xml
<DefectDetection>
  <Count>1</Count>
  <Detections>
    <Detection>
      <x>15</x><y>15</y><width>20</width><height>20</height>
      <message>划痕</message>
    </Detection>
  </Detections>
</DefectDetection>
```

**YOLO 检测 TXT** 每行是 `类别编号 中心x 中心y 宽 高 [置信度]`，坐标和尺寸按图像宽高归一化。保存为 `predictions/part.txt`：

```text
1 0.25 0.25 0.20 0.20 0.91
```

在同目录的 `classes.txt` 中按模型训练时的顺序列出类别，每行一个，第一行对应编号 0。本例使用：

```text
drop_paint
scratch
stain
other
```

把这三个文件和一张 100 × 100 的 `part.png` 按上面的目录结构放好，打开后两种匹配条件下都应得到 **1 对匹配，检出率 100%**。TXT 中的编号 `1` 是 `scratch`，标注时输入的 **`2` 是键盘别名**。修改别名不会重新排列模型的类别表。

标准 YOLO 目录可直接打开同时包含 `images/` 和 `labels/` 的根目录，例如 `images/train/part.png` 对应 `labels/train/part.txt`。也可用 `data.yaml` 或 `dataset.yaml` 里的 `names: [drop_paint, scratch, stain, other]`。同一目录优先读取 `classes.txt`。没有读到类别表时，应用可能按自身的类别顺序解释编号。先在副本中核对一个已知类别，编辑 TXT 时只使用表内类别。

</details>

## 切图分类

切换到「切图分类」，按当前图的**掩膜**划分切片。标注框不会自动变成掩膜。掩膜不会随标签保存，切换数据集或退出前请先导出。

1. 设置切片宽高、检视步长和缺陷面积阈值。默认切片为 256 × 256 像素，步长 128 像素，相邻切片有重叠。
2. 点选网格，按「有缺陷」或「无缺陷」标记。掩膜透明度只影响预览。
3. 点「并行切分导出」。当前图中，缺陷像素占比**大于**阈值的切片写入 `Abnormal/`，其余写入 `Normal/`。两个目录位于数据集根目录。边缘放不下完整切片的部分会跳过。

重复导出可能覆盖同名切片，换阈值后旧结果也可能留在另一组目录。要比较两次结果，先把上一次的两个输出目录移到别处。

## 快捷键

| 操作 | Windows | macOS |
| --- | --- | --- |
| 打开或切换数据集 | `Ctrl+I` | `⌘I` |
| 保存当前图的标注 | `Ctrl+S` | `⌘S` |
| 撤销上一步 | `Ctrl+Z` | `⌘Z` |
| 重做刚撤销的操作 | `Ctrl+Shift+Z` | `⇧⌘Z` |
| 上一张 / 下一张（画布聚焦时） | `A` / `D` | `A` / `D` |
| 清空本图标注（框选标注模式） | 连按两次 C | 连按两次 C |
| 删除选中的框 | `Delete` | `⌫` |
| 适应窗口 | 点击「适应窗口」 | `⌘0` |

在框选标注模式下，500 毫秒内连按两次 C 即可清空当前图片的可编辑标注框，无需确认。长按、组合键或在搜索框和标签输入框里打字不会触发清空。误操作可在切换图片前按 Ctrl+Z 或 ⌘Z 撤销。切图分类中的「清空本图掩膜…」仍需确认。

两端都可用鼠标滚轮缩放、按住右键拖动平移。Mac 触控板支持捏合缩放和双指平移，`⌥⌘I` 可收起或展开检查器。

## 设置与更新

点右上角齿轮打开**应用设置**。Windows 也可用「文件 → 设置…」，macOS 用 `⌘,`。

- **通用**：选择跟随系统、浅色或深色外观。
- **标注**：控制画布是否显示标注编号和对照标签文字，不改变标签内容。
- **关于与更新**：查看当前版本，点「检查更新」查询 GitHub 最新正式版。也可直接用 Windows 的「帮助 → 检查更新…」或 macOS 的「AnomaSlice → 检查更新…」。发现新版本后可查看更新说明，点击「下载并更新」获取当前平台的安装包，下载中可取消。

从 v2.0.3 起，应用会核对官方发布地址、安装包大小和 GitHub 提供的 SHA-256。Windows 在校验通过后退出并原位升级，完成后重启。macOS 还需确认退出，在系统安装器中按提示授权并完成安装，关闭安装器后应用会重新打开。下载或校验失败不会开始安装，可重试或通过发布页手动安装。

更新会保存当前图片的未保存标注（清空本图后保存会删除对应标签文件）。若有未保存的掩膜，请先完成切图，重启不会保留掩膜或撤销记录。v2.0.2 及更早的 2.x 用户需要手动安装一次 v2.0.3。

要改**缺陷种类与别名**，选「编辑 → 缺陷种类与别名…」，或点右侧检查器里的「类别与别名」。默认输入 `1`、`2`、`3`、`4` 分别对应掉漆、划痕、污渍、其他。

## 从源码构建

2.x 的 Windows 客户端使用 [WinUI 3 和 Win2D](apps/windows/)，macOS 客户端使用 [SwiftUI 和 AppKit](apps/macos/)。两端通过 [C 接口](crates/anomaslice-ffi/) 调用同一套 [Rust 核心](crates/anomaslice-core/)。仓库中的 Python 入口属于旧版。

在仓库根目录用 Rust stable 运行核心和接口测试：

```sh
cargo test --workspace --locked
```

| 目标 | 额外工具 | 构建安装包 |
| --- | --- | --- |
| Windows x64 | .NET 8 SDK、Visual Studio 2022 Build Tools（MSVC、WinUI）、Inno Setup 6 | 在开发者 PowerShell 中运行 `.\build-windows.ps1` |
| macOS | Xcode、Swift 5.10 或更高版本 | `bash build-macos.sh` |

macOS 26 及以上系统可使用原生液态玻璃（Liquid Glass）按钮，需用 Xcode 26 或更新版本的 SDK 构建。使用较旧的 SDK 或系统，或开启「降低透明度」时，按钮使用常规样式。

安装包输出到 `dist/`。更多构建选项、签名与性能测试见 [原生架构文档](docs/NATIVE_ARCHITECTURE.md) 和 [GitHub Actions](https://github.com/get1024/AnomaSlice/actions/workflows/release.yml)。
