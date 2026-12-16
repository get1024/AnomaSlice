# AnomaSlice 原生版

Windows 使用 WinUI 3 与 Win2D，macOS 使用 SwiftUI 与 AppKit。两端通过 C ABI 调用 Rust 引擎。原生版的版本号取自 Cargo.toml。

---

## 1. 目录结构

```text
Cargo.toml                              # Rust Workspace 根配置
crates/
  anomaslice-core/                      # 跨平台无上限图像、标注、最大流评测与并行切图核心
    src/
      catalog.rs                        # 缺陷种类与别名解析、前缀前瞻、旧版自动升级
      xml_annotations.rs                # DefectDetection XML 无损读写、并发锁与撤销节点还原
      yolo_annotations.rs               # YOLO TXT 5/6 列无损读写及 4 种 YAML names / classes.txt 解析
      dataset.rs                        # Rayon 多核并行目录扫描、PNG tEXt 导出标记免解码识别与自然排序
      comparison.rs                     # 可编辑 GT / 只读对照来源解析、覆盖保护与多核全库检出率扫描
      metrics.rs                        # 扫描线剪枝 + 连通分量 + 最小费用最大流评测算法
      image_engine.rs                   # 64 位无分辨率上限 BGRA8 图像引擎、概览 Mipmap 与局部瓦片裁剪
      slicer.rs                         # 64 位二维积分图 O(1) 掩膜统计 + Rayon 多核并行切图
      visual_export.rs                  # 多核并行标注图与缺陷裁剪图无覆盖编号导出
      project.rs                        # 工程 v1.0/v1.1 原子读写与掩膜按需懒加载（Lazy Mask Loading）
  anomaslice-ffi/                       # 零拷贝、异常隔离（catch_unwind）C-ABI 桥接库与 LRU 预解码缓存
    include/anomaslice_ffi.h            # Windows (.NET) 与 macOS (Clang/Swift) 共用的 C 头文件
apps/
  windows/
    AnomaSlice.sln                      # Windows 原生解决方案
    AnomaSlice.Interop/                 # .NET 8 P/Invoke 零拷贝封装与响应式 WorkspaceViewModel
    AnomaSlice.Interop.Tests/           # C# → Rust 动态库端到端集成测试（含 5200×5200 大图与 1500+ 图库压测）
    AnomaSlice.WinUI/                   # Windows 11 WinUI 3 (Mica 材质) + Win2D (Direct2D GPU 画布) 客户端
    build-windows-native.ps1            # Windows 本地构建与测试脚本
  macos/
    Package.swift                       # Swift 5.10 Package 配置（macOS 14+）
    Sources/CAnomaSliceFFI/             # Clang C 模块映射
    Sources/AnomaSliceMac/              # SwiftUI NavigationSplitView 毛玻璃界面 + AppKit 触控板画布
    build-macos-native.sh               # macOS 原生 .app 打包、签名与 --smoke-test 自动校验脚本
.github/workflows/
  release.yml                    # 双端原生 CI（自动构建 Windows WinUI 3 与 macOS arm64/x86_64 产物）
```

---

## 2. 针对“超大分辨率”与“超大图库”的核心设计

1. **突破 5120×5120 乃至 16K/32K+ 分辨率限制**：
   - 所有图像尺寸、像素面积、掩膜偏移与积分表均采用 **64 位整数（`u64` / `usize`）** 计算，彻底杜绝 32 位乘法溢出，并兼容工业相机常见的**顶置负高度（Top-Down Negative `biHeight`）BMP**。
   - 解码器输出与 Windows Direct2D / macOS CoreGraphics 原生一致的 **BGRA8** 内存布局，通过 FFI 裸指针零拷贝直传 GPU（macOS 使用 `CGDataProvider` 回调释放，零二次内存复制）。
   - **双层金字塔 + 深缩放 1:1 视口流式瓦片**：全局鸟瞰使用 `4096px` 盒式滤波概览纹理，放大平移时复用覆盖视口的缓存区域；当放大倍率超过概览采样率时，仅对屏幕可见视口实时裁剪 `1:1` 原始分辨率瓦片叠加绘制，不受显卡单张纹理尺寸上限限制。
   - **二维积分图（Summed-Area Table）切图**：任意重叠步长与任意 Patch 尺寸的缺陷面积占比查询均为 **`O(1)`（4 次数组读取）**，随后由 Rayon 多核并行编码 PNG。

2. **突破 1,000 张乃至 100,000+ 张图库规模限制**：
   - 目录扫描仅并行读取文件魔数头与 PNG `IDAT` 前的 `tEXt` 块（`AnomaSlice-Export=1`），**绝不解码像素**；全库检出率统计由 Rayon 跨全核无锁并行计算，且均支持 `AnomaCancelToken` 即时取消。
   - **内存预算 LRU 预取器**：引擎默认在 `1.5 GiB` 内存上限内自动后台预解码当前图前后 `±2` 张图片，按 `A / D` 切图直接命中内存缓存。该预算不含掩膜、显存和解码中的临时分配。
   - **UI 列表虚拟化与懒加载掩膜**：Windows 端采用 WinUI 3 `ListView` (`ItemsStackPanel`) 虚拟化，macOS 端采用 SwiftUI `List` (`NSTableView` 懒复用)；工程加载时不再一次性解码全部历史掩膜 PNG，而是切换到对应图片时按需懒加载。

---

## 3. 本地开发与构建命令

### Rust 核心与 FFI 测试（Windows / macOS 通用）
```powershell
# 若 Windows 已安装 Visual Studio C++ Build Tools (MSVC)：
cargo test --workspace

# 若 Windows 仅安装了 Scoop MinGW (无 MSVC link.exe)：
cargo +stable-x86_64-pc-windows-gnu test --workspace
cargo +stable-x86_64-pc-windows-gnu build -p anomaslice-ffi --release
```

### Windows 原生构建与测试
```powershell
# 运行 C# ViewModel + Rust FFI 端到端集成测试（无需安装 Visual Studio）：
dotnet test apps\windows\AnomaSlice.Interop.Tests\AnomaSlice.Interop.Tests.csproj

# 构建完整 WinUI 3 + Win2D 桌面客户端（需安装含 Windows App SDK / WinUI 工作负载的 VS 2022 Build Tools）：
.\apps\windows\build-windows-native.ps1 -Configuration Release
```

在 Visual Studio 开发者 PowerShell 中安装好 Inno Setup 6 并构建 Release DLL 后，用 ./apps/windows/package.ps1 生成 dist/AnomaSlice-Windows-x64-Setup.exe。使用干净的构建目录。安装包自带 .NET 与 Windows App SDK，默认按用户安装。若要签名，需将 SignTool 加入 PATH，并设置环境变量 WINDOWS_SIGN_THUMBPRINT，指向当前用户证书存储中有私钥的代码签名证书。脚本签名并验证主程序、应用 DLL、Rust DLL 及安装包。

### macOS 14 及以上

运行 bash apps/macos/build-macos-native.sh，得到 dist/AnomaSlice-macOS-arm64.pkg 或 dist/AnomaSlice-macOS-x86_64.pkg。默认只为应用做临时签名。正式构建时在钥匙串中准备两种 Developer ID 证书及私钥，将 MAC_APP_IDENTITY、MAC_INSTALLER_IDENTITY 分别设为 Application 和 Installer 身份，NOTARY_PROFILE 设为 notarytool 钥匙串配置名称。脚本提交安装包公证、附加票据并验证。

公开 CI 没有上述身份。它会测试安装和启动，Windows 另测卸载。推送到 main、feat/rust-native 或 v2.* 标签会触发原生打包。仅 v2.x.x 正式标签在三项安装验证全部通过后发布 GitHub Release。发布前同步更新 Cargo.toml、Cargo.lock、VERSION 和 RELEASE_NOTES.md。

## 4. 性能复测

使用 python tests/bench_native.py target/release/anomaslice_ffi.dll，在同一台 Windows x64 机器上分别传入 4295845 和 b84a381 的 GNU Release 动态库。测试采用合成的 5200 × 5200 图片，步长 128，概览长边 4096。下表列出一次运行的中位数，单位为毫秒。

| 操作 | 次数 | 原版 | 优化后 |
| --- | ---: | ---: | ---: |
| 标记单格 | 48 | 32.93 | 0.082 |
| 标记并取得叠加图，上一帧已释放 | 12 | 123.07 | 0.103 |
| 标记并取得叠加图，上一帧仍被持有 | 12 | 126.00 | 0.114 |
| 新引擎解码 BMP 并生成概览 | 5 | 1079.09 | 538.42 |

标格测试计入 Python 调用、JSON 和 FFI，未计入 UI 事件、显卡上传与合成。连续标格复用已生成的叠加图，只改动受影响区域。仍持有上一帧时按需多保留一帧，4096 × 4096 时增加约 64 MiB。该组优化后平均值为 3.15 毫秒，包含首次分配的成本。打开图片测试使用已缓存的文件，两个版本输出的概览 SHA-256 一致。结果不能外推到整款应用、其他机器或批量导出。
