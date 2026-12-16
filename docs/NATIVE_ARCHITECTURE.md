# AnomaSlice 原生双端架构说明（`feat/rust-native` 分支）

本分支实现了 **“Rust 共享核心引擎 + 双端纯血原生 UI 壳（Windows 11 WinUI 3 / Win2D + macOS 14+ SwiftUI / AppKit）”** 架构，与 `main` 分支保持完全隔离，并在数据格式上 **100% 向下兼容** 现有 XML、YOLO TXT、`.annotations.json` 与 v1.0 / v1.1 工程文件。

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
    Sources/AnomaSliceMac/              # SwiftUI NavigationSplitView 毛玻璃界面 + AppKit 120Hz 触控板画布
    build-macos-native.sh               # macOS 原生 .app 打包、签名与 --smoke-test 自动校验脚本
.github/workflows/
  native-preview.yml                    # 双端原生 CI（自动构建 Windows WinUI 3 与 macOS arm64/x86_64 产物）
```

---

## 2. 针对“超大分辨率”与“超大图库”的核心设计

1. **突破 5120×5120 乃至 16K/32K+ 分辨率限制**：
   - 所有图像尺寸、像素面积、掩膜偏移与积分表均采用 **64 位整数（`u64` / `usize`）** 计算，彻底杜绝 32 位乘法溢出，并兼容工业相机常见的**顶置负高度（Top-Down Negative `biHeight`）BMP**。
   - 解码器输出与 Windows Direct2D / macOS CoreGraphics 原生一致的 **BGRA8** 内存布局，通过 FFI 裸指针零拷贝直传 GPU（macOS 使用 `CGDataProvider` 回调释放，零二次内存复制）。
   - **双层金字塔 + 深缩放 1:1 视口流式瓦片**：全局鸟瞰使用 `4096px` 盒式滤波概览纹理保证 120Hz 满帧平移；当放大倍率超过概览采样率时，仅对屏幕可见视口实时裁剪 `1:1` 原始分辨率瓦片叠加绘制，不受显卡单张纹理尺寸上限限制。
   - **二维积分图（Summed-Area Table）切图**：任意重叠步长与任意 Patch 尺寸的缺陷面积占比查询均为 **`O(1)`（4 次数组读取）**，随后由 Rayon 多核并行编码 PNG。

2. **突破 1,000 张乃至 100,000+ 张图库规模限制**：
   - 目录扫描仅并行读取文件魔数头与 PNG `IDAT` 前的 `tEXt` 块（`AnomaSlice-Export=1`），**绝不解码像素**；全库检出率统计由 Rayon 跨全核无锁并行计算，且均支持 `AnomaCancelToken` 即时取消。
   - **内存预算 LRU 预取器**：引擎默认在 `1.5 GiB` 内存上限内自动后台预解码当前图前后 `±2` 张图片，按 `A / D` 切图直接命中内存缓存，同时严格防止超大图耗尽内存。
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
> 若本机尚未安装 Visual Studio Build Tools，推送分支后也可直接在 GitHub Actions 的 `Build Native Preview` 工作流下载编译好的免安装 `AnomaSlice-Native-Windows-x64` 产物。

### macOS 原生构建与打包（macOS 14+ / Xcode 15.4+）
```bash
bash apps/macos/build-macos-native.sh
```
输出经 `--smoke-test` 验证的原生 `dist/AnomaSlice-Native-macOS-arm64.zip`（或 `x86_64`）。
