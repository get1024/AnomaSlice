#!/bin/bash
# Build the native Rust + SwiftUI/AppKit macOS application bundle and verify it via --smoke-test.
set -euo pipefail

if [[ "$(uname -s)" != "Darwin" ]]; then
    echo "Run this script on macOS." >&2
    exit 1
fi

cd "$(dirname "$0")/../.."
repo_root="$(pwd -P)"
arch="${TARGET_ARCH:-$(uname -m)}"

case "$arch" in
    arm64) rust_target="aarch64-apple-darwin" ;;
    x86_64) rust_target="x86_64-apple-darwin" ;;
    *) echo "Unsupported macOS architecture: $arch" >&2; exit 1 ;;
esac

version="$(tr -d '[:space:]' < "$repo_root/VERSION")"

echo "1/4 Building Rust static FFI library ($rust_target)..."
rustup target add "$rust_target" >/dev/null 2>&1 || true
cargo build -p anomaslice-ffi --release --target "$rust_target"

rust_lib_dir="$repo_root/apps/macos/.rust-lib"
mkdir -p "$rust_lib_dir"
cp -f "$repo_root/target/$rust_target/release/libanomaslice_ffi.a" "$rust_lib_dir/libanomaslice_ffi.a"
cp -f "$repo_root/crates/anomaslice-ffi/include/anomaslice_ffi.h" "$repo_root/apps/macos/Sources/CAnomaSliceFFI/include/anomaslice_ffi.h"

echo "2/4 Building native SwiftUI + AppKit executable ($arch)..."
pushd "$repo_root/apps/macos" >/dev/null
swift build -c release --arch "$arch"
swift_bin="$(swift build -c release --arch "$arch" --show-bin-path)/AnomaSlice"
popd >/dev/null

echo "3/4 Assembling native AnomaSlice.app bundle..."
dist_dir="$repo_root/dist"
bundle_dir="$repo_root/build/macos-native/$arch/AnomaSlice.app"
rm -rf "$bundle_dir"
mkdir -p "$bundle_dir/Contents/MacOS" "$bundle_dir/Contents/Resources" "$dist_dir"

cp -f "$swift_bin" "$bundle_dir/Contents/MacOS/AnomaSlice"
chmod +x "$bundle_dir/Contents/MacOS/AnomaSlice"

cat > "$bundle_dir/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>zh_CN</string>
    <key>CFBundleDisplayName</key>
    <string>AnomaSlice</string>
    <key>CFBundleExecutable</key>
    <string>AnomaSlice</string>
    <key>CFBundleIdentifier</key>
    <string>io.github.get1024.anomaslice</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>AnomaSlice</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>${version}</string>
    <key>CFBundleVersion</key>
    <string>${version}</string>
    <key>LSMinimumSystemVersion</key>
    <string>14.0</string>
    <key>NSHighResolutionCapable</key>
    <true/>
</dict>
</plist>
PLIST

codesign --force --deep --sign - "$bundle_dir"

echo "4/4 Running smoke test & packaging ZIP..."
"$bundle_dir/Contents/MacOS/AnomaSlice" --smoke-test

archive="$dist_dir/AnomaSlice-Native-macOS-$arch.zip"
/usr/bin/ditto -c -k --sequesterRsrc --keepParent "$bundle_dir" "$archive"
echo "Verified native macOS application: $archive"
