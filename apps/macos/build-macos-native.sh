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

version="$(sed -n 's/^version = "\([0-9.]*\).*"/\1/p' Cargo.toml)"
test -n "$version"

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

pkg="$dist_dir/AnomaSlice-macOS-$arch.pkg"
if [[ -n "${MAC_APP_IDENTITY:-}${MAC_INSTALLER_IDENTITY:-}${NOTARY_PROFILE:-}" ]]; then
    : "${MAC_APP_IDENTITY:?}" "${MAC_INSTALLER_IDENTITY:?}" "${NOTARY_PROFILE:?}"
    codesign --force --timestamp --options runtime --sign "$MAC_APP_IDENTITY" "$bundle_dir"
else
    echo "Developer ID credentials absent. Building ad hoc app and unsigned installer."
    codesign --force --sign - "$bundle_dir"
fi
codesign --verify --strict --verbose "$bundle_dir"
"$bundle_dir/Contents/MacOS/AnomaSlice" --smoke-test

echo "4/4 Packaging installer..."
# Do not let Installer relocate this package into another copy (including the build tree).
stage="$(mktemp -d)"
trap 'rm -rf "$stage"' EXIT
mkdir "$stage/root"
ditto "$bundle_dir" "$stage/root/AnomaSlice.app"
pkgbuild --analyze --root "$stage/root" "$stage/components.plist"
/usr/libexec/PlistBuddy -c "Set :0:BundleIsRelocatable false" "$stage/components.plist"
pkgbuild --root "$stage/root" --component-plist "$stage/components.plist" \
    --identifier io.github.get1024.anomaslice.pkg --version "$version" \
    --install-location /Applications "$stage/AnomaSlice.pkg"

if [[ -n "${NOTARY_PROFILE:-}" ]]; then
    productbuild --package "$stage/AnomaSlice.pkg" --sign "$MAC_INSTALLER_IDENTITY" --timestamp "$pkg"
    pkgutil --check-signature "$pkg"
    xcrun notarytool submit "$pkg" --keychain-profile "$NOTARY_PROFILE" --wait
    xcrun stapler staple "$pkg"
    xcrun stapler validate "$pkg"
    spctl --assess --type install --verbose "$pkg"
else
    productbuild --package "$stage/AnomaSlice.pkg" "$pkg"
fi
pkgutil --payload-files "$pkg" > "$repo_root/build/macos-native/$arch/payload.txt"
grep -F 'AnomaSlice.app/Contents/MacOS/AnomaSlice' "$repo_root/build/macos-native/$arch/payload.txt"
