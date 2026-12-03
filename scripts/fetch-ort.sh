#!/usr/bin/env bash
# 下载 ONNX Runtime 1.23.2 官方预编译动态库。
#
# 为什么是 1.23.2：这是官方最后一个还提供 macOS x86_64 的版本；
# 而 ort crate 2.0.0-rc.15 的 ort-sys 要求运行库版本 ≥ api 特性号 + 17，
# 本插件用 api-23（1.23.x），正好对得上 1.23.2，也覆盖 linux/windows/macos 全平台。
#
# 用法：scripts/fetch-ort.sh <linux-x64|linux-aarch64|windows-x64|osx-x64|osx-arm64> [目标目录]
set -euo pipefail

PLATFORM="${1:-}"
DEST="${2:-ort}"
VERSION="1.23.2"

case "$PLATFORM" in
  linux-x64)     ASSET="onnxruntime-linux-x64-${VERSION}.tgz" ;;
  linux-aarch64) ASSET="onnxruntime-linux-aarch64-${VERSION}.tgz" ;;
  windows-x64)   ASSET="onnxruntime-win-x64-${VERSION}.zip" ;;
  osx-x64)       ASSET="onnxruntime-osx-x64-${VERSION}.tgz" ;;
  osx-arm64)     ASSET="onnxruntime-osx-arm64-${VERSION}.tgz" ;;
  *) echo "用法：$0 <linux-x64|linux-aarch64|windows-x64|osx-x64|osx-arm64> [目标目录]" >&2; exit 2 ;;
esac

URL="https://github.com/microsoft/onnxruntime/releases/download/v${VERSION}/${ASSET}"

mkdir -p "$DEST"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

echo "下载 $URL"
curl -fsSL --retry 3 --retry-delay 3 "$URL" -o "$TMP/$ASSET"

case "$ASSET" in
  *.zip) unzip -q "$TMP/$ASSET" -d "$TMP" ;;
  *.tgz) tar -xzf "$TMP/$ASSET" -C "$TMP" ;;
esac

# 官方包里动态库在 lib/ 下（windows 是 onnxruntime.dll）
# 用 find -print -quit 而不是 `find | head -n 1`：后者会让 find 收到 SIGPIPE，
# 在 set -o pipefail 下会把整个脚本判成失败（包里通常有 .so 和 .so.1.23.2 两个匹配）。
LIB="$(find "$TMP" -type f \( -name 'libonnxruntime.so*' -o -name 'libonnxruntime*.dylib' -o -name 'onnxruntime.dll' \) -print -quit)"
if [ -z "$LIB" ]; then
  echo "包里没找到动态库" >&2
  exit 1
fi
cp -L "$LIB" "$DEST/"
chmod +x "$DEST/$(basename "$LIB")" 2>/dev/null || true
ls -la "$DEST"
echo "完成：$DEST"
