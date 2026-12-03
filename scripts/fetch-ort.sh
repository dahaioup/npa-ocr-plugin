#!/usr/bin/env bash
# 下载 ONNX Runtime 1.23.2 官方预编译动态库。
#
# 为什么是 1.23.2：这是官方最后一个还提供 macOS x86_64 的版本；
# 而 ort crate 2.0.0-rc.15 的 ort-sys 要求运行库版本 ≥ api 特性号 + 17，
# 本插件用 api-23（1.23.x），正好对得上 1.23.2，也覆盖 linux/windows/macos 全平台。
#
# 2026-11 起 microsoft/onnxruntime 仓库在 GitHub 上整体 404（仓库、release 构件一起没了），
# 官方 release 只能从镜像拿。所以按「官方 PyPI wheel → npmmirror 的 release 构件镜像 →
# GitHub release」的顺序逐个试，三处拿到的都是微软官方编的同一个 1.23.2 动态库：
#   - PyPI wheel 里 onnxruntime/capi/ 就是官方动态库，files.pythonhosted.org 最稳；
#     Linux wheel 是 manylinux_2_27 基线（最高符号 GLIBC_2.27），麒麟 V10/UOS 20 装得上。
#   - npmmirror 同步的就是 GitHub release 上那批文件（文件名一致）。
#
# 用法：scripts/fetch-ort.sh <linux-x64|linux-aarch64|windows-x64|osx-x64|osx-arm64> [目标目录]
set -euo pipefail

PLATFORM="${1:-}"
DEST="${2:-ort}"
VERSION="1.23.2"

case "$PLATFORM" in
  linux-x64)
    WHEEL_TAG="manylinux_2_27_x86_64.manylinux_2_28_x86_64"
    ASSET="onnxruntime-linux-x64-${VERSION}.tgz"
    LIB_GLOB="libonnxruntime.so*"
    ;;
  linux-aarch64)
    WHEEL_TAG="manylinux_2_27_aarch64.manylinux_2_28_aarch64"
    ASSET="onnxruntime-linux-aarch64-${VERSION}.tgz"
    LIB_GLOB="libonnxruntime.so*"
    ;;
  windows-x64)
    WHEEL_TAG="win_amd64"
    ASSET="onnxruntime-win-x64-${VERSION}.zip"
    LIB_GLOB="onnxruntime.dll"
    ;;
  osx-x64)
    WHEEL_TAG="macosx_13_0_x86_64"
    ASSET="onnxruntime-osx-x86_64-${VERSION}.tgz"
    LIB_GLOB="libonnxruntime.*.dylib"
    ;;
  osx-arm64)
    WHEEL_TAG="macosx_13_0_arm64"
    ASSET="onnxruntime-osx-arm64-${VERSION}.tgz"
    LIB_GLOB="libonnxruntime.*.dylib"
    ;;
  *)
    echo "用法：$0 <linux-x64|linux-aarch64|windows-x64|osx-x64|osx-arm64> [目标目录]" >&2
    exit 2
    ;;
esac

mkdir -p "$DEST"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

# 从目录里挑出 ONNX Runtime 动态库装到 $DEST。
# 用 find -print -quit 而不是 `find | head -n 1`：后者会让 find 收到 SIGPIPE，
# 在 set -o pipefail 下会把整个脚本判成失败（目录里通常有多个匹配）。
install_lib() {
  local dir="$1"
  local lib
  lib="$(find "$dir" -type f -name "$LIB_GLOB" -print -quit)"
  [ -n "$lib" ] || return 1
  cp -L "$lib" "$DEST/"
  chmod +x "$DEST/$(basename "$lib")" 2>/dev/null || true
  echo "动态库：$(basename "$lib")"
  return 0
}

# 1) 官方 PyPI wheel
echo "== 试 PyPI 官方 wheel（onnxruntime ${VERSION}）=="
WHEEL_URL="$(curl -fsSL --retry 3 "https://pypi.org/pypi/onnxruntime/${VERSION}/json" \
  | python3 -c '
import json, sys
tag = sys.argv[1]
d = json.load(sys.stdin)
for u in d["urls"]:
    if tag in u["filename"] and "cp310" in u["filename"]:
        print(u["url"])
        break
' "$WHEEL_TAG" || true)"
if [ -n "${WHEEL_URL:-}" ]; then
  echo "wheel：$WHEEL_URL"
  if curl -fsSL --retry 3 --retry-delay 3 "$WHEEL_URL" -o "$TMP/wheel.whl"; then
    mkdir -p "$TMP/wheel"
    unzip -q "$TMP/wheel.whl" -d "$TMP/wheel"
    if install_lib "$TMP/wheel"; then
      ls -la "$DEST"
      echo "完成：$DEST"
      exit 0
    fi
  fi
else
  echo "PyPI 上没找到匹配的 wheel"
fi

# 2) release 构件镜像（npmmirror 同步的就是 GitHub release 那批文件）
# 3) GitHub release（万一仓库回来还能用）
for BASE in \
  "https://registry.npmmirror.com/-/binary/onnxruntime/v${VERSION}" \
  "https://github.com/microsoft/onnxruntime/releases/download/v${VERSION}"; do
  URL="$BASE/$ASSET"
  echo "== 试 $URL =="
  if curl -fsSL --retry 3 --retry-delay 3 "$URL" -o "$TMP/$ASSET"; then
    rm -rf "$TMP/asset"
    mkdir -p "$TMP/asset"
    case "$ASSET" in
      *.zip) unzip -q "$TMP/$ASSET" -d "$TMP/asset" ;;
      *.tgz) tar -xzf "$TMP/$ASSET" -C "$TMP/asset" ;;
    esac
    if install_lib "$TMP/asset"; then
      ls -la "$DEST"
      echo "完成：$DEST"
      exit 0
    fi
  fi
done

echo "所有源都没取到 ONNX Runtime 动态库（平台 $PLATFORM）" >&2
exit 1
