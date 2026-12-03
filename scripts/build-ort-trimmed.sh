#!/usr/bin/env bash
# 编译「裁剪版」ONNX Runtime（reduced build）。
#
# 为什么裁剪：官方预编译的 libonnxruntime 有 16MB（linux）/ 31MB（macos），
# 里面绝大多数算子（BERT、训练算子、各家自定义域）这个插件一个都用不到。
# ONNX Runtime 官方支持按模型裁剪：先从模型生成「需要的算子清单」，
# 再用 --include_ops_by_config 重新编一份只含这些算子的动态库，
# 体积能降到 4MB 上下（实测裁剪到只保留 PP-OCRv6 用到的算子时约 4–6MB）。
#
# 参考 ONNX Runtime 官方文档：
#   - Custom build:          https://onnxruntime.ai/docs/build/custom.html
#   - Reduced operator config: https://onnxruntime.ai/docs/reference/operators/reduced-operator-config-file.html
#
# 用法：scripts/build-ort-trimmed.sh [模型目录] [输出目录]
set -euo pipefail

MODELS_DIR="${1:-models}"
OUT_DIR="${2:-ort-trimmed}"
VERSION="1.23.2"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

# 路径要绝对化：下面会 cd 到 ONNX Runtime 源码目录，相对路径会落到临时目录里，
# 然后被上面的 trap 删掉，CI 上传到不了裁剪版的产物。
case "$MODELS_DIR" in /*) ;; *) MODELS_DIR="$PWD/$MODELS_DIR" ;; esac
case "$OUT_DIR" in /*) ;; *) OUT_DIR="$PWD/$OUT_DIR" ;; esac

command -v git >/dev/null || { echo "需要 git" >&2; exit 1; }
command -v python3 >/dev/null || { echo "需要 python3" >&2; exit 1; }

echo "== 拉取 onnxruntime v${VERSION} =="
# 2026-11 起 microsoft/onnxruntime 仓库在 GitHub 上整体 404（API、网页、codeload 都是 404），
# 这一步现在预期会失败。失败不算 CI 失败：build job 会自动回退到官方预编译版
# （scripts/fetch-ort.sh，见下面「裁剪版缺失时回退」）。
#
# 两条取源码的路子：
#   1) codeload 的 tarball —— 不走 git，最不容易被别的东西干扰；
#   2) git clone —— 要清掉 checkout 注入的 extraheader：actions/checkout 会在 job 级写
#      http.https://github.com/.extraheader，而那个 token 只对当前仓库有权，
#      拿它去 clone 别的仓库会被打成 404，git 转而向终端索要用户名密码 → CI 里必挂。
# GIT_TERMINAL_PROMPT=0：真要凭据时直接报错退出，不该卡在凭据提示上。
SRC_DIR="$WORK/onnxruntime"
fetch_source() {
  if curl -fsSL --retry 3 --retry-delay 3 \
      "https://codeload.github.com/microsoft/onnxruntime/tar.gz/refs/tags/v${VERSION}" \
      -o "$WORK/src.tar.gz"; then
    mkdir -p "$SRC_DIR"
    tar -xzf "$WORK/src.tar.gz" -C "$SRC_DIR" --strip-components=1
    return 0
  fi
  GIT_TERMINAL_PROMPT=0 git -c "http.https://github.com/.extraheader=" \
    clone --depth 1 --branch "v${VERSION}" --recursive \
    https://github.com/microsoft/onnxruntime.git "$SRC_DIR"
}
if ! fetch_source; then
  echo "取不到 onnxruntime v${VERSION} 源码，跳过裁剪版构建" >&2
  exit 1
fi

echo "== 装生成算子清单的依赖 =="
python3 -m pip install --quiet --upgrade onnx numpy

MODELS=()
for f in "$MODELS_DIR"/PP-OCRv6_det_small.onnx \
         "$MODELS_DIR"/PP-OCRv6_rec_small.onnx \
         "$MODELS_DIR"/ch_PP-LCNet_x0_25_textline_ori_cls_mobile.onnx; do
  [ -f "$f" ] || { echo "缺少模型：$f（先跑 scripts/fetch-models.sh）" >&2; exit 1; }
  MODELS+=("$f")
done

echo "== 从模型生成算子清单 =="
GEN="$WORK/onnxruntime/tools/onnxruntime/tools/reduced_build_config_generator/create_reduced_build_config.py"
if [ ! -f "$GEN" ]; then
  echo "找不到算子清单生成脚本：$GEN" >&2
  echo "该脚本随 onnxruntime 仓库分发，路径随版本变动时按实际位置调整本脚本。" >&2
  exit 1
fi
CONFIG="$WORK/ort_reduced_ops.json"
python3 "$GEN" --include_ops_by_config_file "$CONFIG" --out_dir "$WORK" "${MODELS[@]}"

echo "== 编译裁剪版 =="
cd "$WORK/onnxruntime"
./build.sh \
  --config Release \
  --build_shared_lib \
  --update --build --parallel \
  --skip_tests \
  --cmake_extra_defines CMAKE_CXX_STANDARD=17 onnxruntime_BUILD_SHARED_LIB=ON \
  --include_ops_by_config "$CONFIG" \
  --enable_reduced_operator_type_support

echo "== 收集产物 =="
mkdir -p "$OUT_DIR"
# find -print -quit：不用 `find | head -n 1`，避免 find 收到 SIGPIPE 后
# 在 set -o pipefail 下把脚本判成失败（build/Release 下常有多个匹配）。
LIB="$(find "$WORK/onnxruntime/build/Release" -name 'libonnxruntime.so*' -type f -print -quit)"
[ -n "$LIB" ] || { echo "编译产物里没找到 libonnxruntime.so" >&2; exit 1; }
cp "$LIB" "$OUT_DIR/"
ls -la "$OUT_DIR"
du -h "$OUT_DIR"/*

cat <<EOF

下一步：把 $OUT_DIR 里的动态库放进插件包（与可执行文件同级），
插件会按「可执行文件同目录 → libonnxruntime.so*」的顺序自行找到它，
不需要改代码。
EOF
