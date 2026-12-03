#!/usr/bin/env bash
# 下载 PP-OCRv6 small 模型与字典。
#
# 模型来自 ModelScope 的 RapidAI/RapidOCR 仓库（GitHub/HF 在部分网络下不可达，
# ModelScope 可达且不需要登录）。版本钉在 v3.10.0，跟 RapidOCR 3.10 的默认配置一致。
#
# 用法：scripts/fetch-models.sh [目标目录]
set -euo pipefail

DEST="${1:-models}"
BASE="https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0"

mkdir -p "$DEST"

fetch() {
  local url="$1" out="$2"
  if [ -s "$out" ]; then
    echo "已存在，跳过：$out"
    return
  fi
  echo "下载 $url"
  curl -fsSL --retry 3 --retry-delay 2 "$url" -o "$out.part"
  mv "$out.part" "$out"
}

# 检测模型（PP-OCRv6 small，9.9MB）
fetch "$BASE/onnx/PP-OCRv6/det/PP-OCRv6_det_small.onnx" "$DEST/PP-OCRv6_det_small.onnx"
# 识别模型（PP-OCRv6 small，21.2MB）
fetch "$BASE/onnx/PP-OCRv6/rec/PP-OCRv6_rec_small.onnx" "$DEST/PP-OCRv6_rec_small.onnx"
# 方向分类（PP-OCRv5 的 LCNet x0.25，输入固定 80x160）
fetch "$BASE/onnx/PP-OCRv5/cls/ch_PP-LCNet_x0_25_textline_ori_cls_mobile.onnx" \
  "$DEST/ch_PP-LCNet_x0_25_textline_ori_cls_mobile.onnx"
# 字典（18707 行；ONNX 模型内部也带了字符集，这个文件是稳妥起见一起发）
fetch "$BASE/paddle/PP-OCRv6/rec/PP-OCRv6_rec_small/ppocrv6_dict.txt" "$DEST/ppocrv6_dict.txt"

ls -la "$DEST"
