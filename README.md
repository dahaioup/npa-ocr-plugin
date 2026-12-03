# npa-ocr —— NPA OCR 插件

屏幕图像文字识别插件。Rust 实现，内嵌 ONNX Runtime + PP-OCRv6 small 模型，
中英文都能识别，返回文字、置信度和文本框坐标。

- **协议**：标准 NPA 插件（stdio JSON-RPC 2.0 + `Content-Length` 分帧），参考 `npa-remote` 插件。
- **端口**：MCP 端点 `http://127.0.0.1:56755/mcp`（只监听本机，由 NPA 代理到 `/plugins/ocr/mcp`）。
- **许可**：MIT OR Apache-2.0。

## 工具

MCP 工具名由 NPA 自动加插件 ID 前缀，实际调用是 `npa-ocr.ocr` / `npa-ocr.detect`。

| 工具 | 作用 | 主要参数 |
| --- | --- | --- |
| `ocr` | 识别整图文字 | `input`（图片路径）、`text_score`、`use_cls`、`cls_thresh`、`det_thresh`、`det_box_thresh`、`det_unclip_ratio`、`det_limit_side_len` |
| `detect` | 只做文本检测 | `input`、`det_*` |

返回：

```json
{
  "count": 3,
  "engine": "PP-OCRv6",
  "text": "Hello OCR 123\n中文识别测试\nNPA OCR Plugin",
  "lines": [
    { "text": "Hello OCR 123", "confidence": 0.987,
      "points": [[33,38],[397,38],[397,95],[33,95]] }
  ]
}
```

`points` 是原图坐标系下的四角点（顺时针，左上、右上、右下、左下），可以直接拿去点屏幕。

## 怎么用

```bash
# 1. 准备模型和 ONNX Runtime
scripts/fetch-models.sh models
scripts/fetch-ort.sh linux-x64 ort

# 2. 构建
cargo build --release

# 3. 自检（会打印识别结果）
NPA_OCR_MODEL_DIR=$PWD/models ORT_DYLIB_PATH=$PWD/ort/libonnxruntime.so.1.23.2 \
  ./target/release/npa-ocr selftest
```

插件模式（被 NPA 拉起时用）：

```bash
./target/release/npa-ocr plugin        # stdio JSON-RPC
./target/release/npa-ocr mcp --port 56755
```

## 模型与运行时

| 文件 | 体积 | 说明 |
| --- | --- | --- |
| `PP-OCRv6_det_small.onnx` | 9.9 MB | 文本检测 |
| `PP-OCRv6_rec_small.onnx` | 21.2 MB | 文字识别（18710 类） |
| `ch_PP-LCNet_x0_25_textline_ori_cls_mobile.onnx` | 1.0 MB | 方向分类（输入固定 80×160） |
| `ppocrv6_dict.txt` | 75 KB | 字符字典 |
| ONNX Runtime 官方预编译 | 16 MB（linux）/ 31 MB（macos） | 运行时动态库 |
| ONNX Runtime 裁剪版 | 约 4–6 MB | `scripts/build-ort-trimmed.sh`，只保留用到的算子 |

打包体积：linux 约 40MB、macos 约 48MB（tar.gz），门禁 60MB。

**为什么用 ONNX Runtime 而不是 tesseract**：中文准确率明显更高（PP-OCRv6 small 官方在多场景评测集上
平均 81.3%），一个模型覆盖中英与 50 种语言，检测框自带坐标，能直接驱动点击。

**为什么裁剪**：官方预编译的 libonnxruntime 里有 16MB（linux）到 31MB（macos）用不到的算子。
ONNX Runtime 官方支持按模型裁剪，`scripts/build-ort-trimmed.sh` 会从这三个模型生成算子清单，
再重新编一份只含这些算子的动态库。插件按「可执行文件同级 → libonnxruntime.so*」的顺序找运行时，
把裁剪版丢进包里即可，代码不用改。

## 版本钉住的原因

- `ort` crate 用 `api-23` 特性：ort-sys 要求运行库版本 ≥ api 号 + 17，即 ≥ 1.23.x。
- ONNX Runtime **1.23.2 是最后一个还提供 macOS x86_64 的版本**（1.31/1.32 只有 arm64）。
- 官方预编译的 linux-aarch64 动态库的 glibc 基线**尚未核实**；麒麟 V10 / UOS 20 是 glibc 2.28，
  如果装载失败，用 `scripts/build-ort-trimmed.sh` 在目标 glibc 上自编一份。

## 目录

```
src/main.rs        三种模式：plugin（stdio）/ mcp / selftest
src/pluginrpc.rs   stdio JSON-RPC：initialize / health / shutdown / settings.*
src/mcp.rs         MCP 端点（Streamable HTTP）
src/tools.rs       工具定义与分发
src/settings.rs    插件设置（plugin.ocr.*）
src/engine.rs      ONNX Runtime 会话与模型/运行时查找
src/ops/det.rs     检测后处理（DB 分割 + unclip + 轮廓）
src/ops/rec.rs     识别解码（CTC）
src/ops/pipeline.rs 完整流水线（预处理 → 检测 → 裁剪 → 方向 → 识别）
src/ops/imgio.rs   图像读写、透视裁剪、张量构造
```
