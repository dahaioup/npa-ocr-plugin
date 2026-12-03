// 插件参数：core 侧的「插件设置」页会按 spec() 渲染，值以字符串下发。
use serde_json::{json, Value};
use std::sync::{OnceLock, RwLock};

/// 进程内当前生效的参数（工具层要读，协议层负责写）。
fn current_slot() -> &'static RwLock<Settings> {
    static CURRENT: OnceLock<RwLock<Settings>> = OnceLock::new();
    CURRENT.get_or_init(|| RwLock::new(Settings::default()))
}

/// 读取当前生效的参数。
pub fn current() -> Settings {
    current_slot().read().map(|s| s.clone()).unwrap_or_default()
}

/// 写入当前生效的参数。
pub fn set_current(settings: &Settings) {
    if let Ok(mut slot) = current_slot().write() {
        *slot = settings.clone();
    }
}

/// 当前生效的参数。
#[derive(Clone, Debug)]
pub struct Settings {
    /// 模型目录；空 = 按解析链找（环境变量 NPA_OCR_MODEL_DIR → 插件数据目录 models/ → 可执行文件同目录 models/）
    pub model_dir: String,
    /// 检测模型文件名
    pub det_model: String,
    /// 识别模型文件名
    pub rec_model: String,
    /// 方向分类模型文件名；留空 = 不做 180° 方向纠正
    pub cls_model: String,
    /// 字典文件名（每行一个字符）
    pub dict_file: String,
    /// ONNX Runtime 动态库路径；空 = 自动找（ORT_DYLIB_PATH → 可执行文件同目录 → 系统路径）
    pub ort_dylib: String,
    /// 检测：短边目标长度（小于它就等比放大）
    pub det_limit_side_len: u32,
    /// 检测：二值化阈值
    pub det_thresh: f32,
    /// 检测：框得分阈值
    pub det_box_thresh: f32,
    /// 检测：框外扩比例
    pub det_unclip_ratio: f32,
    /// 方向分类：置信度阈值（低于它认为不需要翻转）
    pub cls_thresh: f32,
    /// 是否做 180° 方向纠正
    pub use_cls: bool,
    /// 文本置信度阈值，低于它的结果丢弃
    pub text_score: f32,
    /// 本地 MCP 端点的监听地址
    pub mcp_bind: String,
    /// 本地 MCP 端点的监听端口
    pub mcp_port: u16,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            model_dir: String::new(),
            det_model: "PP-OCRv6_det_small.onnx".to_string(),
            rec_model: "PP-OCRv6_rec_small.onnx".to_string(),
            cls_model: "ch_PP-LCNet_x0_25_textline_ori_cls_mobile.onnx".to_string(),
            dict_file: "ppocrv6_dict.txt".to_string(),
            ort_dylib: String::new(),
            det_limit_side_len: 736,
            det_thresh: 0.3,
            det_box_thresh: 0.5,
            det_unclip_ratio: 1.6,
            cls_thresh: 0.9,
            use_cls: true,
            text_score: 0.5,
            mcp_bind: std::env::var("NPA_OCR_MCP_BIND").unwrap_or_else(|_| "127.0.0.1".to_string()),
            mcp_port: std::env::var("NPA_OCR_MCP_PORT")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(crate::DEFAULT_MCP_PORT),
        }
    }
}

impl Settings {
    /// 参数声明（对应 core 的 internal/plugin.SettingSpec）。
    pub fn spec() -> Vec<Value> {
        vec![
            json!({
                "key": "model_dir",
                "label": "模型目录",
                "type": "string",
                "default": "",
                "description": "PP-OCR 模型与字典所在目录。留空按解析链找：环境变量 NPA_OCR_MODEL_DIR → 插件数据目录 models/ → 可执行文件同目录 models/。",
                "setting": "plugin.ocr.model_dir",
            }),
            json!({
                "key": "det_model",
                "label": "检测模型",
                "type": "string",
                "default": "PP-OCRv6_det_small.onnx",
                "description": "文本检测模型文件名（相对模型目录）。",
                "setting": "plugin.ocr.det_model",
            }),
            json!({
                "key": "rec_model",
                "label": "识别模型",
                "type": "string",
                "default": "PP-OCRv6_rec_small.onnx",
                "description": "文本识别模型文件名（相对模型目录）。",
                "setting": "plugin.ocr.rec_model",
            }),
            json!({
                "key": "cls_model",
                "label": "方向分类模型",
                "type": "string",
                "default": "ch_PP-LCNet_x0_25_textline_ori_cls_mobile.onnx",
                "description": "180° 方向分类模型文件名。留空 = 不做方向纠正。",
                "setting": "plugin.ocr.cls_model",
            }),
            json!({
                "key": "dict_file",
                "label": "字典文件",
                "type": "string",
                "default": "ppocrv6_dict.txt",
                "description": "识别字典文件名（每行一个字符，相对模型目录）。",
                "setting": "plugin.ocr.dict_file",
            }),
            json!({
                "key": "ort_dylib",
                "label": "ONNX Runtime 库",
                "type": "string",
                "default": "",
                "description": "libonnxruntime 动态库路径。留空按解析链找：环境变量 ORT_DYLIB_PATH → 可执行文件同目录 → 系统库路径。",
                "setting": "plugin.ocr.ort_dylib",
            }),
            json!({
                "key": "det_limit_side_len",
                "label": "检测短边长度",
                "type": "number",
                "default": "736",
                "description": "检测输入的目标短边长度；原图短边小于它就等比放大。改动需要重启插件。",
                "setting": "plugin.ocr.det_limit_side_len",
            }),
            json!({
                "key": "det_thresh",
                "label": "检测二值化阈值",
                "type": "number",
                "default": "0.3",
                "description": "概率图二值化阈值。改动需要重启插件。",
                "setting": "plugin.ocr.det_thresh",
            }),
            json!({
                "key": "det_box_thresh",
                "label": "检测框阈值",
                "type": "number",
                "default": "0.5",
                "description": "文本框得分低于该值的丢弃。改动需要重启插件。",
                "setting": "plugin.ocr.det_box_thresh",
            }),
            json!({
                "key": "det_unclip_ratio",
                "label": "检测框外扩比例",
                "type": "number",
                "default": "1.6",
                "description": "文本框外扩比例（PaddleOCR 的 unclip_ratio）。改动需要重启插件。",
                "setting": "plugin.ocr.det_unclip_ratio",
            }),
            json!({
                "key": "cls_thresh",
                "label": "方向分类阈值",
                "type": "number",
                "default": "0.9",
                "description": "方向分类置信度低于该值时按 0° 处理。改动需要重启插件。",
                "setting": "plugin.ocr.cls_thresh",
            }),
            json!({
                "key": "use_cls",
                "label": "启用方向纠正",
                "type": "boolean",
                "default": "true",
                "description": "是否做 180° 方向纠正。改动需要重启插件。",
                "setting": "plugin.ocr.use_cls",
            }),
            json!({
                "key": "text_score",
                "label": "文本置信度阈值",
                "type": "number",
                "default": "0.5",
                "description": "识别置信度低于该值的文本行丢弃。改动需要重启插件。",
                "setting": "plugin.ocr.text_score",
            }),
            json!({
                "key": "mcp_bind",
                "label": "MCP 监听地址",
                "type": "string",
                "default": "127.0.0.1",
                "description": "本地 MCP 端点的监听地址。默认只监听回环，由 NPA 代理到 /plugins/ocr/mcp。改动需要重启插件。",
                "setting": "plugin.ocr.mcp_bind",
            }),
            json!({
                "key": "mcp_port",
                "label": "MCP 监听端口",
                "type": "number",
                "default": crate::DEFAULT_MCP_PORT.to_string(),
                "description": "本地 MCP 端点的监听端口。改动需要重启插件。",
                "setting": "plugin.ocr.mcp_port",
            }),
        ]
    }

    /// 当前值（core 的 SettingsValues 是 map[string]string）。
    pub fn values(&self) -> Value {
        json!({
            "model_dir": self.model_dir,
            "det_model": self.det_model,
            "rec_model": self.rec_model,
            "cls_model": self.cls_model,
            "dict_file": self.dict_file,
            "ort_dylib": self.ort_dylib,
            "det_limit_side_len": self.det_limit_side_len.to_string(),
            "det_thresh": self.det_thresh.to_string(),
            "det_box_thresh": self.det_box_thresh.to_string(),
            "det_unclip_ratio": self.det_unclip_ratio.to_string(),
            "cls_thresh": self.cls_thresh.to_string(),
            "use_cls": self.use_cls.to_string(),
            "text_score": self.text_score.to_string(),
            "mcp_bind": self.mcp_bind,
            "mcp_port": self.mcp_port.to_string(),
        })
    }

    /// 接收 core 下发的参数变更。
    pub fn apply(&mut self, values: &Value) -> anyhow::Result<()> {
        if let Some(v) = values.get("model_dir").and_then(|v| v.as_str()) {
            self.model_dir = v.trim().to_string();
        }
        if let Some(v) = values.get("det_model").and_then(|v| v.as_str()) {
            self.det_model = v.trim().to_string();
        }
        if let Some(v) = values.get("rec_model").and_then(|v| v.as_str()) {
            self.rec_model = v.trim().to_string();
        }
        if let Some(v) = values.get("cls_model").and_then(|v| v.as_str()) {
            self.cls_model = v.trim().to_string();
        }
        if let Some(v) = values.get("dict_file").and_then(|v| v.as_str()) {
            self.dict_file = v.trim().to_string();
        }
        if let Some(v) = values.get("ort_dylib").and_then(|v| v.as_str()) {
            self.ort_dylib = v.trim().to_string();
        }
        if let Some(v) = values.get("det_limit_side_len").and_then(|v| v.as_str()) {
            if let Ok(n) = v.trim().parse::<u32>() {
                self.det_limit_side_len = n.clamp(32, 4000);
            }
        }
        if let Some(v) = values.get("det_thresh").and_then(|v| v.as_str()) {
            if let Ok(f) = v.trim().parse::<f32>() {
                self.det_thresh = f.clamp(0.0, 1.0);
            }
        }
        if let Some(v) = values.get("det_box_thresh").and_then(|v| v.as_str()) {
            if let Ok(f) = v.trim().parse::<f32>() {
                self.det_box_thresh = f.clamp(0.0, 1.0);
            }
        }
        if let Some(v) = values.get("det_unclip_ratio").and_then(|v| v.as_str()) {
            if let Ok(f) = v.trim().parse::<f32>() {
                self.det_unclip_ratio = f.clamp(0.1, 10.0);
            }
        }
        if let Some(v) = values.get("cls_thresh").and_then(|v| v.as_str()) {
            if let Ok(f) = v.trim().parse::<f32>() {
                self.cls_thresh = f.clamp(0.0, 1.0);
            }
        }
        if let Some(v) = values.get("use_cls").and_then(|v| v.as_str()) {
            self.use_cls = !matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "0" | "false" | "no" | "off"
            );
        }
        if let Some(v) = values.get("text_score").and_then(|v| v.as_str()) {
            if let Ok(f) = v.trim().parse::<f32>() {
                self.text_score = f.clamp(0.0, 1.0);
            }
        }
        if let Some(v) = values.get("mcp_bind").and_then(|v| v.as_str()) {
            let v = v.trim();
            if !v.is_empty() {
                self.mcp_bind = v.to_string();
            }
        }
        if let Some(v) = values.get("mcp_port").and_then(|v| v.as_str()) {
            if let Ok(p) = v.trim().parse::<u16>() {
                self.mcp_port = p;
            }
        }
        Ok(())
    }
}
