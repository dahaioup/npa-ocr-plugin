// 工具面：JSON Schema 定义 + 分发。
//
// 同一份定义同时供两条通道使用：
//   - stdio 插件协议（core → 插件，方法名 ocr.xxx）
//   - 本地 MCP 端点（POST /mcp，工具名用短名）
//
// 工具名是短名（ocr / detect）：core 代理插件 MCP 时会按插件 ID 自动加前缀
// （npa-ocr.ocr），插件自己再带 ocr. 前缀就会变成 npa-ocr.ocr.ocr。
use crate::engine::Engine;
use crate::ops;
use crate::settings::Settings;
use anyhow::{bail, Result};
use serde_json::{json, Value};
use std::sync::{Mutex, OnceLock};

/// 一个工具的定义。
#[derive(Clone, Debug)]
pub struct Tool {
    pub name: &'static str,
    pub description: &'static str,
    pub schema: Value,
}

fn schema(props: Value, required: &[&str]) -> Value {
    json!({
        "type": "object",
        "properties": props,
        "required": required,
    })
}

/// 工具清单。
pub fn tools() -> Vec<Tool> {
    vec![
        Tool {
            name: "ocr",
            description: "识别图片里的文字：检测文本框 + 方向纠正 + 逐行识别。返回每行的文字、置信度和四角坐标（原图坐标，顺时针：左上、右上、右下、左下）。",
            schema: schema(
                json!({
                    "input": {"type": "string", "description": "输入图片路径"},
                    "text_score": {"type": "number", "description": "文本置信度阈值，低于此值的行被丢弃，默认 0.5"},
                    "use_cls": {"type": "boolean", "description": "是否做 180° 方向纠正，默认 true"},
                    "cls_thresh": {"type": "number", "description": "方向分类阈值，默认 0.9"},
                    "det_thresh": {"type": "number", "description": "检测二值化阈值，默认 0.3"},
                    "det_box_thresh": {"type": "number", "description": "检测框置信度阈值，默认 0.5"},
                    "det_unclip_ratio": {"type": "number", "description": "检测框扩张系数，默认 1.6"},
                    "det_limit_side_len": {"type": "integer", "description": "检测输入的目标短边长度，默认 736"}
                }),
                &["input"],
            ),
        },
        Tool {
            name: "detect",
            description: "只做文本检测：在图片里找出所有文本框，返回四角坐标和置信度，不做识别。适合先定位再定点识别。",
            schema: schema(
                json!({
                    "input": {"type": "string", "description": "输入图片路径"},
                    "det_thresh": {"type": "number", "description": "检测二值化阈值，默认 0.3"},
                    "det_box_thresh": {"type": "number", "description": "检测框置信度阈值，默认 0.5"},
                    "det_unclip_ratio": {"type": "number", "description": "检测框扩张系数，默认 1.6"},
                    "det_limit_side_len": {"type": "integer", "description": "检测输入的目标短边长度，默认 736"}
                }),
                &["input"],
            ),
        },
    ]
}

pub fn find(name: &str) -> Option<Tool> {
    tools().into_iter().find(|t| t.name == name)
}

/// OCR 参数（来自工具调用）。
#[derive(Clone, Debug, serde::Deserialize)]
pub struct OcrParams {
    pub input: String,
    pub text_score: Option<f32>,
    pub use_cls: Option<bool>,
    pub cls_thresh: Option<f32>,
    pub det_thresh: Option<f32>,
    pub det_box_thresh: Option<f32>,
    pub det_unclip_ratio: Option<f32>,
    pub det_limit_side_len: Option<u32>,
}

/// 只检测的参数。
#[derive(Clone, Debug, serde::Deserialize)]
pub struct DetectParams {
    pub input: String,
    pub det_thresh: Option<f32>,
    pub det_box_thresh: Option<f32>,
    pub det_unclip_ratio: Option<f32>,
    pub det_limit_side_len: Option<u32>,
}

fn parse<T: serde::de::DeserializeOwned>(args: Value) -> Result<T> {
    Ok(serde_json::from_value(args)?)
}

/// 执行一个工具。
pub fn call(name: &str, args: Value) -> Result<Value> {
    match name {
        "ocr" => {
            let p: OcrParams = parse(args)?;
            let out = run_ocr(&p)?;
            Ok(serde_json::to_value(out)?)
        }
        "detect" => {
            let p: DetectParams = parse(args)?;
            let out = run_detect(&p)?;
            Ok(serde_json::to_value(out)?)
        }
        other => bail!("没有这个工具: {other}"),
    }
}

/// 引擎缓存（进程内复用；设置变了会重建）。
type Cache = Mutex<Option<(String, Engine)>>;

fn cache() -> &'static Cache {
    static CACHE: OnceLock<Cache> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(None))
}

/// 设置指纹：模型相关字段变了就重建引擎。
fn fingerprint(s: &Settings) -> String {
    format!(
        "{}|{}|{}|{}|{}|{}",
        s.model_dir, s.det_model, s.rec_model, s.cls_model, s.dict_file, s.ort_dylib
    )
}

/// 取引擎（必要时重建）。
fn with_engine<R>(f: impl FnOnce(&mut Engine, &Settings) -> Result<R>) -> Result<R> {
    let settings = crate::settings::current();
    let fp = fingerprint(&settings);
    let mut guard = cache()
        .lock()
        .map_err(|_| anyhow::anyhow!("引擎缓存锁已中毒"))?;
    let rebuild = match guard.as_ref() {
        Some((k, _)) => k != &fp,
        None => true,
    };
    if rebuild {
        let engine = Engine::load(&settings)?;
        *guard = Some((fp, engine));
    }
    let (fp2, engine) = guard.as_mut().expect("引擎已就绪");
    let _ = fp2;
    f(engine, &settings)
}

/// 识别整图。
pub fn run_ocr(p: &OcrParams) -> Result<Value> {
    let img = ops::imgio::load_rgba(std::path::Path::new(&p.input))?;
    with_engine(|engine, settings| {
        let mut opts = ops::pipeline::OcrOptions {
            det: ops::det::DetOptions {
                thresh: p.det_thresh.unwrap_or(settings.det_thresh),
                box_thresh: p.det_box_thresh.unwrap_or(settings.det_box_thresh),
                unclip_ratio: p.det_unclip_ratio.unwrap_or(settings.det_unclip_ratio),
                ..Default::default()
            },
            use_cls: p.use_cls.unwrap_or(settings.use_cls),
            cls_thresh: p.cls_thresh.unwrap_or(settings.cls_thresh),
            text_score: p.text_score.unwrap_or(settings.text_score),
            min_side_len: 30,
            max_side_len: 2000,
            width_height_ratio: 8.0,
            det_limit_side_len: p.det_limit_side_len.unwrap_or(settings.det_limit_side_len),
        };
        opts.det.max_candidates = 1000;
        opts.det.min_size = 3;

        let lines = ops::pipeline::recognize(engine, &img, &opts)?;
        let text = lines
            .iter()
            .map(|l| l.text.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        Ok(json!({
            "text": text,
            "count": lines.len(),
            "lines": lines,
            "engine": "PP-OCRv6",
        }))
    })
}

/// 只检测。
pub fn run_detect(p: &DetectParams) -> Result<Value> {
    let img = ops::imgio::load_rgba(std::path::Path::new(&p.input))?;
    with_engine(|engine, settings| {
        let mut opts = ops::pipeline::OcrOptions {
            det: ops::det::DetOptions {
                thresh: p.det_thresh.unwrap_or(settings.det_thresh),
                box_thresh: p.det_box_thresh.unwrap_or(settings.det_box_thresh),
                unclip_ratio: p.det_unclip_ratio.unwrap_or(settings.det_unclip_ratio),
                ..Default::default()
            },
            use_cls: false,
            cls_thresh: settings.cls_thresh,
            text_score: settings.text_score,
            min_side_len: 30,
            max_side_len: 2000,
            width_height_ratio: 8.0,
            det_limit_side_len: p.det_limit_side_len.unwrap_or(settings.det_limit_side_len),
        };
        opts.det.max_candidates = 1000;
        opts.det.min_size = 3;

        let boxes = ops::pipeline::detect_boxes(engine, &img, &opts)?;
        Ok(json!({
            "count": boxes.len(),
            "boxes": boxes,
        }))
    })
}
