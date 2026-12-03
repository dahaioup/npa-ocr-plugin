// ONNX Runtime 会话封装：加载 PP-OCRv6 的检测 / 识别 / 方向分类模型。
//
// 运行时的动态库由插件自带（CI 里用裁剪构建产出 libonnxruntime.so），
// 路径解析链：插件设置 → ORT_DYLIB_PATH → 可执行文件同目录 → 系统库路径。
use anyhow::{bail, Context, Result};
use ort::environment::Environment;
use ort::session::Session;
use ort::value::Tensor;
use std::path::{Path, PathBuf};

use crate::settings::Settings;

/// 已加载的模型集合。
pub struct Engine {
    /// ONNX Runtime 环境
    ///
    /// 保留这个字段是为了让 Environment 活得比所有 Session 久；
    /// 它本身不参与运算，所以标注一下免得被当成死代码删掉。
    #[allow(dead_code)]
    pub env: Environment,
    /// 检测模型
    pub det: Session,
    /// 识别模型
    pub rec: Session,
    /// 方向分类模型（可选）
    pub cls: Option<Session>,
    /// 识别字典（index 0 = blank，末尾是空格）
    pub character: std::sync::Arc<Vec<String>>,
}

impl Engine {
    /// 按设置加载全部模型。
    pub fn load(settings: &Settings) -> Result<Engine> {
        let model_dir = resolve_model_dir(settings)
            .with_context(|| "找不到模型目录；可在插件设置里指定，或用 NPA_OCR_MODEL_DIR 指定")?;
        let det_path = model_dir.join(&settings.det_model);
        let rec_path = model_dir.join(&settings.rec_model);
        let cls_path = if settings.cls_model.trim().is_empty() {
            None
        } else {
            let p = model_dir.join(&settings.cls_model);
            if p.exists() {
                Some(p)
            } else {
                tracing::warn!(path = %p.display(), "方向分类模型不存在，跳过方向纠正");
                None
            }
        };
        let dict_path = model_dir.join(&settings.dict_file);

        let dylib = resolve_ort_dylib(settings)
            .with_context(|| "找不到 libonnxruntime 动态库；可在插件设置里指定，或用 ORT_DYLIB_PATH 指定")?;
        tracing::info!(path = %dylib.display(), "加载 ONNX Runtime");
        let env = ort::init_from(&dylib)
            .with_context(|| format!("加载 ONNX Runtime 失败: {}", dylib.display()))?
            .build()
            .context("创建 ONNX Runtime 环境失败")?;

        let det = build_session(&env, &det_path).context("加载检测模型失败")?;
        let rec = build_session(&env, &rec_path).context("加载识别模型失败")?;
        let cls = match cls_path {
            Some(p) => match build_session(&env, &p) {
                Ok(s) => Some(s),
                Err(e) => {
                    tracing::warn!(error = %e, path = %p.display(), "方向分类模型加载失败，跳过方向纠正");
                    None
                }
            },
            None => None,
        };

        let raw = std::fs::read(&dict_path)
            .with_context(|| format!("读取字典失败: {}", dict_path.display()))?;
        let raw_chars = crate::ops::rec::read_character_file(&raw);
        if raw_chars.is_empty() {
            bail!("字典是空的: {}", dict_path.display());
        }
        let character = std::sync::Arc::new(crate::ops::rec::build_character(&raw_chars));
        tracing::info!(
            det = %det_path.display(),
            rec = %rec_path.display(),
            dict = %dict_path.display(),
            classes = character.len(),
            "模型已就绪"
        );

        Ok(Engine {
            env,
            det,
            rec,
            cls,
            character,
        })
    }

    /// 跑检测模型：输入 CHW 的 BGR 张量，返回概率图（行优先）与宽高。
    pub fn run_det(&mut self, input: &[f32], c: usize, h: usize, w: usize) -> Result<(Vec<f32>, usize, usize)> {
        let tensor = Tensor::from_array((vec![1i64, c as i64, h as i64, w as i64], input.to_vec()))
            .context("构造检测输入张量失败")?;
        let outputs = self
            .det
            .run(ort::inputs!["x" => tensor])
            .context("检测模型推理失败")?;
        let out = outputs[0]
            .try_extract_tensor::<f32>()
            .context("读取检测输出失败")?;
        let shape = out.0.to_vec();
        let data = out.1.to_vec();
        // 期望形状 [1, 1, ph, pw]
        let ph = shape.get(shape.len() - 2).copied().unwrap_or(0) as usize;
        let pw = shape.get(shape.len() - 1).copied().unwrap_or(0) as usize;
        Ok((data, pw, ph))
    }

    /// 跑识别模型：输入 [batch, 3, h, w]，返回 [batch, time, classes] 的扁平数据。
    pub fn run_rec(
        &mut self,
        input: &[f32],
        batch: usize,
        c: usize,
        h: usize,
        w: usize,
    ) -> Result<(Vec<f32>, usize, usize)> {
        let tensor = Tensor::from_array((vec![batch as i64, c as i64, h as i64, w as i64], input.to_vec()))
            .context("构造识别输入张量失败")?;
        let outputs = self
            .rec
            .run(ort::inputs!["x" => tensor])
            .context("识别模型推理失败")?;
        let out = outputs[0].try_extract_tensor::<f32>().context("读取识别输出失败")?;
        let shape = out.0.to_vec();
        let data = out.1.to_vec();
        let classes = shape.last().copied().unwrap_or(0) as usize;
        tracing::debug!(?shape, data_len = data.len(), "rec 输出");
        let time = if shape.len() >= 3 {
            shape[shape.len() - 2] as usize
        } else {
            0
        };
        Ok((data, time, classes))
    }

    /// 跑方向分类模型：输入 CHW 张量，返回 [2] 概率。
    pub fn run_cls(&mut self, input: &[f32], c: usize, h: usize, w: usize) -> Result<Vec<f32>> {
        let session = self.cls.as_mut().context("没有方向分类模型")?;
        let tensor = Tensor::from_array((vec![1i64, c as i64, h as i64, w as i64], input.to_vec()))
            .context("构造方向分类输入张量失败")?;
        let outputs = session
            .run(ort::inputs!["x" => tensor])
            .context("方向分类模型推理失败")?;
        let out = outputs[0].try_extract_tensor::<f32>().context("读取方向分类输出失败")?;
        Ok(out.1.to_vec())
    }
}

fn build_session(env: &Environment, path: &Path) -> Result<Session> {
    let builder = Session::builder(env).context("创建会话构建器失败")?;
    // 裁剪构建里图优化可能被裁掉，失败不致命。
    let mut builder = builder
        .with_intra_threads(1)
        .map_err(|e| e.recover())
        .map_err(|_| anyhow::anyhow!("设置 ONNX Runtime 线程数失败"))?;
    builder
        .commit_from_file(path)
        .with_context(|| format!("打开模型失败: {}", path.display()))
}

/// 模型目录解析链。
pub fn resolve_model_dir(settings: &Settings) -> Result<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    let explicit = settings.model_dir.trim();
    if !explicit.is_empty() {
        candidates.push(PathBuf::from(explicit));
    }
    if let Ok(d) = std::env::var("NPA_OCR_MODEL_DIR") {
        if !d.trim().is_empty() {
            candidates.push(PathBuf::from(d.trim()));
        }
    }
    for dir in data_dirs() {
        candidates.push(dir.join("models"));
        candidates.push(dir.join("plugins").join("ocr").join("models"));
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("models"));
            candidates.push(dir.join("..").join("models"));
        }
    }
    candidates.push(PathBuf::from("models"));
    for c in &candidates {
        if c.is_dir() {
            return Ok(c.clone());
        }
    }
    bail!(
        "没有找到模型目录。候选：{}",
        candidates
            .iter()
            .map(|p| p.display().to_string())
            .collect::<Vec<_>>()
            .join(" / ")
    )
}

/// ONNX Runtime 动态库解析链。
pub fn resolve_ort_dylib(settings: &Settings) -> Result<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    let explicit = settings.ort_dylib.trim();
    if !explicit.is_empty() {
        candidates.push(PathBuf::from(explicit));
    }
    if let Ok(d) = std::env::var("ORT_DYLIB_PATH") {
        if !d.trim().is_empty() {
            candidates.push(PathBuf::from(d.trim()));
        }
    }
    let names: &[&str] = if cfg!(target_os = "windows") {
        &["onnxruntime.dll", "libonnxruntime.dll"]
    } else if cfg!(target_os = "macos") {
        &["libonnxruntime.dylib", "libonnxruntime.1.23.2.dylib"]
    } else {
        &["libonnxruntime.so", "libonnxruntime.so.1.23.2"]
    };
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            for n in names {
                candidates.push(dir.join(n));
            }
            // 发行包里带的是带版本号的 so/dylib（如 libonnxruntime.so.1.23.2），按前缀再扫一遍
            if let Ok(rd) = std::fs::read_dir(dir) {
                let mut found: Vec<PathBuf> = rd
                    .filter_map(|e| e.ok())
                    .filter_map(|e| e.file_name().to_str().map(|n| (n.to_string(), e.path())))
                    .filter(|(n, _)| {
                        n.starts_with("libonnxruntime")
                            && (n.ends_with(".so")
                                || n.contains(".so.")
                                || n.ends_with(".dylib")
                                || n.contains(".dylib"))
                    })
                    .map(|(_, p)| p)
                    .collect();
                found.sort();
                candidates.extend(found);
            }
        }
    }
    for d in ["/usr/lib", "/usr/local/lib", "/usr/lib/aarch64-linux-gnu", "/usr/lib/x86_64-linux-gnu"] {
        for n in names {
            candidates.push(PathBuf::from(d).join(n));
        }
    }
    for c in &candidates {
        if c.is_file() {
            return Ok(c.clone());
        }
    }
    bail!(
        "没有找到 ONNX Runtime 动态库。候选：{}",
        candidates
            .iter()
            .map(|p| p.display().to_string())
            .collect::<Vec<_>>()
            .join(" / ")
    )
}

/// 插件数据目录候选。
fn data_dirs() -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(d) = std::env::var("NPA_DATA_DIR") {
        if !d.trim().is_empty() {
            out.push(PathBuf::from(d.trim()));
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        out.push(PathBuf::from(&home).join(".npa"));
        out.push(PathBuf::from(&home).join(".config").join("npa"));
    }
    if let Ok(app) = std::env::var("XDG_DATA_HOME") {
        if !app.trim().is_empty() {
            out.push(PathBuf::from(app.trim()).join("npa"));
        }
    }
    out
}
