// 自检：拿仓库里那张固定样张跑一遍检测 + 识别。
//
// 样张 tests/fixtures/ocr_sample.png 是白底黑字，含一行 ASCII 与一行中文，
// 用来验证「预处理 → 检测 → 裁剪 → 方向纠正 → 识别」整条链路。
use anyhow::{bail, Result};
use std::path::PathBuf;

use crate::engine::Engine;
use crate::ops::{imgio, pipeline};

/// 找样张：环境变量 → 可执行文件旁 → 当前工作目录。
fn locate_fixture() -> Result<PathBuf> {
    if let Ok(p) = std::env::var("NPA_OCR_FIXTURE") {
        let p = PathBuf::from(p);
        if p.exists() {
            return Ok(p);
        }
    }
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("tests/fixtures/ocr_sample.png"));
            candidates.push(dir.join("../../tests/fixtures/ocr_sample.png"));
            candidates.push(dir.join("ocr_sample.png"));
        }
    }
    candidates.push(PathBuf::from("tests/fixtures/ocr_sample.png"));
    candidates.push(PathBuf::from("ocr_sample.png"));
    for c in candidates {
        if c.exists() {
            return Ok(c);
        }
    }
    bail!("找不到样张 tests/fixtures/ocr_sample.png（可用 NPA_OCR_FIXTURE 指定）")
}

/// 跑一遍自检。
pub fn run() -> Result<()> {
    let fixture = locate_fixture()?;
    println!("样张：{}", fixture.display());

    let settings = crate::settings::Settings::default();
    crate::settings::set_current(&settings);

    let img = imgio::load_rgba(&fixture)?;
    println!("尺寸：{}x{}", img.width(), img.height());

    let mut engine = Engine::load(&settings)?;
    let opts = pipeline::OcrOptions::default();

    // 1) 只检测
    let boxes = pipeline::detect_boxes(&mut engine, &img, &opts)?;
    println!("检测到 {} 个文本框", boxes.len());
    for b in &boxes {
        println!(
            "  框  x={:.0} y={:.0} w={:.0} h={:.0} score={:.3}",
            b.points[0][0],
            b.points[0][1],
            (b.points[1][0] - b.points[0][0]).abs(),
            (b.points[3][1] - b.points[0][1]).abs(),
            b.score
        );
    }

    // 2) 检测 + 识别
    let lines = pipeline::recognize(&mut engine, &img, &opts)?;
    println!("识别到 {} 行", lines.len());
    let mut all = String::new();
    for l in &lines {
        println!("  [{:.3}] {}", l.confidence, l.text);
        all.push_str(&l.text);
        all.push('\n');
    }

    if lines.is_empty() {
        bail!("自检失败：一行都没识别出来");
    }
    if !all.contains("Hello") {
        bail!("自检失败：结果里没有 ASCII 文本 \"Hello\"\n---\n{all}---");
    }
    if !all.contains("中文") {
        println!("警告：结果里没有中文 \"中文\"（模型或字典可能不对）");
    }
    println!("自检通过");
    Ok(())
}
