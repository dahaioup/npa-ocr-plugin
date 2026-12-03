// 整条 OCR 流水线：检测 → 裁剪 → 方向纠正 → 识别。
//
// 口径对齐 RapidOCR 3.10（PP-OCRv6 ONNX）：
//   - 全局预处理：把图缩进 [min_side_len, max_side_len]，再按宽高比上下补黑边
//   - 检测输入：短边放大到 limit_side_len，边长取 32 的倍数
//   - 检测框：先映射回原图坐标，再做透视裁剪
//   - 识别输入：高度固定 48，宽度按整批最长比例算，右侧补零
use anyhow::Result;
use image::RgbaImage;
use serde::Serialize;

use crate::engine::Engine;
use crate::ops::det::{self, DetOptions};
use crate::ops::imgio;
use crate::ops::rec;

/// 识别模型输入高度（PaddleOCR 固定 48）。
const REC_IMG_H: usize = 48;
/// 识别模型输入基准宽度（PaddleOCR 320，对应宽高比 320/48）。
const REC_IMG_W: usize = 320;
/// 方向分类模型输入尺寸（PP-OCRv5 LCNet x0.25 固定 80×160）。
const CLS_IMG_H: usize = 80;
const CLS_IMG_W: usize = 160;

/// 流水线参数。
#[derive(Clone, Debug)]
pub struct OcrOptions {
    pub det: DetOptions,
    /// 是否做 180° 方向纠正
    pub use_cls: bool,
    /// 方向分类置信度阈值
    pub cls_thresh: f32,
    /// 文本置信度阈值
    pub text_score: f32,
    /// 全局预处理：短边下限
    pub min_side_len: u32,
    /// 全局预处理：长边上限
    pub max_side_len: u32,
    /// 垂直文字判定宽高比
    pub width_height_ratio: f32,
    /// 检测输入的目标短边长度
    pub det_limit_side_len: u32,
}

impl Default for OcrOptions {
    fn default() -> Self {
        Self {
            det: DetOptions::default(),
            use_cls: true,
            cls_thresh: 0.9,
            text_score: 0.5,
            min_side_len: 30,
            max_side_len: 2000,
            width_height_ratio: 8.0,
            det_limit_side_len: 736,
        }
    }
}

/// 识别出的一行文字。
#[derive(Clone, Debug, Serialize)]
pub struct TextLine {
    /// 文字内容
    pub text: String,
    /// 识别置信度
    pub confidence: f32,
    /// 文本框四角（原图坐标，顺时针：左上、右上、右下、左下）
    pub points: [[f32; 2]; 4],
}

/// 识别一张图里的所有文字行。
pub fn recognize(engine: &mut Engine, img: &RgbaImage, opts: &OcrOptions) -> Result<Vec<TextLine>> {
    // 字典表先克隆一份（Arc 克隆很便宜），避免与下面的可变借用冲突
    let character = engine.character.clone();

    // 1) 全局预处理
    let pre = imgio::global_preprocess(
        img,
        opts.min_side_len,
        opts.max_side_len,
        opts.width_height_ratio,
    );

    // 2) 检测输入：短边放大到 limit_side_len，边长取 32 的倍数
    let (det_w, det_h) = det_input_size(pre.img.width(), pre.img.height(), opts.det_limit_side_len);
    let det_img = imgio::resize_to(&pre.img, det_w, det_h);
    let (data, _shape) = imgio::to_bgr_chw(&det_img);

    // 3) 检测
    let (prob, prob_w, prob_h) = engine.run_det(&data, 3, det_h as usize, det_w as usize)?;
    let mut boxes = det::postprocess(
        &prob,
        prob_w,
        prob_h,
        pre.img.width() as usize,
        pre.img.height() as usize,
        &opts.det,
    );
    if boxes.is_empty() {
        return Ok(Vec::new());
    }
    // 按行排序（先按 y 分行，行内按 x）—— 对齐 RapidOCR 的 sorted_boxes
    sort_boxes(&mut boxes);

    // 4) 裁剪 + 方向纠正 + 识别
    let mut crops: Vec<(RgbaImage, [[f32; 2]; 4])> = Vec::with_capacity(boxes.len());
    for b in &boxes {
        let mut points = b.points;
        imgio::map_box_to_original(&mut points, &pre);
        let quad = [
            (points[0][0], points[0][1]),
            (points[1][0], points[1][1]),
            (points[2][0], points[2][1]),
            (points[3][0], points[3][1]),
        ];
        let crop_w = dist(quad[0], quad[1]).max(dist(quad[2], quad[3])) as u32;
        let crop_h = dist(quad[0], quad[3]).max(dist(quad[1], quad[2])) as u32;
        if crop_w < 2 || crop_h < 2 {
            continue;
        }
        let mut crop = imgio::warp_quad(img, &quad, crop_w, crop_h);
        // 高宽比 ≥ 1.5 → 竖排文本，转 90°
        if crop.height() as f32 / crop.width() as f32 >= 1.5 {
            crop = rot90(&crop);
        }
        if std::env::var("NPA_OCR_DUMP_CROPS").is_ok() {
            let name = format!("/tmp/ocr_crop_{}.png", crops.len());
            let _ = crop.save(&name);
            tracing::warn!(name = %name, "已导出裁剪图");
        }
        crops.push((crop, points));
    }
    if crops.is_empty() {
        return Ok(Vec::new());
    }

    // 5) 方向纠正
    if opts.use_cls && engine.cls.is_some() {
        for (crop, _) in crops.iter_mut() {
            let resized = imgio::resize_to(crop, CLS_IMG_W as u32, CLS_IMG_H as u32);
            let (data, _shape) = imgio::to_bgr_chw(&resized);
            if let Ok(probs) = engine.run_cls(&data, 3, CLS_IMG_H, CLS_IMG_W) {
                if probs.len() >= 2 {
                    let (idx, p) = if probs[1] > probs[0] {
                        (1usize, probs[1])
                    } else {
                        (0usize, probs[0])
                    };
                    // label_list = ["0", "180"]：索引 1 = 需要翻转
                    if idx == 1 && p >= opts.cls_thresh {
                        *crop = imgio::rotate180(crop);
                    }
                }
            }
        }
    }

    // 6) 识别（按批处理，同批共享宽度）
    let mut out: Vec<TextLine> = Vec::with_capacity(crops.len());
    const BATCH: usize = 6;
    for chunk in crops.chunks(BATCH) {
        let ratios: Vec<f32> = chunk
            .iter()
            .map(|(c, _)| c.width() as f32 / c.height() as f32)
            .collect();
        let max_wh_ratio = ratios
            .iter()
            .copied()
            .fold(REC_IMG_W as f32 / REC_IMG_H as f32, f32::max);
        let img_width = (REC_IMG_H as f32 * max_wh_ratio) as usize;

        let mut batch = Vec::with_capacity(chunk.len() * 3 * REC_IMG_H * img_width);
        let plane = REC_IMG_H * img_width;
        for (crop, _) in chunk.iter() {
            let ratio = crop.width() as f32 / crop.height() as f32;
            let resized_w = ((REC_IMG_H as f32 * ratio).ceil() as usize).min(img_width).max(1);
            let resized = imgio::resize_to(crop, resized_w as u32, REC_IMG_H as u32);
            let (data, _shape) = imgio::to_bgr_chw(&resized);
            // 每个样本 3 个平面，平面宽度固定 img_width，右侧补零（归一化后的 0 = 灰底）
            let mut sample = vec![0f32; 3 * plane];
            let src_plane = REC_IMG_H * resized_w;
            // 逐行拷贝：每行的前 resized_w 列是图像，剩余列补零（宽度必须补在行内，不能整块拼接）
            for ch in 0..3 {
                for row in 0..REC_IMG_H {
                    let src_row = &data[ch * src_plane + row * resized_w
                        ..ch * src_plane + (row + 1) * resized_w];
                    let dst = ch * plane + row * img_width;
                    sample[dst..dst + resized_w].copy_from_slice(src_row);
                }
            }
            batch.extend_from_slice(&sample);
        }

        let (logits, time, classes) =
            engine.run_rec(&batch, chunk.len(), 3, REC_IMG_H, img_width)?;
        for (i, (_crop, points)) in chunk.iter().enumerate() {
            let offset = i * time * classes;
            let slice = &logits[offset..(offset + time * classes).min(logits.len())];
            let r = rec::decode(slice, time, classes, &character);
            tracing::debug!(?r, time, classes, slice_len = slice.len(), "rec 解码");
            if r.text.trim().is_empty() {
                continue;
            }
            if r.confidence < opts.text_score {
                continue;
            }
            out.push(TextLine {
                text: r.text,
                confidence: r.confidence,
                points: *points,
            });
        }
    }

    Ok(out)
}

/// 检测输入尺寸：短边放大到 limit_side_len，边长取 32 的倍数。
fn det_input_size(w: u32, h: u32, limit: u32) -> (u32, u32) {
    let mut ratio = 1.0f32;
    let min_v = w.min(h);
    if min_v > 0 && min_v < limit {
        ratio = if h < w {
            limit as f32 / h as f32
        } else {
            limit as f32 / w as f32
        };
    }
    let rw = ((w as f32 * ratio) as i64).max(1) as u32;
    let rh = ((h as f32 * ratio) as i64).max(1) as u32;
    let r32 = |v: u32| (((v as f32 / 32.0).round() as u32).max(1)) * 32;
    (r32(rw), r32(rh))
}

/// 按行排序：先按 y 分行（相邻框 y 差 ≥ 10 视为换行），行内按 x。
fn sort_boxes(boxes: &mut [det::DetBox]) {
    boxes.sort_by(|a, b| {
        a.points[0][1]
            .partial_cmp(&b.points[0][1])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    // 同一行内按 x 排
    let n = boxes.len();
    let mut line_id = vec![0u32; n];
    for i in 1..n {
        let dy = boxes[i].points[0][1] - boxes[i - 1].points[0][1];
        line_id[i] = line_id[i - 1] + if dy >= 10.0 { 1 } else { 0 };
    }
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&a, &b| {
        let la = line_id[a];
        let lb = line_id[b];
        if la != lb {
            return la.cmp(&lb);
        }
        boxes[a]
            .points[0][0]
            .partial_cmp(&boxes[b].points[0][0])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    // 按新顺序重排
    let mut sorted: Vec<det::DetBox> = Vec::with_capacity(n);
    let mut taken = vec![false; n];
    for &i in &idx {
        if !taken[i] {
            taken[i] = true;
            sorted.push(boxes[i].clone());
        }
    }
    boxes.clone_from_slice(&sorted);
}

fn dist(a: (f32, f32), b: (f32, f32)) -> f32 {
    ((a.0 - b.0).powi(2) + (a.1 - b.1).powi(2)).sqrt()
}

/// 顺时针旋转 90°（等价 numpy.rot90 的一个方向）。
fn rot90(src: &RgbaImage) -> RgbaImage {
    let (w, h) = (src.width(), src.height());
    let mut dst = RgbaImage::new(h, w);
    for y in 0..h {
        for x in 0..w {
            dst.put_pixel(h - 1 - y, x, *src.get_pixel(x, y));
        }
    }
    dst
}

/// 只做检测（不做识别），返回映射回原图的文本框。
pub fn detect_boxes(
    engine: &mut Engine,
    img: &RgbaImage,
    opts: &OcrOptions,
) -> Result<Vec<det::DetBox>> {
    let pre = imgio::global_preprocess(
        img,
        opts.min_side_len,
        opts.max_side_len,
        opts.width_height_ratio,
    );
    let (det_w, det_h) = det_input_size(pre.img.width(), pre.img.height(), opts.det_limit_side_len);
    let det_img = imgio::resize_to(&pre.img, det_w, det_h);
    let (data, _shape) = imgio::to_bgr_chw(&det_img);
    let (prob, prob_w, prob_h) = engine.run_det(&data, 3, det_h as usize, det_w as usize)?;
    let mut boxes = det::postprocess(
        &prob,
        prob_w,
        prob_h,
        pre.img.width() as usize,
        pre.img.height() as usize,
        &opts.det,
    );
    for b in boxes.iter_mut() {
        imgio::map_box_to_original(&mut b.points, &pre);
    }
    sort_boxes(&mut boxes);
    Ok(boxes)
}
