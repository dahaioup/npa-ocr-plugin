// 图像 I/O 与几何：读图、缩放、透视裁剪、方向旋转、CHW 张量构造。
//
// 口径对齐 RapidOCR 3.10（PP-OCRv6 ONNX）：
//   - 缩放用双线性（等价 cv2.INTER_LINEAR）
//   - 通道顺序是 BGR（RapidOCR 用 cv2 读图，没有转 RGB）
//   - 归一化 (x/255 - 0.5) / 0.5
use anyhow::{Context, Result};
use image::{imageops::FilterType, Rgba, RgbaImage};

/// 读一张图（支持 jpeg/png/webp/tiff/gif/bmp，由 image crate 的特性决定）。
pub fn load_rgba(path: &std::path::Path) -> Result<RgbaImage> {
    let img = image::open(path).with_context(|| format!("打开图片失败: {}", path.display()))?;
    Ok(img.to_rgba8())
}

/// 双线性缩放到指定尺寸（等价 cv2.resize 的 INTER_LINEAR）。
pub fn resize_to(src: &RgbaImage, w: u32, h: u32) -> RgbaImage {
    if src.width() == w && src.height() == h {
        return src.clone();
    }
    image::imageops::resize(src, w, h, FilterType::Triangle)
}

/// 旋转 180°。
pub fn rotate180(src: &RgbaImage) -> RgbaImage {
    image::imageops::rotate180(src)
}

/// 把图转成 CHW 的 BGR f32 张量，归一化 (x/255 - 0.5) / 0.5。
/// 返回 (数据, [C, H, W])。
pub fn to_bgr_chw(img: &RgbaImage) -> (Vec<f32>, [usize; 3]) {
    let (w, h) = (img.width() as usize, img.height() as usize);
    let mut out = vec![0f32; 3 * h * w];
    let plane = h * w;
    for (i, p) in img.pixels().enumerate() {
        let [r, g, b, _] = p.0;
        out[i] = (b as f32 / 255.0 - 0.5) / 0.5;
        out[plane + i] = (g as f32 / 255.0 - 0.5) / 0.5;
        out[2 * plane + i] = (r as f32 / 255.0 - 0.5) / 0.5;
    }
    (out, [3, h, w])
}

/// 按四角做透视变换裁剪（等价 cv2.getPerspectiveTransform + warpPerspective，
/// 插值用双线性，边界用复制）。
///
/// `quad` 是原图坐标系里的四个角点，顺序为左上、右上、右下、左下。
pub fn warp_quad(src: &RgbaImage, quad: &[(f32, f32); 4], out_w: u32, out_h: u32) -> RgbaImage {
    let mut dst = RgbaImage::new(out_w, out_h);
    if out_w == 0 || out_h == 0 {
        return dst;
    }
    let Some(h) = homography_dst_to_src(quad, out_w as f32, out_h as f32) else {
        return dst;
    };
    let (sw, sh) = (src.width() as f32, src.height() as f32);
    for y in 0..out_h {
        for x in 0..out_w {
            let px = x as f32 + 0.5;
            let py = y as f32 + 0.5;
            let w = h[6] * px + h[7] * py + h[8];
            if w.abs() < 1e-6 {
                continue;
            }
            let u = (h[0] * px + h[1] * py + h[2]) / w;
            let v = (h[3] * px + h[4] * py + h[5]) / w;
            let c = sample_bilinear(src, u - 0.5, v - 0.5);
            dst.put_pixel(x, y, c);
        }
    }
    let _ = (sw, sh);
    dst
}

/// 双线性采样，越界按边缘复制。
fn sample_bilinear(src: &RgbaImage, x: f32, y: f32) -> Rgba<u8> {
    let w = src.width() as i32;
    let h = src.height() as i32;
    if w == 0 || h == 0 {
        return Rgba([0, 0, 0, 0]);
    }
    let x0 = x.floor() as i32;
    let y0 = y.floor() as i32;
    let fx = x - x.floor();
    let fy = y - y.floor();
    let clamp = |v: i32, m: i32| v.clamp(0, m - 1);
    let x0 = clamp(x0, w);
    let x1 = clamp(x0 + 1, w);
    let y0 = clamp(y0, h);
    let y1 = clamp(y0 + 1, h);
    let p00 = *src.get_pixel(x0 as u32, y0 as u32);
    let p01 = *src.get_pixel(x0 as u32, y1 as u32);
    let p10 = *src.get_pixel(x1 as u32, y0 as u32);
    let p11 = *src.get_pixel(x1 as u32, y1 as u32);
    let lerp = |a: u8, b: u8, t: f32| a as f32 + (b as f32 - a as f32) * t;
    let mut out = [0u8; 4];
    for c in 0..4 {
        let top = lerp(p00[c], p10[c], fx);
        let bottom = lerp(p01[c], p11[c], fx);
        out[c] = lerp(top as u8, bottom as u8, fy).round().clamp(0.0, 255.0) as u8;
    }
    Rgba(out)
}

/// 求 dst 矩形 → src 四角的 3×3 单应矩阵（行优先，h[8] = 1）。
fn homography_dst_to_src(quad: &[(f32, f32); 4], w: f32, h: f32) -> Option<[f32; 9]> {
    // 目标四角：左上、右上、右下、左下。
    let dst = [(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)];
    for (x, y) in dst.iter().chain(quad.iter()) {
        if !x.is_finite() || !y.is_finite() {
            return None;
        }
    }
    // 展开为 8×8 线性方程组
    let mut m = [[0f32; 9]; 8];
    let mut rhs = [0f32; 8];
    for i in 0..4 {
        let (x, y) = dst[i];
        let (u, v) = quad[i];
        let r0 = i * 2;
        let r1 = i * 2 + 1;
        m[r0] = [x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y, 0.0];
        rhs[r0] = u;
        m[r1] = [0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y, 0.0];
        rhs[r1] = v;
    }
    let sol = solve8(&mut m, &mut rhs)?;
    Some([sol[0], sol[1], sol[2], sol[3], sol[4], sol[5], sol[6], sol[7], 1.0])
}

/// 高斯消元解 8×8 线性方程组（增广矩阵 9 列）。
fn solve8(m: &mut [[f32; 9]; 8], rhs: &mut [f32; 8]) -> Option<[f32; 8]> {
    // 注意：rhs 由调用方填好（第 9 列只是占位 0.0，不能覆盖 rhs）
    for col in 0..8 {
        // 选主元
        let mut piv = col;
        for r in col..8 {
            if m[r][col].abs() > m[piv][col].abs() {
                piv = r;
            }
        }
        if m[piv][col].abs() < 1e-9 {
            return None;
        }
        m.swap(col, piv);
        rhs.swap(col, piv);
        let d = m[col][col];
        for k in col..9 {
            m[col][k] /= d;
        }
        rhs[col] /= d;
        for r in 0..8 {
            if r == col {
                continue;
            }
            let f = m[r][col];
            if f == 0.0 {
                continue;
            }
            for k in col..9 {
                m[r][k] -= f * m[col][k];
            }
            rhs[r] -= f * rhs[col];
        }
    }
    Some([
        rhs[0], rhs[1], rhs[2], rhs[3], rhs[4], rhs[5], rhs[6], rhs[7],
    ])
}

/// 全局预处理的结果：缩放比例与上下补边，检测框要按它还原回原图。
#[derive(Clone, Debug)]
pub struct Preprocess {
    /// 处理后的图
    pub img: RgbaImage,
    /// 原图高 / 处理后高
    pub ratio_h: f32,
    /// 原图宽 / 处理后宽
    pub ratio_w: f32,
    /// 上下补的像素数
    pub pad_top: u32,
}

/// 全局预处理：把图缩放进 [min_side_len, max_side_len] 区间，再按需上下补黑边。
///
/// 对齐 RapidOCR 的 `resize_image_within_bounds` + `apply_vertical_padding`。
pub fn global_preprocess(img: &RgbaImage, min_side_len: u32, max_side_len: u32, ratio: f32) -> Preprocess {
    let (w, h) = (img.width(), img.height());
    let mut cur = img.clone();
    let mut ratio_h = 1.0f32;
    let mut ratio_w = 1.0f32;

    // 先缩到最长边以内
    let max_v = w.max(h);
    if max_v > max_side_len {
        let r = if h > w {
            max_side_len as f32 / h as f32
        } else {
            max_side_len as f32 / w as f32
        };
        let rw = (w as f32 * r).round() as u32;
        let rh = (h as f32 * r).round() as u32;
        let (rw, rh) = (round_to_32(rw).max(32), round_to_32(rh).max(32));
        ratio_h = h as f32 / rh as f32;
        ratio_w = w as f32 / rw as f32;
        cur = resize_to(&cur, rw, rh);
    }
    // 再把短边放大到下限
    let (cw, ch) = (cur.width(), cur.height());
    let min_v = cw.min(ch);
    if min_v < min_side_len {
        let r = if ch < cw {
            min_side_len as f32 / ch as f32
        } else {
            min_side_len as f32 / cw as f32
        };
        let rw = (cw as f32 * r).round() as u32;
        let rh = (ch as f32 * r).round() as u32;
        let (rw, rh) = (round_to_32(rw).max(32), round_to_32(rh).max(32));
        ratio_h *= ch as f32 / rh as f32;
        ratio_w *= cw as f32 / rw as f32;
        cur = resize_to(&cur, rw, rh);
    }

    // 上下补边：太扁（宽高比 > ratio）或太矮时补黑边
    let (cw, ch) = (cur.width(), cur.height());
    let mut pad_top = 0u32;
    let use_limit_ratio = cw as f32 / ch as f32 > ratio;
    if ch <= 30 || use_limit_ratio {
        let new_h = ((cw as f32 / ratio).max(30.0) as u32) * 2;
        let padding = (new_h as i64 - ch as i64).unsigned_abs() as u32 / 2;
        pad_top = padding;
        if padding > 0 {
            let mut padded = RgbaImage::new(cw, ch + padding * 2);
            for y in 0..ch {
                for x in 0..cw {
                    padded.put_pixel(x, y + padding, *cur.get_pixel(x, y));
                }
            }
            cur = padded;
        }
    }

    Preprocess {
        img: cur,
        ratio_h,
        ratio_w,
        pad_top,
    }
}

/// 把处理后坐标系里的框映射回原图坐标。
pub fn map_box_to_original(points: &mut [[f32; 2]; 4], p: &Preprocess) {
    for pt in points.iter_mut() {
        pt[1] -= p.pad_top as f32;
        pt[0] *= p.ratio_w;
        pt[1] *= p.ratio_h;
        pt[0] = pt[0].max(0.0);
        pt[1] = pt[1].max(0.0);
    }
}

fn round_to_32(v: u32) -> u32 {
    ((v as f32 / 32.0).round() as u32) * 32
}
