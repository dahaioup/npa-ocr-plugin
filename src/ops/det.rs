//! DBNet (PP-OCRv6) text-detection post-processing.
//!
//! Faithful Rust port of the Python reference
//! `ch_ppocr_det/utils.py::DBPostProcess` (RapidOCR / PP-OCRv6):
//!
//! ```text
//! prob map --(prob > thresh)--> binary mask
//!          --(optional 2x2 dilation)--> mask
//!          --(8-connected components)--> candidate regions
//!          --(convex hull / Andrew monotone chain)--> hull
//!          --(min-area rect / rotating calipers)--> box
//!          --(mean prob inside the box)--> score   (drop if score < box_thresh)
//!          --(unclip: Minkowski sum with a disc)--> bigger box
//!          --(min-area rect again)--> final box
//!          --(scale to the original image, clip, order clockwise)--> DetBox
//! ```
//!
//! Every place where the Rust code cannot behave exactly like the Python
//! reference is marked with a `DEVIATION:` comment.
//!
//! Coordinate conventions (identical to OpenCV, which the Python reference
//! uses through `cv2`):
//!
//! * the probability map is sampled on the integer lattice, i.e. the sample
//!   of pixel `(x, y)` sits at the coordinate `(x, y)` and `y` grows downwards;
//! * a polygon is rasterised so that pixels lying *on* the polygon boundary
//!   are filled as well (`cv2.fillPoly` behaviour).

use anyhow::Result;
use serde::Serialize;
use std::cmp::Ordering;

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// How the score of a candidate box is computed.
#[allow(dead_code)] // `Slow` is opt-in; the default is `Fast`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScoreMode {
    /// Python `box_score_fast`: the mean of the probability map over the
    /// (rotated) minimum-area rectangle of the region.
    Fast,
    /// Python `box_score_slow`: the mean of the probability map over the
    /// contour polygon of the region itself.
    Slow,
}

impl Default for ScoreMode {
    fn default() -> Self {
        ScoreMode::Fast
    }
}

/// One detected text region: four corners in ORIGINAL image coordinates, clockwise
/// (top-left, top-right, bottom-right, bottom-left).
///
/// DEVIATION (type): the corners are stored as `[[f32; 2]; 4]`, i.e. each
/// corner is an `[x, y]` pair. `src/ops/pipeline.rs` feeds them straight into
/// `imgio::map_box_to_original(&mut [[f32; 2]; 4], ..)` and `TextLine` uses the
/// same layout, so a `[f32; 4]` corner would not compile in the crate.
#[derive(Clone, Debug, Serialize)]
pub struct DetBox {
    /// `[top_left, top_right, bottom_right, bottom_left]`, each `[x, y]`.
    pub points: [[f32; 2]; 4],
    /// Mean probability inside the detection box (computed before the unclip
    /// expansion, exactly like the Python reference).
    pub score: f32,
}

/// Tunables of the DB post-processing.
#[derive(Clone, Debug)]
pub struct DetOptions {
    /// Binarise the probability map with `prob > thresh`.
    pub thresh: f32,
    /// Drop boxes whose score is below this value.
    pub box_thresh: f32,
    /// How much the box is expanded (the pyclipper offset distance is
    /// `area * unclip_ratio / perimeter`).
    pub unclip_ratio: f32,
    /// Upper bound on the number of candidate regions that are considered.
    pub max_candidates: u32,
    /// Dilate the binary mask with a 2x2 structuring element before the
    /// regions are extracted (the Python `use_dilation` switch).
    pub use_dilation: bool,
    /// Minimum side length (in probability-map pixels) of a usable box.
    pub min_size: u32,
    /// How the score of a candidate box is computed.
    pub score_mode: ScoreMode,
}

impl Default for DetOptions {
    fn default() -> Self {
        Self {
            thresh: 0.3,
            box_thresh: 0.5,
            unclip_ratio: 1.6,
            max_candidates: 1000,
            use_dilation: true,
            min_size: 3,
            score_mode: ScoreMode::Fast,
        }
    }
}

/// DB post-processing.
///
/// `prob` is the probability map, row-major, `prob_h` rows x `prob_w` columns
/// (values 0..=1). `orig_w`/`orig_h` are the dimensions of the ORIGINAL image
/// the map was derived from. Returns boxes in original image coordinates.
///
/// The function is total: it never panics. A malformed, empty or inconsistent
/// input yields an empty `Vec` instead.
///
/// DEVIATION (signature): the caller in `src/ops/pipeline.rs` uses the result
/// directly (`let mut boxes = det::postprocess(..); if boxes.is_empty()`), so
/// this returns a plain `Vec<DetBox>`. [`postprocess_checked`] is the same
/// algorithm wrapped in a `Result` for callers that prefer `?`.
pub fn postprocess(
    prob: &[f32],
    prob_w: usize,
    prob_h: usize,
    orig_w: usize,
    orig_h: usize,
    opts: &DetOptions,
) -> Vec<DetBox> {
    if orig_w == 0 || orig_h == 0 {
        return Vec::new();
    }

    // The raw detection boxes, still in probability-map coordinates.
    let raw = match detect(prob, prob_w, prob_h, opts, true) {
        Ok(b) => b,
        Err(_) => return Vec::new(),
    };

    let sx = orig_w as f64 / prob_w as f64;
    let sy = orig_h as f64 / prob_h as f64;

    let mut out: Vec<DetBox> = Vec::with_capacity(raw.len());
    for b in raw {
        // Python `boxes_from_bitmap`:
        //   box[:, 0] = clip(round(box[:, 0] / width  * dest_width),  0, dest_width)
        //   box[:, 1] = clip(round(box[:, 1] / height * dest_height), 0, dest_height)
        let mut scaled = [Point::new(0.0, 0.0); 4];
        for i in 0..4 {
            let x = round_half_even(b.corners[i].x * sx).clamp(0.0, orig_w as f64);
            let y = round_half_even(b.corners[i].y * sy).clamp(0.0, orig_h as f64);
            scaled[i] = Point::new(x, y);
        }

        // Python `filter_det_res` -> `clip_det_res`: order the corners
        // clockwise and clip them into the image.
        let ordered = order_points_clockwise(&scaled);
        let max_x = (orig_w - 1) as f64;
        let max_y = (orig_h - 1) as f64;
        let mut pts = [Point::new(0.0, 0.0); 4];
        for i in 0..4 {
            pts[i] = Point::new(
                ordered[i].x.clamp(0.0, max_x),
                ordered[i].y.clamp(0.0, max_y),
            );
        }

        // Python: `rect_width = int(norm(box[0] - box[1]))` (truncating cast)
        //         `rect_height = int(norm(box[0] - box[3]))`
        let rect_w = pts[0].sub(pts[1]).len();
        let rect_h = pts[0].sub(pts[3]).len();
        if rect_w.trunc() <= 3.0 || rect_h.trunc() <= 3.0 {
            continue;
        }

        out.push(DetBox {
            points: [
                [pts[0].x as f32, pts[0].y as f32],
                [pts[1].x as f32, pts[1].y as f32],
                [pts[2].x as f32, pts[2].y as f32],
                [pts[3].x as f32, pts[3].y as f32],
            ],
            score: b.score,
        });
    }
    out
}

/// The same algorithm as [`postprocess`], but wrapped in a `Result` so that
/// callers can use the `?` operator.
#[allow(dead_code)] // optional convenience wrapper
pub fn postprocess_checked(
    prob: &[f32],
    prob_w: usize,
    prob_h: usize,
    orig_w: usize,
    orig_h: usize,
    opts: &DetOptions,
) -> Result<Vec<DetBox>> {
    Ok(postprocess(prob, prob_w, prob_h, orig_w, orig_h, opts))
}

/// Detection only — a debug helper that returns the *unclipped* boxes.
///
/// The boxes are the minimum-area rectangles of the detected regions, i.e. the
/// state of the pipeline right before the `unclip` step, and their
/// coordinates are still in **probability-map** space (no original-image
/// scaling is applied, because this entry point does not know the original
/// image size).
///
/// Unlike [`postprocess`] the `box_thresh` filter is *not* applied here, so
/// every detected region shows up with its score and can be inspected
/// individually.
#[allow(dead_code)] // debug helper
pub fn detect_only(
    prob: &[f32],
    prob_w: usize,
    prob_h: usize,
    thresh: f32,
) -> Result<Vec<DetBox>> {
    let mut opts = DetOptions::default();
    opts.thresh = thresh;
    opts.box_thresh = 0.0; // keep every region, the caller can filter
    let raw = detect(prob, prob_w, prob_h, &opts, false)?;
    Ok(raw
        .into_iter()
        .map(|b| DetBox {
            points: [
                [b.corners[0].x as f32, b.corners[0].y as f32],
                [b.corners[1].x as f32, b.corners[1].y as f32],
                [b.corners[2].x as f32, b.corners[2].y as f32],
                [b.corners[3].x as f32, b.corners[3].y as f32],
            ],
            score: b.score,
        })
        .collect())
}

// ---------------------------------------------------------------------------
// Core detection (the Python `boxes_from_bitmap` body)
// ---------------------------------------------------------------------------

/// A detection box in probability-map coordinates.
struct RawBox {
    /// Corners ordered `[top_left, top_right, bottom_right, bottom_left]`.
    corners: [Point; 4],
    score: f32,
}

/// Extract the candidate regions and turn them into boxes.
///
/// `with_unclip == false` stops right after the score check (the behaviour of
/// [`detect_only`]), `true` runs the complete Python pipeline including the
/// unclip expansion and the second minimum-area rectangle.
fn detect(
    prob: &[f32],
    prob_w: usize,
    prob_h: usize,
    opts: &DetOptions,
    with_unclip: bool,
) -> Result<Vec<RawBox>> {
    // ---- input guards ------------------------------------------------------
    if prob_w == 0 || prob_h == 0 {
        return Ok(Vec::new());
    }
    let expected = match prob_w.checked_mul(prob_h) {
        Some(n) => n,
        None => return Ok(Vec::new()),
    };
    if expected != prob.len() {
        // DEVIATION: the Python reference would raise an IndexError; we simply
        // refuse to work on a map whose shape does not match its dimensions.
        return Ok(Vec::new());
    }
    if opts.max_candidates == 0 {
        return Ok(Vec::new());
    }

    // ---- binary mask -------------------------------------------------------
    let mut mask: Vec<bool> = Vec::with_capacity(prob.len());
    for &v in prob {
        mask.push(v > opts.thresh); // Python: `pred > thresh`
    }

    // Python: `mask = cv2.dilate(segmentation[0].astype(np.uint8), kernel_2x2)`.
    if opts.use_dilation {
        mask = dilate_2x2(&mask, prob_w, prob_h);
    }

    // ---- candidate regions (8-connected components of the mask) ------------
    //
    // DEVIATION: the Python reference uses `cv2.findContours(RETR_LIST)`,
    // which also returns the boundary of every *hole* inside a region. We only
    // consider the outer connected components, so a hole does not produce an
    // extra (usually low-scoring) box. The regions themselves are identical.
    let mut visited = vec![false; prob.len()];
    let mut stack: Vec<usize> = Vec::new();
    let mut region: Vec<usize> = Vec::new();
    let mut boxes: Vec<RawBox> = Vec::new();
    let mut candidates: u32 = 0;

    'outer: for y in 0..prob_h {
        for x in 0..prob_w {
            let idx = y * prob_w + x;
            if visited[idx] || !mask[idx] {
                continue;
            }

            // BFS over the 8-connected component; the pixel indices are
            // collected directly, no intermediate label image is needed.
            region.clear();
            stack.clear();
            stack.push(idx);
            visited[idx] = true;
            let mut min_x = x;
            let mut max_x = x;
            let mut min_y = y;
            let mut max_y = y;

            while let Some(cur) = stack.pop() {
                let cx = cur % prob_w;
                let cy = cur / prob_w;
                region.push(cur);
                if cx < min_x {
                    min_x = cx;
                }
                if cx > max_x {
                    max_x = cx;
                }
                if cy < min_y {
                    min_y = cy;
                }
                if cy > max_y {
                    max_y = cy;
                }

                let y0 = cy.saturating_sub(1);
                let y1 = (cy + 1).min(prob_h - 1);
                let x0 = cx.saturating_sub(1);
                let x1 = (cx + 1).min(prob_w - 1);
                for ny in y0..=y1 {
                    for nx in x0..=x1 {
                        let nidx = ny * prob_w + nx;
                        if visited[nidx] || !mask[nidx] {
                            continue;
                        }
                        visited[nidx] = true;
                        stack.push(nidx);
                    }
                }
            }

            candidates += 1;
            if let Some(b) = finish_region(
                &region,
                (min_x, min_y, max_x, max_y),
                prob,
                prob_w,
                prob_h,
                opts,
                with_unclip,
            ) {
                boxes.push(b);
            }

            if candidates >= opts.max_candidates {
                break 'outer;
            }
        }
    }

    // DEVIATION: the Python reference sorts the boxes by line afterwards
    // (`TextDetector.sorted_boxes`); that ordering belongs to the detection
    // *pipeline*, not to the post-processing itself, so the boxes are returned
    // in raster order of their regions.
    Ok(boxes)
}

/// Process one candidate region (the Python `boxes_from_bitmap` body).
fn finish_region(
    region: &[usize],
    bbox: (usize, usize, usize, usize),
    prob: &[f32],
    prob_w: usize,
    prob_h: usize,
    opts: &DetOptions,
    with_unclip: bool,
) -> Option<RawBox> {
    let (min_x, min_y, max_x, max_y) = bbox;
    let bbox_w = max_x - min_x + 1;
    let bbox_h = max_y - min_y + 1;

    // DEVIATION: the Python reference has no explicit region size filter, but
    // its `sside < min_size` test on the minimum-area rectangle already
    // rejects every region that is thinner than `min_size` on either side
    // (a rectangle's short side can never exceed the bounding box's short
    // side). We apply the cheap bounding-box test up-front.
    if bbox_w < opts.min_size as usize || bbox_h < opts.min_size as usize {
        return None;
    }
    if region.len() < 3 {
        // A degenerate region (1-2 pixels) has a zero-area minimum-area
        // rectangle, whose short side is 0 -> rejected by `min_size` as well.
        return None;
    }

    // ---- minimum-area rectangle of the region ------------------------------
    let points: Vec<Point> = region
        .iter()
        .map(|&i| Point::new((i % prob_w) as f64, (i / prob_w) as f64))
        .collect();
    let hull = convex_hull(&points);
    let mini = min_area_rect(&hull)?;
    if mini.short_side < opts.min_size as f64 {
        return None; // Python: `if sside < self.min_size: continue`
    }

    // ---- score --------------------------------------------------------------
    let score = match opts.score_mode {
        // Python `box_score_fast`: the mean of the probability map over the
        // polygon of the minimum-area rectangle.
        ScoreMode::Fast => box_score_fast(prob, prob_w, prob_h, &mini.corners),
        // Python `box_score_slow`: the mean over the contour polygon of the
        // region. DEVIATION: we use the region pixels themselves, which is
        // what `cv2.fillPoly` of the region contour covers (holes are not
        // filled by `cv2.findContours`, so this matches the reference).
        ScoreMode::Slow => {
            let mut sum = 0.0f64;
            for &i in region {
                sum += prob[i] as f64;
            }
            (sum / region.len() as f64) as f32
        }
    };
    if (score as f64) < opts.box_thresh as f64 {
        return None; // Python: `if self.box_thresh > score: continue`
    }

    // ---- unclip -------------------------------------------------------------
    let corners = if with_unclip {
        let expanded = unclip(&mini.corners, opts.unclip_ratio as f64);
        let hull2 = convex_hull(&expanded);
        let mini2 = min_area_rect(&hull2)?;
        if mini2.short_side < (opts.min_size.saturating_add(2)) as f64 {
            return None; // Python: `if sside < self.min_size + 2: continue`
        }
        mini2.corners
    } else {
        mini.corners
    };

    Some(RawBox { corners, score })
}

// ---------------------------------------------------------------------------
// Geometry helpers
// ---------------------------------------------------------------------------

/// A point in probability-map coordinates (pixels, `y` grows downwards).
#[derive(Clone, Copy, Debug)]
struct Point {
    x: f64,
    y: f64,
}

impl Point {
    fn new(x: f64, y: f64) -> Self {
        Point { x, y }
    }

    fn sub(self, o: Point) -> Point {
        Point::new(self.x - o.x, self.y - o.y)
    }

    fn add(self, o: Point) -> Point {
        Point::new(self.x + o.x, self.y + o.y)
    }

    fn mul(self, k: f64) -> Point {
        Point::new(self.x * k, self.y * k)
    }

    fn len(self) -> f64 {
        (self.x * self.x + self.y * self.y).sqrt()
    }
}

/// A minimum-area enclosing rectangle.
struct MiniBox {
    /// Corners ordered `[top_left, top_right, bottom_right, bottom_left]`.
    corners: [Point; 4],
    /// Length of the shorter side (Python: `min(bounding_box[1])`).
    short_side: f64,
}

/// Cross product of `(b - a)` and `(c - a)`.
fn cross(a: Point, b: Point, c: Point) -> f64 {
    (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)
}

/// Dilate a binary mask with a 2x2 structuring element.
///
/// DEVIATION (behaviour, not a limitation): OpenCV anchors a structuring
/// element at `(w / 2, h / 2)`, which is `(1, 1)` for a 2x2 kernel. The
/// dilation therefore grows the mask by one pixel to the right and downwards
/// while keeping the original pixels. We reproduce exactly that, instead of
/// the symmetric dilation a 2x2 kernel might suggest.
fn dilate_2x2(mask: &[bool], w: usize, h: usize) -> Vec<bool> {
    let mut out = vec![false; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut v = mask[y * w + x];
            if x > 0 {
                v |= mask[y * w + x - 1];
            }
            if y > 0 {
                v |= mask[(y - 1) * w + x];
            }
            if x > 0 && y > 0 {
                v |= mask[(y - 1) * w + x - 1];
            }
            out[y * w + x] = v;
        }
    }
    out
}

/// Andrew's monotone chain convex hull.
///
/// DEVIATION: `cv2.convexHull` returns the hull without interior collinear
/// points as well, which is what the `cross <= 0` popping below reproduces.
fn convex_hull(points: &[Point]) -> Vec<Point> {
    let mut pts: Vec<Point> = points.to_vec();
    pts.sort_by(|a, b| {
        a.x.partial_cmp(&b.x)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.y.partial_cmp(&b.y).unwrap_or(Ordering::Equal))
    });
    pts.dedup_by(|a, b| a.x == b.x && a.y == b.y);
    if pts.len() < 3 {
        return pts;
    }

    let mut lower: Vec<Point> = Vec::with_capacity(pts.len());
    for &p in &pts {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 0.0 {
            lower.pop();
        }
        lower.push(p);
    }
    let mut upper: Vec<Point> = Vec::with_capacity(pts.len());
    for &p in pts.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 0.0 {
            upper.pop();
        }
        upper.push(p);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

/// Minimum-area enclosing rectangle (rotating calipers over the hull edges).
///
/// DEVIATION: `cv2.minAreaRect` + `cv2.boxPoints` are replaced by an explicit
/// implementation: for every hull edge the hull is rotated so that the edge
/// becomes axis-aligned, the bounding box in that frame is the candidate
/// rectangle, and the candidate with the smallest area wins. The corner
/// ordering follows the Python `get_mini_boxes` (sort by `x`, then pick the
/// top/bottom point of the left and of the right pair).
fn min_area_rect(hull: &[Point]) -> Option<MiniBox> {
    if hull.len() < 3 {
        return None;
    }

    let mut best: Option<(f64, [Point; 4], f64, f64)> = None;
    for i in 0..hull.len() {
        let p0 = hull[i];
        let p1 = hull[(i + 1) % hull.len()];
        let edge = p1.sub(p0);
        if edge.len() <= 0.0 {
            continue;
        }
        let theta = edge.y.atan2(edge.x);
        let (c, s) = (theta.cos(), theta.sin());

        let (mut min_x, mut max_x) = (f64::MAX, f64::MIN);
        let (mut min_y, mut max_y) = (f64::MAX, f64::MIN);
        for p in hull {
            let d = p.sub(p0);
            let xr = d.x * c + d.y * s;
            let yr = -d.x * s + d.y * c;
            if xr < min_x {
                min_x = xr;
            }
            if xr > max_x {
                max_x = xr;
            }
            if yr < min_y {
                min_y = yr;
            }
            if yr > max_y {
                max_y = yr;
            }
        }

        let w = max_x - min_x;
        let h = max_y - min_y;
        let area = w * h;
        if best.map_or(true, |b| area < b.0) {
            // Rotate the candidate rectangle back into the original frame.
            let to_world = |xr: f64, yr: f64| -> Point {
                p0.add(Point::new(xr * c - yr * s, xr * s + yr * c))
            };
            let corners = [
                to_world(min_x, min_y),
                to_world(max_x, min_y),
                to_world(max_x, max_y),
                to_world(min_x, max_y),
            ];
            best = Some((area, corners, w, h));
        }
    }

    let (_area, corners, w, h) = best?;
    Some(MiniBox {
        corners: order_mini_box(corners),
        short_side: w.min(h),
    })
}

/// Order the four corners of a rectangle the way the Python
/// `DBPostProcess.get_mini_boxes` does: sort by `x` (stable), then take the
/// upper point of the left pair and of the right pair.
fn order_mini_box(pts: [Point; 4]) -> [Point; 4] {
    let mut idx = [0usize, 1, 2, 3];
    idx.sort_by(|&a, &b| {
        pts[a]
            .x
            .partial_cmp(&pts[b].x)
            .unwrap_or(Ordering::Equal)
    });
    let sorted = [pts[idx[0]], pts[idx[1]], pts[idx[2]], pts[idx[3]]];

    let (i1, i4) = if sorted[1].y > sorted[0].y { (0, 1) } else { (1, 0) };
    let (i2, i3) = if sorted[3].y > sorted[2].y { (2, 3) } else { (3, 2) };
    [sorted[i1], sorted[i2], sorted[i3], sorted[i4]]
}

/// Order the corners clockwise (top-left, top-right, bottom-right, bottom-left).
///
/// Python: `DBPostProcess.order_points_clockwise`.
fn order_points_clockwise(pts: &[Point; 4]) -> [Point; 4] {
    let mut idx = [0usize, 1, 2, 3];
    idx.sort_by(|&a, &b| {
        pts[a]
            .x
            .partial_cmp(&pts[b].x)
            .unwrap_or(Ordering::Equal)
    });
    let mut left = [idx[0], idx[1]];
    let mut right = [idx[2], idx[3]];
    left.sort_by(|&a, &b| {
        pts[a]
            .y
            .partial_cmp(&pts[b].y)
            .unwrap_or(Ordering::Equal)
    });
    right.sort_by(|&a, &b| {
        pts[a]
            .y
            .partial_cmp(&pts[b].y)
            .unwrap_or(Ordering::Equal)
    });
    // left = [tl, bl], right = [tr, br]
    [pts[left[0]], pts[right[0]], pts[right[1]], pts[left[1]]]
}

/// Signed area of a polygon (shoelace formula).
fn polygon_area(poly: &[Point]) -> f64 {
    if poly.len() < 3 {
        return 0.0;
    }
    let mut acc = 0.0;
    for i in 0..poly.len() {
        let p = poly[i];
        let q = poly[(i + 1) % poly.len()];
        acc += p.x * q.y - q.x * p.y;
    }
    (acc / 2.0).abs()
}

/// Perimeter of a closed polygon.
fn polygon_perimeter(poly: &[Point]) -> f64 {
    if poly.len() < 2 {
        return 0.0;
    }
    let mut acc = 0.0;
    for i in 0..poly.len() {
        acc += poly[i].sub(poly[(i + 1) % poly.len()]).len();
    }
    acc
}

/// Expand a rectangle the way `pyclipper` with `JT_ROUND` does.
///
/// DEVIATION: `pyclipper` is not available in Rust. A round-joined offset of a
/// rectangle by the distance `d` is the Minkowski sum of the rectangle with a
/// disc of radius `d`, i.e. a rounded rectangle: the rectangle grown by `d` on
/// every side with corners rounded by radius `d`. We generate that outline as
/// a polyline (straight edges implicitly closed by the arc endpoints, plus a
/// circular arc per corner) and let the caller take its convex hull, which is
/// what `cv2.minAreaRect` does internally as well.
fn unclip(rect: &[Point; 4], ratio: f64) -> Vec<Point> {
    const ARC_SEGMENTS: usize = 8;

    let area = polygon_area(rect);
    let perimeter = polygon_perimeter(rect);
    if area <= 0.0 || perimeter <= 0.0 || ratio <= 0.0 {
        return rect.to_vec();
    }
    // Python: `distance = poly.area * unclip_ratio / poly.length`.
    let distance = area * ratio / perimeter;
    if distance <= 0.0 {
        return rect.to_vec();
    }

    // Local frame: `u` runs along the top edge, `v` along the left edge.
    let c0 = rect[0];
    let c1 = rect[1];
    let c2 = rect[2];
    let c3 = rect[3];
    let top = c1.sub(c0);
    let top_len = top.len();
    if top_len <= 0.0 {
        return rect.to_vec();
    }
    let u = top.mul(1.0 / top_len);
    let side = c3.sub(c0);
    let side_len = side.len();
    if side_len <= 0.0 {
        return rect.to_vec();
    }
    let v = side.mul(1.0 / side_len);

    let centre = c0.add(c2).mul(0.5);
    let half_w = top_len * 0.5;
    let half_h = side_len * 0.5;

    let mut outline: Vec<Point> = Vec::with_capacity(4 * (ARC_SEGMENTS + 1));
    for (sx, sy) in [(-1.0f64, -1.0f64), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
        let cx = sx * half_w;
        let cy = sy * half_h;
        // The arc of a corner spans the 90 degrees between its two outward
        // normals, centred on the direction of the corner itself.
        let mid = sy.atan2(sx);
        let a0 = mid - std::f64::consts::FRAC_PI_4;
        let a1 = mid + std::f64::consts::FRAC_PI_4;
        for i in 0..=ARC_SEGMENTS {
            let t = i as f64 / ARC_SEGMENTS as f64;
            let angle = a0 + (a1 - a0) * t;
            let lx = cx + distance * angle.cos();
            let ly = cy + distance * angle.sin();
            outline.push(centre.add(u.mul(lx)).add(v.mul(ly)));
        }
    }
    outline
}

/// Is the point inside the polygon (boundary counts as inside)?
///
/// The polygon boundary is treated as inside so that the result matches
/// `cv2.fillPoly`, which fills the pixels lying on the polygon outline too.
fn point_in_polygon(p: Point, poly: &[Point]) -> bool {
    const EPS: f64 = 1e-9;
    if poly.len() < 3 {
        return false;
    }
    let mut inside = false;
    for i in 0..poly.len() {
        let a = poly[i];
        let b = poly[(i + 1) % poly.len()];
        let ab = b.sub(a);
        let ap = p.sub(a);
        let len2 = ab.x * ab.x + ab.y * ab.y;
        if len2 > 0.0 {
            let t = (ap.x * ab.x + ap.y * ab.y) / len2;
            if t >= -EPS && t <= 1.0 + EPS {
                let cr = ab.x * ap.y - ab.y * ap.x;
                if (cr * cr / len2).sqrt() <= EPS {
                    return true; // exactly on the edge
                }
            }
        }
        // Crossing-number test (half-open rule in `y`).
        if (a.y > p.y) != (b.y > p.y) {
            let x_int = a.x + (p.y - a.y) * (b.x - a.x) / (b.y - a.y);
            if p.x < x_int {
                inside = !inside;
            }
        }
    }
    inside
}

/// Mean of the probability map over the polygon.
///
/// Python: `DBPostProcess.box_score_fast` (`cv2.fillPoly` + `cv2.mean`).
fn box_score_fast(prob: &[f32], prob_w: usize, prob_h: usize, poly: &[Point; 4]) -> f32 {
    let mut min_x = f64::MAX;
    let mut max_x = f64::MIN;
    let mut min_y = f64::MAX;
    let mut max_y = f64::MIN;
    for p in poly.iter() {
        min_x = min_x.min(p.x);
        max_x = max_x.max(p.x);
        min_y = min_y.min(p.y);
        max_y = max_y.max(p.y);
    }
    if !(min_x.is_finite() && max_x.is_finite() && min_y.is_finite() && max_y.is_finite()) {
        return 0.0;
    }

    // Clip the bounding box to the map, like the Python reference does.
    let x0 = (min_x.floor() as i64).clamp(0, prob_w as i64 - 1) as usize;
    let x1 = (max_x.ceil() as i64).clamp(0, prob_w as i64 - 1) as usize;
    let y0 = (min_y.floor() as i64).clamp(0, prob_h as i64 - 1) as usize;
    let y1 = (max_y.ceil() as i64).clamp(0, prob_h as i64 - 1) as usize;
    if x1 < x0 || y1 < y0 {
        return 0.0;
    }

    let mut sum = 0.0f64;
    let mut count = 0u64;
    for y in y0..=y1 {
        let row = y * prob_w;
        for x in x0..=x1 {
            // The sample of pixel (x, y) sits at (x, y) in this coordinate
            // system, exactly like OpenCV rasterises a polygon.
            if point_in_polygon(Point::new(x as f64, y as f64), poly) {
                sum += prob[row + x] as f64;
                count += 1;
            }
        }
    }
    if count == 0 {
        0.0
    } else {
        (sum / count as f64) as f32
    }
}

/// Round half to even, like `numpy.round`.
fn round_half_even(v: f64) -> f64 {
    if !v.is_finite() {
        return v;
    }
    let floor = v.floor();
    let diff = v - floor;
    if diff > 0.5 {
        floor + 1.0
    } else if diff < 0.5 {
        floor
    } else if (floor as i64) % 2 == 0 {
        floor
    } else {
        floor + 1.0
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a probability map of `w` x `h` with rectangles of value 1.0.
    fn map_with_rects(w: usize, h: usize, rects: &[(usize, usize, usize, usize)]) -> Vec<f32> {
        let mut prob = vec![0.0f32; w * h];
        for &(r0, r1, c0, c1) in rects {
            for r in r0..r1 {
                for c in c0..c1 {
                    prob[r * w + c] = 1.0;
                }
            }
        }
        prob
    }

    fn opts() -> DetOptions {
        DetOptions::default()
    }

    #[test]
    fn single_rectangle_is_detected_and_expanded() {
        let (w, h) = (200usize, 100usize);
        // rectangle at rows 20..40, cols 30..100
        let prob = map_with_rects(w, h, &[(20, 40, 30, 100)]);

        let boxes = postprocess(&prob, w, h, w, h, &opts());
        assert_eq!(boxes.len(), 1, "expected exactly one box, got {boxes:?}");

        let b = &boxes[0];
        // The dilated mask covers cols 30..=100 and rows 20..=40, i.e. the
        // minimum-area rectangle is 70 x 20 -> the unclip distance is
        // area * 1.6 / perimeter = 1400 * 1.6 / 180 = 12.444.
        let (x0, y0, x1, y1) = (18.0f32, 8.0f32, 112.0f32, 52.0f32);
        assert!((b.points[0][0] - x0).abs() <= 1.0, "tl.x = {}", b.points[0][0]);
        assert!((b.points[0][1] - y0).abs() <= 1.0, "tl.y = {}", b.points[0][1]);
        assert!((b.points[2][0] - x1).abs() <= 1.0, "br.x = {}", b.points[2][0]);
        assert!((b.points[2][1] - y1).abs() <= 1.0, "br.y = {}", b.points[2][1]);

        // The box must contain the original rectangle.
        assert!(b.points[0][0] <= 30.0 && b.points[2][0] >= 99.0);
        assert!(b.points[0][1] <= 20.0 && b.points[2][1] >= 39.0);

        // The score is the mean probability inside the (dilated) rectangle:
        // 1400 pixels with 1.0 out of 71 * 21 = 1491 covered pixels.
        assert!(b.score > 0.93 && b.score < 0.95, "score = {}", b.score);
    }

    #[test]
    fn single_rectangle_without_dilation() {
        let (w, h) = (200usize, 100usize);
        let prob = map_with_rects(w, h, &[(20, 40, 30, 100)]);

        let mut o = opts();
        o.use_dilation = false;
        let boxes = postprocess(&prob, w, h, w, h, &o);
        assert_eq!(boxes.len(), 1, "expected exactly one box, got {boxes:?}");

        let b = &boxes[0];
        // Rectangle 70 x 20 pixels -> geometric extent 69 x 19 ->
        // distance = 1311 * 1.6 / 176 = 11.918.
        assert!((b.points[0][0] - 18.0).abs() <= 1.0, "tl.x = {}", b.points[0][0]);
        assert!((b.points[0][1] - 8.0).abs() <= 1.0, "tl.y = {}", b.points[0][1]);
        assert!((b.points[2][0] - 111.0).abs() <= 1.0, "br.x = {}", b.points[2][0]);
        assert!((b.points[2][1] - 51.0).abs() <= 1.0, "br.y = {}", b.points[2][1]);

        // Without dilation the rectangle is covered by 1.0 pixels only.
        assert!((b.score - 1.0).abs() < 1e-5, "score = {}", b.score);
    }

    #[test]
    fn two_rectangles_give_two_boxes() {
        let (w, h) = (200usize, 100usize);
        let prob = map_with_rects(w, h, &[(10, 30, 10, 50), (50, 70, 100, 160)]);

        let boxes = postprocess(&prob, w, h, w, h, &opts());
        assert_eq!(boxes.len(), 2, "expected two boxes, got {boxes:?}");

        // Both boxes must contain their rectangle.
        for b in &boxes {
            let xs: Vec<f32> = b.points.iter().map(|p| p[0]).collect();
            let ys: Vec<f32> = b.points.iter().map(|p| p[1]).collect();
            let (min_x, max_x) = (xs.iter().cloned().fold(f32::MAX, f32::min), xs.iter().cloned().fold(f32::MIN, f32::max));
            let (min_y, max_y) = (ys.iter().cloned().fold(f32::MAX, f32::min), ys.iter().cloned().fold(f32::MIN, f32::max));
            let inside = |x0: f32, x1: f32, y0: f32, y1: f32| {
                min_x <= x0 && max_x >= x1 && min_y <= y0 && max_y >= y1
            };
            assert!(
                inside(10.0, 49.0, 10.0, 29.0) || inside(100.0, 159.0, 50.0, 69.0),
                "box {b:?} does not contain its rectangle"
            );
            assert!(b.score > 0.9, "score = {}", b.score);
        }
    }

    #[test]
    fn all_zero_map_gives_no_boxes() {
        let (w, h) = (64usize, 32usize);
        let prob = vec![0.0f32; w * h];
        let boxes = postprocess(&prob, w, h, w, h, &opts());
        assert!(boxes.is_empty());
    }

    #[test]
    fn empty_map_gives_no_boxes() {
        let boxes = postprocess(&[], 0, 0, 100, 100, &opts());
        assert!(boxes.is_empty());
    }

    #[test]
    fn mismatched_length_gives_no_boxes() {
        let (w, h) = (64usize, 32usize);
        let prob = vec![0.5f32; w * h - 3];
        let boxes = postprocess(&prob, w, h, w, h, &opts());
        assert!(boxes.is_empty());
    }

    #[test]
    fn tiny_regions_are_dropped() {
        let (w, h) = (64usize, 64usize);
        // A 2x2 blob is far below `min_size` (3) on both sides.
        let prob = map_with_rects(w, h, &[(10, 12, 10, 12)]);
        let boxes = postprocess(&prob, w, h, w, h, &opts());
        assert!(boxes.is_empty());
    }

    #[test]
    fn detect_only_returns_the_unclipped_rect() {
        let (w, h) = (200usize, 100usize);
        let prob = map_with_rects(w, h, &[(20, 40, 30, 100)]);

        let mut o = opts();
        o.use_dilation = false;
        let mut raw = detect(&prob, w, h, &o, false).expect("detect");
        raw.sort_by(|a, b| {
            a.corners[0]
                .x
                .partial_cmp(&b.corners[0].x)
                .unwrap_or(Ordering::Equal)
        });
        assert_eq!(raw.len(), 1);
        // The minimum-area rectangle of the region itself: cols 30..=99,
        // rows 20..=39 (no unclip expansion).
        assert!((raw[0].corners[0].x - 30.0).abs() < 1e-6);
        assert!((raw[0].corners[0].y - 20.0).abs() < 1e-6);
        assert!((raw[0].corners[2].x - 99.0).abs() < 1e-6);
        assert!((raw[0].corners[2].y - 39.0).abs() < 1e-6);

        // The public helper agrees with the internal one. It uses the default
        // options, i.e. the 2x2 dilation is applied: the rectangle grows to
        // cols 30..=100 and rows 20..=40.
        let pub_boxes = detect_only(&prob, w, h, 0.3).expect("detect_only");
        assert_eq!(pub_boxes.len(), 1);
        assert!((pub_boxes[0].points[0][0] - 30.0).abs() < 1e-6);
        assert!((pub_boxes[0].points[0][1] - 20.0).abs() < 1e-6);
        assert!((pub_boxes[0].points[2][0] - 100.0).abs() < 1e-6);
        assert!((pub_boxes[0].points[2][1] - 40.0).abs() < 1e-6);
    }

    #[test]
    fn score_mode_slow_uses_the_region_not_the_rectangle() {
        let (w, h) = (40usize, 40usize);
        // A cross: the minimum-area rectangle contains background pixels, the
        // region itself does not.
        let mut prob = vec![0.0f32; w * h];
        for y in 5..35 {
            for x in 18..22 {
                prob[y * w + x] = 1.0;
            }
        }
        for y in 18..22 {
            for x in 5..35 {
                prob[y * w + x] = 1.0;
            }
        }

        let mut o = opts();
        o.use_dilation = false;
        o.box_thresh = 0.0;

        o.score_mode = ScoreMode::Fast;
        let fast = postprocess(&prob, w, h, w, h, &o);
        o.score_mode = ScoreMode::Slow;
        let slow = postprocess(&prob, w, h, w, h, &o);

        assert_eq!(fast.len(), 1);
        assert_eq!(slow.len(), 1);
        assert!(fast[0].score < slow[0].score, "fast = {}, slow = {}", fast[0].score, slow[0].score);
        assert!((slow[0].score - 1.0).abs() < 1e-5, "slow score = {}", slow[0].score);
    }

    #[test]
    fn boxes_are_clipped_to_the_original_image() {
        let (w, h) = (200usize, 100usize);
        let prob = map_with_rects(w, h, &[(0, 20, 0, 40)]);
        // The original image is much smaller than the probability map.
        let boxes = postprocess(&prob, w, h, 40, 20, &opts());
        assert_eq!(boxes.len(), 1);
        for p in boxes[0].points.iter() {
            assert!(p[0] >= 0.0 && p[0] <= 39.0, "x = {}", p[0]);
            assert!(p[1] >= 0.0 && p[1] <= 19.0, "y = {}", p[1]);
        }
    }
}
