//! Raster → contour stage.
//!
//! This is intentionally thin: decoding, Otsu thresholding, connected
//! components and Suzuki–Abe border following all come from the `image` and
//! `imageproc` crates. The only code we own here is turning the resulting
//! pixel border into a canonical, equally-spaced complex path ready for FFT:
//!
//! 1. optional Douglas–Peucker simplification,
//! 2. arc-length uniform resampling to a power-of-two point count,
//! 3. normalisation to the unit circle centred on the centroid.

use image::{DynamicImage, GrayImage, Luma};
use imageproc::contours::{find_contours, BorderType};
use imageproc::contrast::{otsu_level, threshold, ThresholdType};
use imageproc::region_labelling::{connected_components, Connectivity};

use crate::error::{Error, PipelineOptions};
use crate::model::{Complex, Region, Transform};

/// A contour prepared for Fourier analysis (already normalised).
#[derive(Debug, Clone)]
pub struct Extracted {
    /// Points on the unit circle basis, centroid at the origin.
    pub points: Vec<Complex>,
    /// Contour length in canonical units (unit circle ≈ 2π).
    pub path_length: f64,
    pub closed: bool,
    /// Where the contour sits in the image and how big it is.
    pub transform: Transform,
}

/// Decode arbitrary image bytes into 8-bit luma. Transparent pixels are
/// composited over white so alpha does not silently become "black object".
pub fn decode_to_gray(bytes: &[u8]) -> Result<GrayImage, Error> {
    let img = image::load_from_memory(bytes).map_err(|e| Error::Decode(e.to_string()))?;
    Ok(dynamic_to_gray(&img))
}

pub fn dynamic_to_gray(img: &DynamicImage) -> GrayImage {
    if img.color().has_alpha() {
        let rgba = img.to_rgba8();
        let mut out = GrayImage::new(rgba.width(), rgba.height());
        for (x, y, px) in rgba.enumerate_pixels() {
            let [r, g, b, a] = px.0;
            let alpha = a as u32;
            // Linear luminance, then composite over white.
            let luma = (299 * r as u32 + 587 * g as u32 + 114 * b as u32) / 1000;
            let blended = (luma * alpha + 255 * (255 - alpha)) / 255;
            out.put_pixel(x, y, Luma([blended as u8]));
        }
        out
    } else {
        img.to_luma8()
    }
}

/// Segment the largest foreground object and return a binary mask where the
/// object is `255` and the background is `0`.
///
/// Both threshold polarities (normal and inverted) are considered; the
/// candidate that touches fewer image borders wins, with area as tie-breaker.
/// This handles both dark-on-light and light-on-dark subjects.
pub fn segment_largest_foreground(
    gray: &GrayImage,
    explicit_threshold: Option<u8>,
) -> Result<GrayImage, Error> {
    if gray.width() == 0 || gray.height() == 0 {
        return Err(Error::NoForeground);
    }
    let level = explicit_threshold.unwrap_or_else(|| otsu_level(gray));

    let foreground = threshold(gray, level, ThresholdType::Binary);
    let inverted = threshold(gray, level, ThresholdType::BinaryInverted);

    let fg = largest_component(&foreground);
    let inv = largest_component(&inverted);

    let best = match (fg, inv) {
        (None, None) => return Err(Error::NoForeground),
        (Some(c), None) => c,
        (None, Some(c)) => c,
        (Some(a), Some(b)) => {
            // Prefer the component that is less likely to be the background:
            // the background usually touches several image borders.
            if a.border_touches != b.border_touches {
                if a.border_touches < b.border_touches {
                    a
                } else {
                    b
                }
            } else if a.area >= b.area {
                a
            } else {
                b
            }
        }
    };

    if best.area == 0 {
        return Err(Error::NoForeground);
    }
    // A uniform image binarises to the entire canvas; that is not a subject.
    let total_pixels = gray.width() as u64 * gray.height() as u64;
    if best.area >= total_pixels {
        return Err(Error::NoForeground);
    }
    Ok(best.mask)
}

struct Component {
    mask: GrayImage,
    area: u64,
    border_touches: u8,
}

fn largest_component(mask: &GrayImage) -> Option<Component> {
    let labels = connected_components(mask, Connectivity::Eight, Luma([0u8]));
    let w = labels.width() as usize;
    let h = labels.height() as usize;

    let mut areas: Vec<u64> = Vec::new();
    let mut border_touches: Vec<u8> = Vec::new();

    for (x, y, px) in labels.enumerate_pixels() {
        let label = px.0[0] as usize;
        if label == 0 {
            continue;
        }
        if areas.len() <= label {
            areas.resize(label + 1, 0);
            border_touches.resize(label + 1, 0);
        }
        areas[label] += 1;
        let x = x as usize;
        let y = y as usize;
        if x == 0 {
            border_touches[label] |= 1;
        }
        if y == 0 {
            border_touches[label] |= 2;
        }
        if x + 1 == w {
            border_touches[label] |= 4;
        }
        if y + 1 == h {
            border_touches[label] |= 8;
        }
    }

    let (best_label, &best_area) = areas
        .iter()
        .enumerate()
        .skip(1)
        .max_by_key(|(_, &area)| area)?;
    if best_area == 0 {
        return None;
    }
    let touches = border_touches
        .get(best_label)
        .copied()
        .unwrap_or(0)
        .count_ones() as u8;

    let mut out = GrayImage::new(labels.width(), labels.height());
    for (x, y, px) in labels.enumerate_pixels() {
        if px.0[0] as usize == best_label {
            out.put_pixel(x, y, Luma([255]));
        }
    }

    Some(Component {
        mask: out,
        area: best_area,
        border_touches: touches,
    })
}

/// Points of every outer border in the mask, in image pixel coordinates.
///
/// Small contours are dropped: a two-pixel speck cannot produce a meaningful
/// epicycle and only adds noise to multi-region output.
pub fn outer_borders(mask: &GrayImage) -> Vec<Region> {
    let padded = pad_with_background(mask);
    let contours = find_contours::<u32>(&padded);

    let mut regions: Vec<Region> = contours
        .iter()
        .filter(|c| c.border_type == BorderType::Outer && c.points.len() >= 8)
        .map(|c| {
            let points: Vec<(f64, f64)> = c
                .points
                .iter()
                .map(|p| (p.x as f64 - 1.0, p.y as f64 - 1.0))
                .collect();
            let mut perimeter = 0.0;
            for i in 0..points.len() {
                let a = points[i];
                let b = points[(i + 1) % points.len()];
                perimeter += ((b.0 - a.0).powi(2) + (b.1 - a.1).powi(2)).sqrt();
            }
            Region {
                area_px: polygon_area(&points).abs(),
                points,
                perimeter,
            }
        })
        .collect();
    // Most significant region first: callers that only want one take `first`.
    regions.sort_by(|a, b| b.area_px.partial_cmp(&a.area_px).unwrap_or(std::cmp::Ordering::Equal));
    regions
}

/// Shoelace formula.
fn polygon_area(points: &[(f64, f64)]) -> f64 {
    let n = points.len();
    if n < 3 {
        return 0.0;
    }
    let mut sum = 0.0;
    for i in 0..n {
        let (x1, y1) = points[i];
        let (x2, y2) = points[(i + 1) % n];
        sum += x1 * y2 - x2 * y1;
    }
    sum * 0.5
}

/// Normalise one region into the canonical unit circle and record where it
/// came from.
///
/// The returned `transform` is independent of the viewport: `scale` is a
/// fraction of the image, `offset` is in normalised image coordinates.
pub fn normalise_region(
    region: &Region,
    image_w: u32,
    image_h: u32,
    opts: &PipelineOptions,
) -> Result<Extracted, Error> {
    normalise_region_at(region, image_w, image_h, 0.0, 0.0, opts)
}

/// [`normalise_region`] with an explicit crop origin.
fn normalise_region_at(
    region: &Region,
    image_w: u32,
    image_h: u32,
    offset_x: f32,
    offset_y: f32,
    opts: &PipelineOptions,
) -> Result<Extracted, Error> {
    if region.points.len() < 3 {
        return Err(Error::ContourTooSmall(region.points.len()));
    }
    let mut pts: Vec<Complex> = region
        .points
        .iter()
        .map(|&(x, y)| Complex::new(x, y))
        .collect();
    dedup_closed(&mut pts);

    if pts.len() < 3 {
        return Err(Error::ContourTooSmall(pts.len()));
    }

    if opts.simplify_eps > 0.0 {
        let (min_x, max_x, min_y, max_y) = bounds(&pts);
        let diag = ((max_x - min_x).powi(2) + (max_y - min_y).powi(2)).sqrt();
        let eps_px = opts.simplify_eps * diag;
        if eps_px > 0.0 && pts.len() > 4 {
            pts = simplify_closed(&pts, eps_px);
        }
    }

    let n = opts.effective_sample_points();
    let resampled = resample_closed(&pts, n)?;

    // Canonical normalisation: centroid at the origin, farthest point at 1.
    let count = resampled.len() as f64;
    let centroid = resampled
        .iter()
        .fold(Complex::ZERO, |acc, p| acc.add(*p))
        .scale(1.0 / count);
    let centered: Vec<Complex> = resampled.iter().map(|p| p.sub(centroid)).collect();
    let radius_px = centered
        .iter()
        .map(|p| p.abs())
        .fold(0.0_f64, f64::max);
    if radius_px <= f64::EPSILON {
        return Err(Error::ContourTooSmall(0));
    }
    let normalized: Vec<Complex> = centered.iter().map(|p| p.scale(1.0 / radius_px)).collect();

    let raw_length = polyline_length_closed(&resampled);

    // Normalised image space: the canonical radius becomes a fraction of the
    // shorter image side, the centroid becomes `offset`.
    let shorter = image_w.min(image_h).max(1) as f64;
    let transform = Transform {
        scale: radius_px / shorter,
        offset: Complex::new(
            (centroid.re + offset_x as f64) / image_w.max(1) as f64,
            (centroid.im + offset_y as f64) / image_h.max(1) as f64,
        ),
    };

    Ok(Extracted {
        points: normalized,
        path_length: raw_length / radius_px,
        closed: true,
        transform,
    })
}

/// Extract the longest outer border from a binary mask and normalise it.
pub fn extract_contour(mask: &GrayImage, opts: &PipelineOptions) -> Result<Extracted, Error> {
    extract_contour_in(mask, mask.width(), mask.height(), 0.0, 0.0, opts)
}

/// Like [`extract_contour`], but for a mask cropped out of a larger image.
///
/// `image_w`/`image_h` are the full canvas, `offset_x`/`offset_y` the crop's
/// top-left corner inside it. Passed through to the transform so the result
/// reports the same placement it would have had without the crop.
pub fn extract_contour_in(
    mask: &GrayImage,
    image_w: u32,
    image_h: u32,
    offset_x: f32,
    offset_y: f32,
    opts: &PipelineOptions,
) -> Result<Extracted, Error> {
    let regions = outer_borders(mask);
    let region = regions.first().ok_or(Error::NoForeground)?;
    normalise_region_at(region, image_w, image_h, offset_x, offset_y, opts)
}

/// Add a 1px background border so edge-touching subjects produce a closed
/// contour. Coordinates are shifted back by 1 in `extract_contour`.
fn pad_with_background(mask: &GrayImage) -> GrayImage {
    let mut padded = GrayImage::from_pixel(mask.width() + 2, mask.height() + 2, Luma([0u8]));
    image::imageops::replace(&mut padded, mask, 1, 1);
    padded
}

fn bounds(points: &[Complex]) -> (f64, f64, f64, f64) {
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for p in points {
        min_x = min_x.min(p.re);
        max_x = max_x.max(p.re);
        min_y = min_y.min(p.im);
        max_y = max_y.max(p.im);
    }
    (min_x, max_x, min_y, max_y)
}

/// Remove consecutive duplicate points and the repeated closing point.
fn dedup_closed(points: &mut Vec<Complex>) {
    const EPS: f64 = 1e-9;
    points.dedup_by(|a, b| (*a - *b).abs() < EPS);
    while points.len() > 1 {
        let first = points[0];
        let last = *points.last().unwrap();
        if (first - last).abs() < EPS {
            points.pop();
        } else {
            break;
        }
    }
}

fn simplify_closed(points: &[Complex], eps: f64) -> Vec<Complex> {
    let n = points.len();
    if n <= 4 {
        return points.to_vec();
    }
    // Split the loop at the point farthest from the first one so Douglas–
    // Peucker gets two proper open segments.
    let origin = points[0];
    let mut far = 0;
    let mut far_dist = -1.0;
    for (i, p) in points.iter().enumerate() {
        let d = p.sub(origin).abs();
        if d > far_dist {
            far_dist = d;
            far = i;
        }
    }
    if far == 0 || far == n - 1 {
        return points.to_vec();
    }

    let first_half = dp_open(&points[..=far], eps);
    let mut second_half: Vec<Complex> = points[far..].to_vec();
    second_half.push(origin);
    let second_half = dp_open(&second_half, eps);

    let mut out = first_half;
    out.pop(); // drop shared point at `far`
    out.extend(second_half);
    out.pop(); // drop duplicated closing point
    if out.len() < 3 {
        points.to_vec()
    } else {
        out
    }
}

fn dp_open(points: &[Complex], eps: f64) -> Vec<Complex> {
    let n = points.len();
    if n <= 2 {
        return points.to_vec();
    }
    let mut keep = vec![false; n];
    keep[0] = true;
    keep[n - 1] = true;
    let mut stack = vec![(0usize, n - 1)];
    while let Some((a, b)) = stack.pop() {
        if b <= a + 1 {
            continue;
        }
        let mut idx = a;
        let mut max_dist = -1.0;
        for i in a + 1..b {
            let d = point_segment_distance(points[i], points[a], points[b]);
            if d > max_dist {
                max_dist = d;
                idx = i;
            }
        }
        if max_dist > eps {
            keep[idx] = true;
            stack.push((a, idx));
            stack.push((idx, b));
        }
    }
    (0..n).filter(|&i| keep[i]).map(|i| points[i]).collect()
}

fn point_segment_distance(p: Complex, a: Complex, b: Complex) -> f64 {
    let ab = b.sub(a);
    let len_sq = ab.re * ab.re + ab.im * ab.im;
    if len_sq <= f64::EPSILON {
        return p.sub(a).abs();
    }
    let ap = p.sub(a);
    let t = ((ap.re * ab.re + ap.im * ab.im) / len_sq).clamp(0.0, 1.0);
    p.sub(a.add(ab.scale(t))).abs()
}

fn polyline_length_closed(points: &[Complex]) -> f64 {
    let n = points.len();
    if n < 2 {
        return 0.0;
    }
    let mut total = 0.0;
    for i in 0..n {
        total += points[(i + 1) % n].sub(points[i]).abs();
    }
    total
}

/// Resample a closed polyline to `count` points spaced uniformly by arc length.
fn resample_closed(points: &[Complex], count: usize) -> Result<Vec<Complex>, Error> {
    let n = points.len();
    if n < 3 {
        return Err(Error::ContourTooSmall(n));
    }
    if count < 3 {
        return Err(Error::InvalidOptions("sample_points must be >= 3".into()));
    }

    // Cumulative arc length at the end of each segment i -> i+1 (mod n).
    let mut cumulative = Vec::with_capacity(n);
    let mut total = 0.0;
    for i in 0..n {
        total += points[(i + 1) % n].sub(points[i]).abs();
        cumulative.push(total);
    }
    if total <= f64::EPSILON {
        return Err(Error::ContourTooSmall(n));
    }

    let mut out = Vec::with_capacity(count);
    let mut seg = 0usize;
    let mut seg_start = 0.0f64;
    for k in 0..count {
        let target = total * (k as f64) / (count as f64);
        while seg + 1 < n && cumulative[seg] < target {
            seg_start = cumulative[seg];
            seg += 1;
        }
        let seg_end = cumulative[seg];
        let seg_len = seg_end - seg_start;
        let t = if seg_len <= f64::EPSILON {
            0.0
        } else {
            ((target - seg_start) / seg_len).clamp(0.0, 1.0)
        };
        let a = points[seg];
        let b = points[(seg + 1) % n];
        out.push(a.add(b.sub(a).scale(t)));
    }
    Ok(out)
}
