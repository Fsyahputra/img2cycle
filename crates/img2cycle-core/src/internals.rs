//! Neutral helpers between a labelled segmentation mask and the core.
//!
//! Nothing in this module knows what a face is. A model produces a
//! [`LabeledMask`]; these helpers turn chosen classes into binary masks, split
//! them into connected components, and normalise each one. That keeps face
//! logic in `img2cycle-segment` where it belongs.

use image::{GrayImage, Luma};
use imageproc::region_labelling::{connected_components, Connectivity};

use crate::error::{Error, PipelineOptions};
use crate::line;
use crate::model::{Complex, Epicycle, LabeledMask};

/// Binary mask containing only the given class indices.
pub fn mask_for_classes(labeled: &LabeledMask, classes: &[u8]) -> GrayImage {
    let mut out = GrayImage::new(labeled.width, labeled.height);
    for (i, &label) in labeled.labels.iter().enumerate() {
        if label == 0 || !classes.contains(&label) {
            continue;
        }
        let x = (i as u32) % labeled.width;
        let y = (i as u32) / labeled.width;
        out.put_pixel(x, y, Luma([255]));
    }
    out
}

/// Split a mask into connected components, each returned as its own mask.
///
/// Components smaller than `min_area_px` are dropped, and at most
/// `max_components` of the largest are kept.
pub fn connected_region_masks(
    mask: &GrayImage,
    min_area_px: u64,
    max_components: usize,
) -> Vec<GrayImage> {
    let labels = connected_components(mask, Connectivity::Eight, Luma([0u8]));
    let mut areas = vec![0u64; 1];
    for px in labels.pixels() {
        let label = px.0[0] as usize;
        if label == 0 {
            continue;
        }
        if areas.len() <= label {
            areas.resize(label + 1, 0);
        }
        areas[label] += 1;
    }

    let mut kept: Vec<(usize, u64)> = areas
        .iter()
        .enumerate()
        .skip(1)
        .filter(|&(_, &area)| area >= min_area_px)
        .map(|(label, &area)| (label, area))
        .collect();
    kept.sort_by_key(|a| std::cmp::Reverse(a.1));
    kept.truncate(max_components);

    kept.iter()
        .map(|&(label, _)| {
            let mut out = GrayImage::new(labels.width(), labels.height());
            for (x, y, px) in labels.enumerate_pixels() {
                if px.0[0] as usize == label {
                    out.put_pixel(x, y, Luma([255]));
                }
            }
            out
        })
        .collect()
}

/// Turn one binary mask into an epicycle with its placement in the image.
pub fn epicycle_from_mask(
    mask: &GrayImage,
    label: &str,
    opts: &PipelineOptions,
) -> Result<Epicycle, Error> {
    let extracted = line::extract_contour(mask, opts)?;
    let mut epicycle = crate::epicycle::analyze(&extracted.points, extracted.path_length);
    epicycle.label = Some(label.to_string());
    epicycle.transform = extracted.transform;
    epicycle.area = mask_area_fraction(mask);
    Ok(epicycle)
}

/// Every epicycle reachable from a labelled mask: one per connected component
/// per requested class group.
///
/// `groups` is a list of `(label, classes)`. Components of the same group are
/// suffixed `#0`, `#1`, … so the styling layer can tell the left eye from the
/// right one without knowing anything about anatomy.
///
/// For each group only the components that are large enough to matter are
/// kept: at least `min_fraction` of the biggest component of that group *and*
/// of the image. A parser scattering a few stray "neck" pixels should not
/// produce five near-invisible epicycles.
pub fn epicycles_from_labeled(
    labeled: &LabeledMask,
    groups: &[(&str, Vec<u8>)],
    opts: &PipelineOptions,
) -> Vec<Epicycle> {
    let total_px = (labeled.width as u64 * labeled.height as u64).max(1);
    // Absolute floor: ignore specks below ~0.02% of the image.
    let min_area = (total_px / 5000).max(4);

    let mut out = Vec::new();
    for (name, classes) in groups {
        let mask = mask_for_classes(labeled, classes);
        let components = connected_region_masks(&mask, min_area, 8);
        if components.is_empty() {
            continue;
        }
        let areas: Vec<u64> = components.iter().map(component_area).collect();
        let biggest = areas.iter().copied().max().unwrap_or(0).max(1);
        // Keep only components within an order of magnitude of the biggest:
        // the left/right eye are comparable, stray fragments are not.
        let relative_floor = (biggest as f64 * 0.15) as u64;
        let kept: Vec<(usize, &GrayImage)> = components
            .iter()
            .enumerate()
            .filter(|(i, _)| areas[*i] >= relative_floor)
            .collect();
        let many = kept.len() > 1;
        for (i, c) in kept {
            let label = if many {
                format!("{name}#{i}")
            } else {
                (*name).to_string()
            };
            if let Ok(epicycle) = epicycle_from_mask(c, &label, opts) {
                out.push(epicycle);
            }
        }
    }

    // Biggest first: consistent ordering for the styling layer and for tests.
    out.retain(|e| e.area.is_finite());
    out.sort_by(|a, b| b.area.partial_cmp(&a.area).unwrap_or(std::cmp::Ordering::Equal));
    out
}

/// Number of set pixels in a mask.
fn component_area(mask: &GrayImage) -> u64 {
    mask.pixels().filter(|p| p.0[0] > 0).count() as u64
}

/// Fraction of pixels set in `mask`.
fn mask_area_fraction(mask: &GrayImage) -> f64 {
    let total = (mask.width() as u64 * mask.height() as u64).max(1);
    let set = mask.pixels().filter(|p| p.0[0] > 0).count() as u64;
    set as f64 / total as f64
}

/// Bounding box of every set pixel, as `(min_x, min_y, max_x, max_y)`.
pub fn mask_bounds(mask: &GrayImage) -> Option<(u32, u32, u32, u32)> {
    let mut min_x = u32::MAX;
    let mut min_y = u32::MAX;
    let mut max_x = 0;
    let mut max_y = 0;
    let mut found = false;
    for (x, y, px) in mask.enumerate_pixels() {
        if px.0[0] == 0 {
            continue;
        }
        found = true;
        min_x = min_x.min(x);
        min_y = min_y.min(y);
        max_x = max_x.max(x);
        max_y = max_y.max(y);
    }
    found.then_some((min_x, min_y, max_x, max_y))
}

/// Centroid of every set pixel, in pixel coordinates.
pub fn mask_centroid_px(mask: &GrayImage) -> Option<(f64, f64)> {
    let mut sx = 0.0;
    let mut sy = 0.0;
    let mut n = 0u64;
    for (x, y, px) in mask.enumerate_pixels() {
        if px.0[0] == 0 {
            continue;
        }
        sx += x as f64;
        sy += y as f64;
        n += 1;
    }
    (n > 0).then(|| (sx / n as f64, sy / n as f64))
}

/// Project a canonical point back into image-normalised space.
pub fn to_image_space(z: Complex, transform: &crate::model::Transform) -> Complex {
    Complex::new(
        z.re * transform.scale + transform.offset.re,
        z.im * transform.scale + transform.offset.im,
    )
}
