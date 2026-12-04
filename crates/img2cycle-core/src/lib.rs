//! `img2cycle-core` — turn an image's main outline into a chain of rotating
//! circles (epicycles).
//!
//! The crate is deliberately styling-agnostic. It consumes image bytes and
//! emits pure, normalised mathematics: every contour is centred on its
//! centroid and scaled so that its farthest point is exactly `1.0` from the
//! origin. Mapping that to pixels, colours, stroke widths or animation speed
//! is the caller's job.
//!
//! # Pipeline
//!
//! ```text
//! image bytes ──▶ segment largest foreground (Otsu + connected components)
//!             ──▶ Suzuki–Abe contour (imageproc)
//!             ──▶ [Douglas–Peucker] + uniform resampling + normalisation
//!             ──▶ FFT ──▶ EpicycleSet
//! ```
//!
//! # Reconstruction contract
//!
//! ```text
//! z(t) = center + Σ_k amp_k · e^( i · (2π · freq_k · t + phase_k) ),  t ∈ [0, 1)
//! ```
//!
//! All terms share the same clock `t`, so every circle is synchronised by
//! construction. Integer frequencies guarantee the path closes at `t = 1`.

pub mod epicycle;
pub mod error;
pub mod internals;
pub mod line;
pub mod model;

pub use error::{Error, PipelineOptions};
pub use model::{
    Complex, Epicycle, EpicycleSet, LabeledMask, Region, Stats, Term, Transform,
};

#[cfg(not(target_arch = "wasm32"))]
fn clock() -> Option<std::time::Instant> {
    Some(std::time::Instant::now())
}

#[cfg(not(target_arch = "wasm32"))]
fn millis_since(start: Option<std::time::Instant>) -> Option<f64> {
    start.map(|s| s.elapsed().as_secs_f64() * 1000.0)
}

// WebAssembly has no clock: timings are simply reported as absent.
#[cfg(target_arch = "wasm32")]
fn clock() -> Option<()> {
    None
}

#[cfg(target_arch = "wasm32")]
fn millis_since(_start: Option<()>) -> Option<f64> {
    None
}

/// Full pipeline from encoded image bytes (PNG/JPEG/…) to an epicycle set.
pub fn run_pipeline(bytes: &[u8], opts: &PipelineOptions) -> Result<EpicycleSet, Error> {
    if opts.sample_points < 3 {
        return Err(Error::InvalidOptions(
            "sample_points must be at least 3".into(),
        ));
    }
    if !opts.simplify_eps.is_finite() || opts.simplify_eps < 0.0 {
        return Err(Error::InvalidOptions(
            "simplify_eps must be a finite value >= 0".into(),
        ));
    }

    let total = clock();

    let t = clock();
    let gray = line::decode_to_gray(bytes)?;
    let decode_ms = millis_since(t);

    let t = clock();
    let mask = line::segment_largest_foreground(&gray, opts.threshold)?;
    let segment_ms = millis_since(t);

    let t = clock();
    let extracted = line::extract_contour(&mask, opts)?;
    let contour_ms = millis_since(t);

    let t = clock();
    let mut epicycle = epicycle::analyze(&extracted.points, extracted.path_length);
    epicycle.transform = extracted.transform;
    let fft_ms = millis_since(t);

    Ok(EpicycleSet {
        version: 2,
        epicycles: vec![epicycle],
        stats: Stats {
            decode_ms,
            segment_ms,
            contour_ms,
            fft_ms,
            total_ms: millis_since(total),
        },
    })
}

/// Run the contour + FFT stages on an already-segmented binary mask where the
/// object is non-zero. Useful for plugging in an external segmenter (e.g. an
/// ONNX saliency model) without pulling model dependencies into this crate.
pub fn run_pipeline_from_mask(
    mask: &image::GrayImage,
    opts: &PipelineOptions,
) -> Result<EpicycleSet, Error> {
    let total = clock();

    let t = clock();
    let extracted = line::extract_contour(mask, opts)?;
    let contour_ms = millis_since(t);

    let t = clock();
    let mut epicycle = epicycle::analyze(&extracted.points, extracted.path_length);
    epicycle.transform = extracted.transform;
    let fft_ms = millis_since(t);

    Ok(EpicycleSet {
        version: 2,
        epicycles: vec![epicycle],
        stats: Stats {
            decode_ms: None,
            segment_ms: None,
            contour_ms,
            fft_ms,
            total_ms: millis_since(total),
        },
    })
}

/// Decode image bytes and return the segmentation mask (object = 255).
///
/// Useful for inspecting or displaying what the pipeline considered foreground
/// before the contour stage runs.
pub fn segment_mask(
    bytes: &[u8],
    opts: &PipelineOptions,
) -> Result<image::GrayImage, Error> {
    let gray = line::decode_to_gray(bytes)?;
    line::segment_largest_foreground(&gray, opts.threshold)
}

/// Run the pipeline on a labelled mask, producing one epicycle per connected
/// component of each class group.
///
/// `groups` maps a display label to the class indices that make it up, e.g.
/// `("eyes", vec![4, 5])`. This is how face parts become separate epicycles
/// without the core knowing anything about faces.
pub fn run_pipeline_from_labeled_mask(
    labeled: &LabeledMask,
    groups: &[(&str, Vec<u8>)],
    opts: &PipelineOptions,
) -> Result<EpicycleSet, Error> {
    let total = clock();
    let t = clock();
    let epicycles = internals::epicycles_from_labeled(labeled, groups, opts);
    if epicycles.is_empty() {
        return Err(Error::NoForeground);
    }
    let contour_ms = millis_since(t);

    Ok(EpicycleSet {
        version: 2,
        epicycles,
        stats: Stats {
            decode_ms: None,
            segment_ms: None,
            contour_ms,
            fft_ms: None,
            total_ms: millis_since(total),
        },
    })
}

/// Convenience wrapper that decodes bytes and runs the contour + FFT stages on
/// the grayscale image as-is (no segmentation).
pub fn run_pipeline_from_gray(
    gray: &image::GrayImage,
    opts: &PipelineOptions,
) -> Result<EpicycleSet, Error> {
    let total = clock();

    let t = clock();
    let extracted = line::extract_contour(gray, opts)?;
    let contour_ms = millis_since(t);

    let t = clock();
    let mut epicycle = epicycle::analyze(&extracted.points, extracted.path_length);
    epicycle.transform = extracted.transform;
    let fft_ms = millis_since(t);

    Ok(EpicycleSet {
        version: 2,
        epicycles: vec![epicycle],
        stats: Stats {
            decode_ms: None,
            segment_ms: None,
            contour_ms,
            fft_ms,
            total_ms: millis_since(total),
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{GrayImage, Luma};

    /// White canvas with a filled black disc (dark object on light background).
    fn disc_image(size: u32, cx: f64, cy: f64, radius: f64) -> GrayImage {
        let mut img = GrayImage::from_pixel(size, size, Luma([255u8]));
        for y in 0..size {
            for x in 0..size {
                let dx = x as f64 - cx;
                let dy = y as f64 - cy;
                if dx * dx + dy * dy <= radius * radius {
                    img.put_pixel(x, y, Luma([0u8]));
                }
            }
        }
        img
    }

    fn rect_image(size: u32, x0: u32, y0: u32, x1: u32, y1: u32) -> GrayImage {
        let mut img = GrayImage::from_pixel(size, size, Luma([255u8]));
        for y in y0..y1 {
            for x in x0..x1 {
                img.put_pixel(x, y, Luma([0u8]));
            }
        }
        img
    }

    fn png_bytes(img: &GrayImage) -> Vec<u8> {
        let mut out = std::io::Cursor::new(Vec::new());
        image::DynamicImage::ImageLuma8(img.clone())
            .write_to(&mut out, image::ImageFormat::Png)
            .expect("encode png");
        out.into_inner()
    }

    fn default_opts() -> PipelineOptions {
        PipelineOptions {
            sample_points: 512,
            simplify_eps: 0.0,
            threshold: None,
        }
    }

    #[test]
    fn disc_becomes_a_single_circle_epicycle() {
        let img = disc_image(128, 64.0, 64.0, 40.0);
        let set = run_pipeline(&png_bytes(&img), &default_opts()).unwrap();
        let epi = &set.epicycles[0];

        assert_eq!(epi.point_count, 512);
        assert!(epi.center.abs() < 1e-6, "canonical centre must be origin");
        assert!(epi.closed);

        let dominant = epi.terms[0];
        assert_eq!(dominant.freq.abs(), 1, "disc should be frequency ±1");
        assert!(dominant.amp > 0.9, "amp={}", dominant.amp);

        assert!(
            (epi.path_length - std::f64::consts::TAU).abs() < 0.35,
            "path_length={}",
            epi.path_length
        );
        assert!(
            epi.reconstruction_error < 0.05,
            "error={}",
            epi.reconstruction_error
        );
    }

    #[test]
    fn square_contour_reconstructs_accurately() {
        let img = rect_image(128, 24, 24, 104, 104);
        let set = run_pipeline(&png_bytes(&img), &default_opts()).unwrap();
        let epi = &set.epicycles[0];

        // 80x80 square -> canonical half-diagonal = 1, perimeter = 8/sqrt(2) ≈ 5.657
        assert!(
            (epi.path_length - 8.0 / 2.0_f64.sqrt()) .abs() < 0.15,
            "path_length={}",
            epi.path_length
        );
        assert!(
            epi.reconstruction_error < 0.1,
            "error={}",
            epi.reconstruction_error
        );

        // Trace must close.
        let a = epi.sample(0.0);
        let b = epi.sample(1.0);
        assert!(a.sub(b).abs() < 1e-9);
    }

    #[test]
    fn only_the_largest_object_is_used() {
        let mut img = disc_image(128, 40.0, 64.0, 12.0);
        // Add a bigger disc.
        for y in 0..128u32 {
            for x in 0..128u32 {
                let dx = x as f64 - 85.0;
                let dy = y as f64 - 64.0;
                if dx * dx + dy * dy <= 25.0 * 25.0 {
                    img.put_pixel(x, y, Luma([0u8]));
                }
            }
        }
        let mask = line::segment_largest_foreground(&img, None).unwrap();
        let red = mask.pixels().filter(|p| p.0[0] > 0).count();
        let big_area = std::f64::consts::PI * 25.0 * 25.0;
        assert!(
            (red as f64 - big_area).abs() / big_area < 0.15,
            "mask area {red} should match the big disc ({big_area})"
        );
    }

    #[test]
    fn transparent_background_is_treated_as_white() {
        use image::RgbaImage;
        let mut rgba = RgbaImage::from_pixel(64, 64, image::Rgba([0, 0, 0, 0]));
        for y in 20..44 {
            for x in 20..44 {
                rgba.put_pixel(x, y, image::Rgba([0, 0, 0, 255]));
            }
        }
        let mut bytes = std::io::Cursor::new(Vec::new());
        image::DynamicImage::ImageRgba8(rgba)
            .write_to(&mut bytes, image::ImageFormat::Png)
            .unwrap();
        let set = run_pipeline(bytes.get_ref(), &default_opts()).unwrap();
        assert!(!set.epicycles[0].terms.is_empty());
    }

    #[test]
    fn uniform_image_reports_no_foreground() {
        let img = GrayImage::from_pixel(32, 32, Luma([200u8]));
        let err = run_pipeline(&png_bytes(&img), &default_opts()).unwrap_err();
        assert!(matches!(err, Error::NoForeground));
    }

    #[test]
    fn output_json_shape_is_stable() {
        let img = disc_image(64, 32.0, 32.0, 20.0);
        let set = run_pipeline(&png_bytes(&img), &default_opts()).unwrap();
        let json = serde_json::to_value(&set).unwrap();
        assert_eq!(json["version"], 2);
        assert!(json["epicycles"].is_array());
        let epi = &json["epicycles"][0];
        assert!(epi["center"]["re"].is_number());
        assert!(epi["center"]["im"].is_number());
        assert!(epi["terms"].is_array());
        assert!(epi["terms"][0]["freq"].is_number());
        assert!(epi["terms"][0]["amp"].is_number());
        assert!(epi["terms"][0]["phase"].is_number());
        assert!(epi.get("path").is_none(), "path must never be serialised");
    }

    #[test]
    fn single_object_mode_keeps_the_centred_transform() {
        let img = disc_image(128, 64.0, 64.0, 40.0);
        let set = run_pipeline(&png_bytes(&img), &default_opts()).unwrap();
        let transform = set.epicycles[0].transform;
        // A centred subject must stay centred, so old consumers keep working.
        assert!((transform.offset.re - 0.5).abs() < 0.02, "{:?}", transform);
        assert!((transform.offset.im - 0.5).abs() < 0.02, "{:?}", transform);
        assert!(transform.scale > 0.2 && transform.scale < 0.5);
    }

    #[test]
    fn labeled_mask_places_parts_where_they_belong() {
        use crate::model::{LabeledMask, Transform};
        use crate::internals::to_image_space;

        // 100x100 image, two labels: class 1 top-left, class 2 bottom-right.
        let (w, h) = (100u32, 100u32);
        let mut labels = vec![0u8; (w * h) as usize];
        for y in 15..35 {
            for x in 15..35 {
                labels[(y * w + x) as usize] = 1;
            }
        }
        for y in 65..85 {
            for x in 65..85 {
                labels[(y * w + x) as usize] = 2;
            }
        }
        let labeled = LabeledMask::new(
            w,
            h,
            labels,
            vec!["top".into(), "bottom".into()],
        );
        let groups: Vec<(&str, Vec<u8>)> = vec![("top", vec![1]), ("bottom", vec![2])];
        let set = run_pipeline_from_labeled_mask(&labeled, &groups, &default_opts()).unwrap();

        assert_eq!(set.version, 2);
        assert_eq!(set.epicycles.len(), 2);

        let find = |name: &str| {
            set.epicycles
                .iter()
                .find(|e| e.label.as_deref() == Some(name))
                .unwrap_or_else(|| panic!("missing {name}"))
        };
        let top = find("top");
        let bottom = find("bottom");

        // Centroid of the top-left square is (24.5, 24.5) -> (0.245, 0.245).
        assert!((top.transform.offset.re - 0.245).abs() < 0.02, "{:?}", top.transform);
        assert!((top.transform.offset.im - 0.245).abs() < 0.02, "{:?}", top.transform);
        assert!((bottom.transform.offset.re - 0.745).abs() < 0.02, "{:?}", bottom.transform);
        assert!((bottom.transform.offset.im - 0.745).abs() < 0.02, "{:?}", bottom.transform);

        // The scale must map the canonical unit circle back onto the square.
        let corner = to_image_space(
            Complex::new(1.0, 0.0),
            &Transform { scale: top.transform.scale, offset: top.transform.offset },
        );
        assert!(corner.re > top.transform.offset.re);

        // Areas are equal, ~400/10000 = 4%.
        assert!((top.area - 0.04).abs() < 0.01, "area={}", top.area);
    }

    #[test]
    fn tiny_components_are_dropped_per_group() {
        use crate::model::LabeledMask;

        // One big blob plus a stray 3x3 speck of the same class.
        let (w, h) = (200u32, 200u32);
        let mut labels = vec![0u8; (w * h) as usize];
        for y in 40..120 {
            for x in 40..120 {
                labels[(y * w + x) as usize] = 1;
            }
        }
        for y in 0..3 {
            for x in 0..3 {
                labels[(y * w + x) as usize] = 1;
            }
        }
        let labeled = LabeledMask::new(w, h, labels, vec!["blob".into()]);
        let groups: Vec<(&str, Vec<u8>)> = vec![("blob", vec![1])];
        let set = run_pipeline_from_labeled_mask(&labeled, &groups, &default_opts()).unwrap();

        assert_eq!(set.epicycles.len(), 1, "the speck must not become an epicycle");
        assert_eq!(set.epicycles[0].label.as_deref(), Some("blob"));
    }
}
