use std::fs;
use std::path::PathBuf;

use clap::Parser;
use img2cycle_core::PipelineOptions;

/// Turn an image into a chain of epicycles and print the numeric model as JSON.
#[derive(Debug, Parser)]
#[command(name = "img2cycle", version, about)]
struct Args {
    /// Input image (PNG, JPEG, WebP, GIF, BMP, TIFF, ICO, PNM, QOI, HDR).
    /// AVIF is not supported: the decoder needs a feature this build omits.
    input: PathBuf,

    /// Write JSON here instead of stdout.
    #[arg(short, long)]
    output: Option<PathBuf>,

    /// Number of FFT samples (rounded up to a power of two).
    #[arg(long, default_value_t = 1024)]
    points: usize,

    /// Douglas–Peucker tolerance as a fraction of the bounding-box diagonal.
    #[arg(long, default_value_t = 0.0)]
    eps: f64,

    /// Explicit binarisation threshold (0-255). Otsu is used when omitted.
    #[arg(long)]
    threshold: Option<u8>,

    /// Keep only the K largest terms per contour (styling-level truncation).
    #[arg(long)]
    top: Option<usize>,

    /// Also write the segmentation mask (object = white) to this file.
    /// This is what the pipeline treated as the subject. Only lossless,
    /// readable formats are accepted: png, bmp, tiff, pnm.
    #[arg(long)]
    mask: Option<PathBuf>,

    /// Use a learned ONNX saliency model instead of Otsu. The model file is
    /// loaded at runtime and never baked into the binary.
    #[arg(long, value_name = "MODEL.onnx")]
    segment_model: Option<PathBuf>,

    /// Saliency threshold for `--segment-model` (0..1).
    #[arg(long, default_value_t = 0.5)]
    segment_threshold: f32,

    /// Parse a face into parts with a BiSeNet ONNX model (19 CelebAMask-HQ
    /// classes). Loaded at runtime, never bundled.
    #[arg(long, value_name = "FACE.onnx")]
    face_model: Option<PathBuf>,

    /// Square side the face model runs at. BiSeNet is fully convolutional, so
    /// a smaller side is much faster; 512 is the export resolution. Anything
    /// below ~192 starts merging brows/lips into a single blob.
    #[arg(long, value_name = "PX", default_value_t = img2cycle_segment::face::FACE_INPUT)]
    face_size: usize,

    /// Restrict face parts to the main ones (eyes, brows, nose, mouth, lips,
    /// face, hair). Default is every group the parser finds.
    #[arg(long)]
    parts_main: bool,

    /// Pretty-print the JSON output.
    #[arg(long)]
    pretty: bool,

    /// Print a short timing summary to stderr.
    #[arg(long)]
    stats: bool,
}

fn main() {
    let args = Args::parse();
    if let Err(err) = run(args) {
        eprintln!("error: {err}");
        std::process::exit(1);
    }
}

fn run(args: Args) -> Result<(), Box<dyn std::error::Error>> {
    let bytes = fs::read(&args.input)?;

    let opts = PipelineOptions {
        sample_points: args.points,
        simplify_eps: args.eps,
        threshold: args.threshold,
    };

    // Face parts take precedence: one epicycle per visible face part.
    if let Some(face_model) = &args.face_model {
        let model_bytes = fs::read(face_model)?;
        let parser = img2cycle_segment::face::FaceParser::from_bytes_with_input(
            &model_bytes,
            args.face_size,
        )?;
        let img = image::load_from_memory(&bytes)?;
        let labeled = parser.parse(&img)?;

        let mut groups = img2cycle_segment::face::face_groups();
        if args.parts_main {
            groups.retain(|(name, _)| {
                matches!(
                    *name,
                    "face" | "hair" | "eyes" | "brows" | "nose" | "mouth" | "lips"
                )
            });
        }

        let mut set =
            img2cycle_core::run_pipeline_from_labeled_mask(&labeled, &groups, &opts)?;
        if let Some(k) = args.top {
            for epicycle in &mut set.epicycles {
                epicycle.terms.truncate(k);
            }
        }
        if let Some(path) = &args.mask {
            // Dump the class map so the labels can be inspected.
            let mask = image::GrayImage::from_raw(
                labeled.width,
                labeled.height,
                labeled.labels.clone(),
            )
            .ok_or("mask buffer mismatch")?;
            save_mask(&mask, path)?;
        }
        return emit(set, &args);
    }

    // Segmentation: Otsu by default, or a runtime-loaded ONNX model.
    let mask = match &args.segment_model {
        Some(model_path) => {
            let seg = img2cycle_segment::Segmenter::from_path(model_path)?;
            let img = image::load_from_memory(&bytes)?;
            Some(seg.mask(&img, args.segment_threshold)?)
        }
        None => None,
    };

    let mut set = match &mask {
        Some(m) => img2cycle_core::run_pipeline_from_mask(m, &opts)?,
        None => img2cycle_core::run_pipeline(&bytes, &opts)?,
    };

    if let Some(path) = &args.mask {
        match &mask {
            Some(m) => save_mask(m, path)?,
            None => save_mask(&img2cycle_core::segment_mask(&bytes, &opts)?, path)?,
        }
    }

    if let Some(k) = args.top {
        for epicycle in &mut set.epicycles {
            epicycle.terms.truncate(k);
        }
    }

    emit(set, &args)
}

/// Save a binary mask, refusing formats that would silently alter it.
///
/// A mask is two values per pixel, so anything lossy is wrong by construction.
/// This exists because `save()` dispatches on the file extension and would
/// happily write a lossy AVIF (or a format this build cannot read back) without
/// a word of warning.
///
/// The allowed set is deliberately small. It was derived by testing, not from
/// the format list: `qoi`, `gif`, `ico` and `hdr` all reject the `L8` colour
/// type that a mask is, and `tga` is write-only here (no magic-byte sniffing),
/// so every one of those fails either at write time or at read-back.
fn save_mask(mask: &image::GrayImage, path: &std::path::Path) -> Result<(), Box<dyn std::error::Error>> {
    use image::ImageFormat;

    const ALLOWED: [&str; 4] = ["png", "bmp", "tiff", "pnm"];

    let extension = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    if !extension.is_empty() && !ALLOWED.contains(&extension.as_str()) {
        let reason = match ImageFormat::from_extension(&extension) {
            Some(ImageFormat::Jpeg) => "it is lossy, but a mask is two discrete values per pixel",
            Some(ImageFormat::Tga) | Some(ImageFormat::Avif) => {
                "this build can write it but cannot read it back"
            }
            Some(_) => "its encoder does not support the single-channel (L8) colour type of a mask",
            None => "the extension is not a recognised image format",
        };
        return Err(format!(
            "refusing to write the mask as .{extension}: {reason}. \
             Use one of: png, bmp, tiff, pnm."
        )
        .into());
    }

    mask.save(path)?;
    Ok(())
}

/// Serialise the result and print the optional timing summary.
fn emit(set: img2cycle_core::EpicycleSet, args: &Args) -> Result<(), Box<dyn std::error::Error>> {
    let json = if args.pretty {
        serde_json::to_string_pretty(&set)?
    } else {
        serde_json::to_string(&set)?
    };

    match &args.output {
        Some(path) => fs::write(path, json)?,
        None => println!("{json}"),
    }

    if args.stats {
        let s = &set.stats;
        eprintln!(
            "decode={} segment={} contour={} fft={} total={} (ms)",
            fmt_ms(s.decode_ms),
            fmt_ms(s.segment_ms),
            fmt_ms(s.contour_ms),
            fmt_ms(s.fft_ms),
            fmt_ms(s.total_ms),
        );
    }

    Ok(())
}

fn fmt_ms(value: Option<f64>) -> String {
    value
        .map(|v| format!("{v:.2}"))
        .unwrap_or_else(|| "n/a".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blank_mask() -> image::GrayImage {
        image::GrayImage::from_pixel(8, 8, image::Luma([255u8]))
    }

    #[test]
    fn mask_writes_lossless_formats() {
        for ext in ["png", "bmp", "tiff", "pnm"] {
            let path = std::env::temp_dir().join(format!("img2cycle_mask_ok.{ext}"));
            let _ = std::fs::remove_file(&path);
            save_mask(&blank_mask(), &path)
                .unwrap_or_else(|e| panic!("{ext} should be writable: {e}"));
            assert!(path.exists(), "{ext} produced no file");
            let _ = std::fs::remove_file(&path);
        }
    }

    #[test]
    fn mask_rejects_formats_that_cannot_hold_a_binary_mask() {
        // jpg is lossy; qoi/gif/ico/hdr reject L8; tga/avif are write-only.
        for ext in ["jpg", "qoi", "gif", "ico", "hdr", "tga", "avif"] {
            let path = std::env::temp_dir().join(format!("img2cycle_mask_bad.{ext}"));
            let _ = std::fs::remove_file(&path);
            let err = save_mask(&blank_mask(), &path)
                .expect_err(&format!(".{ext} must be rejected"))
                .to_string();
            assert!(err.starts_with("refusing to write"), "{ext}: {err}");
            assert!(!path.exists(), "{ext} must not produce a file");
        }
    }
}
