use std::fs;
use std::path::PathBuf;

use clap::Parser;
use img2cycle_core::PipelineOptions;

/// Turn an image into a chain of epicycles and print the numeric model as JSON.
#[derive(Debug, Parser)]
#[command(name = "img2cycle", version, about)]
struct Args {
    /// Input image (PNG, JPEG, WebP, …).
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

    /// Also write the segmentation mask (object = white) to this PNG.
    /// This is what the pipeline treated as the subject.
    #[arg(long)]
    mask: Option<PathBuf>,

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

    let mut set = img2cycle_core::run_pipeline(&bytes, &opts)?;

    if let Some(path) = &args.mask {
        let mask = img2cycle_core::segment_mask(&bytes, &opts)?;
        mask.save(path)?;
    }

    if let Some(k) = args.top {
        for epicycle in &mut set.epicycles {
            epicycle.terms.truncate(k);
        }
    }

    let json = if args.pretty {
        serde_json::to_string_pretty(&set)?
    } else {
        serde_json::to_string(&set)?
    };

    match args.output {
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
