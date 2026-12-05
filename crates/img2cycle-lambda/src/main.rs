//! AWS Lambda handler for `img2cycle`.
//!
//! Custom runtime (`provided.al2023`): the binary must be named `bootstrap`.
//! One invocation is one image; the response is the same version-2 epicycle
//! JSON the CLI emits, so consumers see a single contract everywhere.
//!
//! ```json
//! { "image_base64": "...", "mode": "face", "top": 64 }
//! ```
//!
//! # Why the model is cached, not loaded per request
//!
//! Lambda reuses an execution environment across invocations. Loading the
//! 50 MiB face model on every call would pay the read + ONNX parse + graph
//! optimisation each time (~200 ms, more under load). The [`OnceLock`] below
//! pays it once per environment.
//!
//! Only a *successful* load is cached. A missing model fails fast anyway
//! (`from_path` stats the file first), while caching a failure could leave a
//! warm environment permanently unable to serve an otherwise healthy deploy.

use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use base64::Engine as _;
use img2cycle_core::{EpicycleSet, PipelineOptions};
use img2cycle_segment::face::FaceParser;
use img2cycle_segment::Segmenter;
use lambda_runtime::{service_fn, LambdaEvent};
use serde::Deserialize;

/// Where the models live when the code is deployed. `/var/task` is the Lambda
/// task root; locally the same relative path works from the repo root.
const FACE_MODEL_REL: &str = "models/bisenet_resnet18_main.onnx";
const SEGMENT_MODEL_REL: &str = "models/u2netp.onnx";

/// Env overrides, useful for pointing at a different model without repackaging.
const FACE_MODEL_ENV: &str = "IMG2CYCLE_FACE_MODEL";
const SEGMENT_MODEL_ENV: &str = "IMG2CYCLE_SEGMENT_MODEL";

/// Cached per execution environment. Only successful loads are stored.
static FACE_PARSER: OnceLock<Arc<FaceParser>> = OnceLock::new();
static SEGMENTER: OnceLock<Arc<Segmenter>> = OnceLock::new();

/// Handler error with a stable, client-visible `errorType`.
///
/// Without this, `lambda_runtime` derives `errorType` from
/// `std::any::type_name`, so callers would see
/// `&alloc::boxed::Box<dyn core::error::Error …>` — useless for deciding
/// whether to retry. The variants let a client distinguish "your request was
/// malformed" from "the service is misconfigured".
#[derive(Debug)]
enum Failure {
    /// The payload could not be decoded (not base64, not an image).
    InvalidInput(String),
    /// No foreground was found; the image is blank or uniform.
    NoForeground,
    /// The face/saliency model is missing or failed to load.
    ModelUnavailable(String),
    /// Anything else from the pipeline.
    Pipeline(String),
}

impl std::fmt::Display for Failure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Failure::InvalidInput(msg) => write!(f, "{msg}"),
            Failure::NoForeground => write!(f, "no foreground object found in the image"),
            Failure::ModelUnavailable(msg) => write!(f, "{msg}"),
            Failure::Pipeline(msg) => write!(f, "{msg}"),
        }
    }
}

impl std::error::Error for Failure {}

impl From<Failure> for lambda_runtime::Diagnostic {
    fn from(failure: Failure) -> Self {
        let error_type = match &failure {
            Failure::InvalidInput(_) => "InvalidInput",
            Failure::NoForeground => "NoForeground",
            Failure::ModelUnavailable(_) => "ModelUnavailable",
            Failure::Pipeline(_) => "PipelineError",
        };
        lambda_runtime::Diagnostic {
            error_type: error_type.to_string(),
            error_message: failure.to_string(),
        }
    }
}

/// Map a core pipeline error onto the client-facing taxonomy.
fn pipeline_failure(err: img2cycle_core::Error) -> Failure {
    match err {
        img2cycle_core::Error::Decode(msg) => Failure::InvalidInput(format!("cannot decode image: {msg}")),
        img2cycle_core::Error::NoForeground => Failure::NoForeground,
        img2cycle_core::Error::Model(msg) => Failure::ModelUnavailable(msg),
        other => Failure::Pipeline(other.to_string()),
    }
}

#[derive(Debug, Clone, Copy, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
enum Mode {
    /// Otsu + largest connected component. No model, ~14 MiB peak.
    #[default]
    Otsu,
    /// u2netp saliency model (4.4 MiB file, ~198 MiB peak).
    Segment,
    /// BiSeNet face parts (50 MiB file, ~163 MiB peak).
    Face,
}

/// Invocation payload. Only `image_base64` is required.
#[derive(Debug, Deserialize)]
struct Request {
    /// Base64 of the encoded image (PNG/JPEG/WebP/GIF). A `data:` URL prefix
    /// is tolerated, as is whitespace from `base64` CLI output.
    image_base64: String,

    /// Segmentation strategy. Defaults to `otsu`.
    #[serde(default)]
    mode: Mode,

    /// Keep only the K largest Fourier terms per part (styling truncation).
    /// Full output is ~830 KiB for a portrait; `64` brings it to ~54 KiB.
    top: Option<usize>,

    /// Explicit Otsu threshold (0-255). Ignored by `segment` and `face`.
    threshold: Option<u8>,

    /// FFT sample count; rounded up to a power of two, clamped to 16..=65536.
    points: Option<usize>,

    /// Douglas–Peucker tolerance as a fraction of the bounding-box diagonal.
    eps: Option<f64>,

    /// Face mode only: restrict to eyes, brows, nose, mouth, lips, face, hair.
    #[serde(default)]
    parts_main: bool,
}

#[tokio::main]
async fn main() -> Result<(), lambda_runtime::Error> {
    lambda_runtime::tracing::init_default_subscriber();
    lambda_runtime::run(service_fn(handler)).await
}

/// Thin async shell: destructure the event, log the outcome, hand the CPU work
/// to a blocking thread so a 500 ms inference never sits on a runtime worker.
async fn handler(event: LambdaEvent<Request>) -> Result<EpicycleSet, Failure> {
    let (request, context) = event.into_parts();
    let started = Instant::now();
    let mode = request.mode;

    let result = tokio::task::spawn_blocking(move || process(request)).await;

    match &result {
        Ok(Ok(set)) => tracing::info!(
            request_id = %context.request_id,
            mode = ?mode,
            parts = set.epicycles.len(),
            ms = started.elapsed().as_secs_f64() * 1000.0,
            "ok"
        ),
        Ok(Err(err)) => tracing::warn!(
            request_id = %context.request_id,
            mode = ?mode,
            error = %err,
            ms = started.elapsed().as_secs_f64() * 1000.0,
            "failed"
        ),
        Err(join) => tracing::error!(
            request_id = %context.request_id,
            mode = ?mode,
            error = %join,
            "worker panicked"
        ),
    }

    match result {
        Ok(inner) => inner,
        Err(join) => Err(Failure::Pipeline(format!("pipeline task failed: {join}"))),
    }
}

/// The whole pipeline, synchronous. Split out so it can be unit-tested without
/// a Lambda `Context` and without the runtime.
fn process(request: Request) -> Result<EpicycleSet, Failure> {
    let bytes = decode_base64(&request.image_base64)?;

    let options = PipelineOptions {
        sample_points: request.points.unwrap_or(1024),
        simplify_eps: request.eps.unwrap_or(0.0),
        threshold: request.threshold,
    };

    let mut set = match request.mode {
        Mode::Face => run_face(&bytes, &options, request.parts_main)?,
        Mode::Segment => run_segment(&bytes, &options)?,
        Mode::Otsu => img2cycle_core::run_pipeline(&bytes, &options).map_err(pipeline_failure)?,
    };

    if let Some(k) = request.top {
        for epicycle in &mut set.epicycles {
            epicycle.terms.truncate(k);
        }
    }

    Ok(set)
}

fn run_face(
    bytes: &[u8],
    options: &PipelineOptions,
    parts_main: bool,
) -> Result<EpicycleSet, Failure> {
    let parser = face_parser()?;
    let image = decode_image(bytes)?;
    let labeled = parser.parse(&image).map_err(pipeline_failure)?;

    let mut groups = img2cycle_segment::face::face_groups();
    if parts_main {
        groups.retain(|(name, _)| {
            matches!(
                *name,
                "face" | "hair" | "eyes" | "brows" | "nose" | "mouth" | "lips"
            )
        });
    }

    img2cycle_core::run_pipeline_from_labeled_mask(&labeled, &groups, options)
        .map_err(pipeline_failure)
}

fn run_segment(bytes: &[u8], options: &PipelineOptions) -> Result<EpicycleSet, Failure> {
    let segmenter = segmenter()?;
    let image = decode_image(bytes)?;
    let mask = segmenter.mask(&image, 0.5).map_err(pipeline_failure)?;
    img2cycle_core::run_pipeline_from_mask(&mask, options).map_err(pipeline_failure)
}

/// Decode once, with a message that blames the payload rather than the model.
fn decode_image(bytes: &[u8]) -> Result<image::DynamicImage, Failure> {
    image::load_from_memory(bytes)
        .map_err(|err| Failure::InvalidInput(format!("cannot decode image: {err}")))
}

/// Cached face parser, populated on first successful load.
fn face_parser() -> Result<Arc<FaceParser>, Failure> {
    if let Some(parser) = FACE_PARSER.get() {
        return Ok(Arc::clone(parser));
    }

    let path = resolve_model(FACE_MODEL_ENV, FACE_MODEL_REL);
    let started = Instant::now();
    let parser = Arc::new(
        FaceParser::from_path(&path)
            .map_err(|err| Failure::ModelUnavailable(format!("face model unavailable: {err}")))?,
    );
    tracing::info!(
        path = %path.display(),
        ms = started.elapsed().as_secs_f64() * 1000.0,
        "face model loaded (cold)"
    );

    // If two invocations raced here, either parser is equivalent; keep the first.
    Ok(Arc::clone(FACE_PARSER.get_or_init(|| parser)))
}

fn segmenter() -> Result<Arc<Segmenter>, Failure> {
    if let Some(segmenter) = SEGMENTER.get() {
        return Ok(Arc::clone(segmenter));
    }

    let path = resolve_model(SEGMENT_MODEL_ENV, SEGMENT_MODEL_REL);
    let started = Instant::now();
    let segmenter = Arc::new(
        Segmenter::from_path(&path)
            .map_err(|err| Failure::ModelUnavailable(format!("saliency model unavailable: {err}")))?,
    );
    tracing::info!(
        path = %path.display(),
        ms = started.elapsed().as_secs_f64() * 1000.0,
        "saliency model loaded (cold)"
    );

    Ok(Arc::clone(SEGMENTER.get_or_init(|| segmenter)))
}

/// Env override, then `/var/task/<rel>` (deployed), then `<rel>` (local runs
/// from the repo root).
fn resolve_model(env_var: &str, relative: &str) -> PathBuf {
    if let Ok(path) = std::env::var(env_var) {
        if !path.is_empty() {
            return PathBuf::from(path);
        }
    }
    let deployed = Path::new("/var/task").join(relative);
    if deployed.exists() {
        return deployed;
    }
    PathBuf::from(relative)
}

/// Base64 decode, tolerating a `data:` URL prefix and the newlines that the
/// `base64` CLI inserts every 76 characters.
fn decode_base64(input: &str) -> Result<Vec<u8>, Failure> {
    let trimmed = input.trim();
    let payload = match trimmed.strip_prefix("data:") {
        Some(rest) => rest.split_once(',').map(|(_, data)| data).ok_or_else(|| {
            Failure::InvalidInput("image_base64 looks like a data URL but has no comma".into())
        })?,
        None => trimmed,
    };

    let cleaned: String = payload.chars().filter(|c| !c.is_ascii_whitespace()).collect();
    if cleaned.is_empty() {
        return Err(Failure::InvalidInput("image_base64 is empty".into()));
    }

    base64::engine::general_purpose::STANDARD
        .decode(cleaned)
        .map_err(|err| Failure::InvalidInput(format!("image_base64 is not valid base64: {err}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Cargo runs tests with the current directory set to this crate, not the
    /// workspace root, so model and fixture paths are resolved from the manifest.
    fn workspace_path(relative: &str) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(relative)
    }

    fn model_present(relative: &str) -> bool {
        workspace_path(relative).exists()
    }

    /// Two-tone PNG: white canvas, black square. Encodes without a model.
    fn sample_png() -> Vec<u8> {
        use image::{GrayImage, Luma};
        let mut img = GrayImage::from_pixel(128, 128, Luma([255u8]));
        for y in 24..104 {
            for x in 24..104 {
                img.put_pixel(x, y, Luma([0u8]));
            }
        }
        let mut out = std::io::Cursor::new(Vec::new());
        image::DynamicImage::ImageLuma8(img)
            .write_to(&mut out, image::ImageFormat::Png)
            .expect("encode png");
        out.into_inner()
    }

    fn request(mode: Mode, top: Option<usize>) -> Request {
        let encoded = base64::engine::general_purpose::STANDARD.encode(sample_png());
        Request {
            image_base64: encoded,
            mode,
            top,
            threshold: None,
            points: None,
            eps: None,
            parts_main: false,
        }
    }

    #[test]
    fn otsu_path_produces_the_v2_contract() {
        let set = process(request(Mode::Otsu, None)).expect("otsu pipeline");
        assert_eq!(set.version, 2);
        assert_eq!(set.epicycles.len(), 1);
        assert!(set.epicycles[0].terms.len() > 100);
    }

    #[test]
    fn top_truncates_terms() {
        let full = process(request(Mode::Otsu, None)).expect("full run");
        let cut = process(request(Mode::Otsu, Some(16))).expect("truncated run");
        assert_eq!(cut.epicycles[0].terms.len(), 16);
        assert!(full.epicycles[0].terms.len() > 16);
    }

    #[test]
    fn response_serialises_to_epicycle_json() {
        let set = process(request(Mode::Otsu, Some(8))).expect("otsu pipeline");
        let json = serde_json::to_value(&set).expect("serialise");
        assert_eq!(json["version"], 2);
        assert!(json["epicycles"][0]["transform"]["scale"].is_number());
        assert_eq!(json["epicycles"][0]["terms"].as_array().unwrap().len(), 8);
    }

    #[test]
    fn data_url_prefix_and_newlines_are_tolerated() {
        let encoded = base64::engine::general_purpose::STANDARD.encode(sample_png());
        let wrapped: String = encoded
            .as_bytes()
            .chunks(76)
            .map(|chunk| String::from_utf8_lossy(chunk).to_string())
            .collect::<Vec<_>>()
            .join("\n");

        let direct = decode_base64(&encoded).expect("plain base64");
        let prefixed = decode_base64(&format!("data:image/png;base64,{wrapped}")).expect("data url");
        assert_eq!(direct, prefixed);
        assert_eq!(direct, sample_png());
    }

    #[test]
    fn bad_base64_is_rejected_with_a_clear_message() {
        let err = decode_base64("not base64 !!!").unwrap_err().to_string();
        assert!(err.contains("not valid base64"), "{err}");
    }

    /// Only runs when the model has been fetched (`tools/fetch_models.sh`).
    ///
    /// Points the handler at the workspace model via the env override, because
    /// `resolve_model` looks for `/var/task/models/…` then a repo-relative path,
    /// neither of which holds when cargo runs the test from the crate directory.
    #[test]
    fn face_path_produces_labelled_parts_when_the_model_exists() {
        if !model_present(FACE_MODEL_REL) {
            eprintln!("skipping: {FACE_MODEL_REL} not present");
            return;
        }
        let portrait = std::fs::read(workspace_path("examples/out/source/portrait.jpg"));
        let Ok(bytes) = portrait else {
            eprintln!("skipping: portrait fixture missing");
            return;
        };

        std::env::set_var(FACE_MODEL_ENV, workspace_path(FACE_MODEL_REL));

        let set = process(Request {
            image_base64: base64::engine::general_purpose::STANDARD.encode(bytes),
            mode: Mode::Face,
            top: Some(64),
            threshold: None,
            points: None,
            eps: None,
            parts_main: false,
        })
        .expect("face pipeline");

        assert!(set.epicycles.len() >= 5, "got {}", set.epicycles.len());
        assert!(set.epicycles.iter().all(|e| e.label.is_some()));
        assert!(set.epicycles.iter().all(|e| e.terms.len() <= 64));
    }
}
