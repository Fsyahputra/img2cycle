//! AWS Lambda handler for `img2cycle`.
//!
//! Custom runtime (`provided.al2023`): the binary must be named `bootstrap`.
//! One invocation is one image; the response is the same version-2 epicycle
//! JSON the CLI emits, so consumers see a single contract everywhere.
//!
//! Two shapes are accepted, distinguished by the event itself:
//!
//! - **Direct invocation** (`aws lambda invoke`, any AWS SDK) — the payload is
//!   the request JSON directly:
//!   ```json
//!   { "image_base64": "...", "mode": "face", "top": 64 }
//!   ```
//! - **Function URL** (payload format 2.0) — the request JSON sits in `body`,
//!   and the reply is an HTTP response with a real status code. A shared
//!   secret, when `IMG2CYCLE_TOKEN` is set, must arrive in the
//!   `x-img2cycle-token` header.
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
use serde::{Deserialize, Serialize};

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
    /// The shared secret was missing or wrong (Function URL deployments).
    Unauthorized,
    /// Anything else from the pipeline.
    Pipeline(String),
}

impl std::fmt::Display for Failure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Failure::InvalidInput(msg) => write!(f, "{msg}"),
            Failure::NoForeground => write!(f, "no foreground object found in the image"),
            Failure::ModelUnavailable(msg) => write!(f, "{msg}"),
            Failure::Unauthorized => {
                write!(f, "missing or invalid x-img2cycle-token header")
            }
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
            Failure::Unauthorized => "Unauthorized",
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

#[derive(Debug, Clone, Copy, Default, Deserialize, Serialize, PartialEq, Eq)]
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

/// HTTP response in the shape a Function URL expects back.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct FunctionUrlResponse {
    status_code: u16,
    #[serde(skip_serializing_if = "Option::is_none")]
    headers: Option<std::collections::HashMap<String, String>>,
    body: String,
    is_base64_encoded: bool,
}

fn json_headers() -> std::collections::HashMap<String, String> {
    let mut headers = std::collections::HashMap::new();
    headers.insert("content-type".to_string(), "application/json".to_string());
    headers
}

/// Header-only view used for the token check, so both invocation styles can be
/// authorised before any parsing work happens.
fn headers_of(value: &serde_json::Value) -> std::collections::HashMap<String, String> {
    value
        .get("headers")
        .and_then(|h| serde_json::from_value(h.clone()).ok())
        .unwrap_or_default()
}

/// Shared secret check. Returns `Err` when a token is configured and does not
/// match, or is missing entirely.
///
/// This is a filter, not real authentication: anyone who learns the URL and the
/// token can call it. It exists so a deployed demo is not trivially found and
/// billed against, and it is documented as such.
fn check_token(headers: &std::collections::HashMap<String, String>) -> Result<(), Failure> {
    let Ok(expected) = std::env::var("IMG2CYCLE_TOKEN") else {
        return Ok(()); // no token configured: open (matches AuthType NONE)
    };
    if expected.is_empty() {
        return Ok(());
    }
    let provided = headers
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("x-img2cycle-token"))
        .map(|(_, v)| v.as_str());
    match provided {
        Some(value) if constant_time_eq(value.as_bytes(), expected.as_bytes()) => Ok(()),
        _ => Err(Failure::Unauthorized),
    }
}

/// Compare without an early exit, so timing does not reveal the length of the
/// matching prefix. The inputs here are short, but this is cheap to do right.
fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// Pull the request JSON out of either invocation style.
fn request_from_event(value: &serde_json::Value) -> Result<Request, Failure> {
    // Function URL: the request lives in `body` (base64 or plain).
    if let Some(body) = value.get("body").and_then(|b| b.as_str()) {
        let raw = if value
            .get("isBase64Encoded")
            .and_then(|b| b.as_bool())
            .unwrap_or(false)
        {
            base64::engine::general_purpose::STANDARD
                .decode(body)
                .map_err(|e| Failure::InvalidInput(format!("body is not valid base64: {e}")))?
        } else {
            body.as_bytes().to_vec()
        };
        return serde_json::from_slice::<Request>(&raw)
            .map_err(|e| Failure::InvalidInput(format!("body is not a valid request: {e}")));
    }

    // Direct invocation: the event *is* the request.
    serde_json::from_value::<Request>(value.clone())
        .map_err(|e| Failure::InvalidInput(format!("event is not a valid request: {e}")))
}

/// Thin async shell: destructure the event, log the outcome, hand the CPU work
/// to a blocking thread so a 500 ms inference never sits on a runtime worker.
///
/// Returns `serde_json::Value` because the reply shape depends on the caller:
/// a Function URL wants an HTTP envelope, a direct invocation wants bare JSON.
async fn handler(event: LambdaEvent<serde_json::Value>) -> Result<serde_json::Value, Failure> {
    let (value, context) = event.into_parts();
    let started = Instant::now();
    let via_url = value.get("body").is_some();

    let headers = headers_of(&value);
    if let Err(err) = check_token(&headers) {
        tracing::warn!(
            request_id = %context.request_id,
            "rejected: missing or wrong token"
        );
        return respond(Err(err), via_url);
    }

    let request = match request_from_event(&value) {
        Ok(r) => r,
        Err(err) => {
            tracing::warn!(request_id = %context.request_id, error = %err, "bad request");
            return respond(Err(err), via_url);
        }
    };

    let mode = request.mode;
    // Move the work off the runtime worker: inference is ~500 ms of SIMD.
    match tokio::task::spawn_blocking(move || process(request)).await {
        Ok(Ok(set)) => {
            tracing::info!(
                request_id = %context.request_id,
                mode = ?mode,
                parts = set.epicycles.len(),
                ms = started.elapsed().as_secs_f64() * 1000.0,
                "ok"
            );
            respond(Ok(set), via_url)
        }
        Ok(Err(err)) => {
            tracing::warn!(
                request_id = %context.request_id,
                mode = ?mode,
                error = %err,
                ms = started.elapsed().as_secs_f64() * 1000.0,
                "failed"
            );
            respond(Err(err), via_url)
        }
        Err(join) => {
            tracing::error!(request_id = %context.request_id, error = %join, "worker panicked");
            respond(
                Err(Failure::Pipeline(format!("pipeline task failed: {join}"))),
                via_url,
            )
        }
    }
}

/// Shape the outcome for the caller.
///
/// A Function URL must return an envelope, including for errors — an HTTP
/// client needs a status code, and returning `Err` there would surface as a
/// generic 502 instead of a useful 400/401/422.
///
/// A direct invocation (`aws lambda invoke`, any SDK) must instead return
/// `Err(Failure)`, because that is what makes Lambda mark the invocation as
/// failed: the runtime then posts `errorType`/`errorMessage` to
/// `/invocation/{id}/error` and sets `FunctionError`. Wrapping it in `Ok`
/// would report success with an error object inside, which callers ignore.
fn respond(result: Result<EpicycleSet, Failure>, via_url: bool) -> Result<serde_json::Value, Failure> {
    if via_url {
        Ok(reply(result, true))
    } else {
        result.map(|set| reply(Ok(set), false))
    }
}

/// Build the reply in the shape the caller expects.
///
/// A Function URL needs `{statusCode, headers, body}`; a direct invocation must
/// return the bare object, because that is what `aws lambda invoke` writes to
/// its output file and what SDK callers deserialise.
///
/// Errors become an HTTP status *and* the `errorType`/`errorMessage` body, so a
/// browser caller sees a real 4xx/5xx instead of a 200 with an error inside.
fn reply(result: Result<EpicycleSet, Failure>, via_url: bool) -> serde_json::Value {
    if !via_url {
        // Direct invocation: bare JSON. For errors this matches the shape the
        // runtime would have produced, so existing callers keep working.
        return match result {
            Ok(set) => serde_json::to_value(&set).unwrap_or_else(|e| error_body(&Failure::Pipeline(
                format!("cannot serialise result: {e}"),
            ))),
            Err(err) => error_body(&err),
        };
    }

    let (status, body) = match result {
        Ok(set) => (
            200u16,
            serde_json::to_string(&set).unwrap_or_else(|e| {
                format!("{{\"errorType\":\"PipelineError\",\"errorMessage\":\"{e}\"}}")
            }),
        ),
        Err(err) => (diagnostic_status(&err), serde_json::to_string(&error_body(&err)).unwrap_or_default()),
    };

    serde_json::to_value(FunctionUrlResponse {
        status_code: status,
        headers: Some(json_headers()),
        body,
        is_base64_encoded: false,
    })
    .unwrap_or_default()
}

/// `{ "errorType": ..., "errorMessage": ... }` for a failure.
fn error_body(failure: &Failure) -> serde_json::Value {
    let diagnostic = lambda_runtime::Diagnostic::from(match failure {
        Failure::InvalidInput(m) => Failure::InvalidInput(m.clone()),
        Failure::NoForeground => Failure::NoForeground,
        Failure::ModelUnavailable(m) => Failure::ModelUnavailable(m.clone()),
        Failure::Unauthorized => Failure::Unauthorized,
        Failure::Pipeline(m) => Failure::Pipeline(m.clone()),
    });
    serde_json::json!({
        "errorType": diagnostic.error_type,
        "errorMessage": diagnostic.error_message,
    })
}

/// HTTP status for a failure taxonomy. Keeps "your request was wrong" (4xx)
/// distinct from "the service is broken" (5xx) for browser callers.
fn diagnostic_status(failure: &Failure) -> u16 {
    match failure {
        Failure::InvalidInput(_) => 400,
        Failure::Unauthorized => 401,
        Failure::NoForeground => 422,
        Failure::ModelUnavailable(_) => 503,
        Failure::Pipeline(_) => 500,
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

    // --- invocation-shape handling ---------------------------------------

    fn request_json(mode: Mode) -> String {
        serde_json::json!({
            "image_base64": base64::engine::general_purpose::STANDARD.encode(sample_png()),
            "mode": mode,
            "top": 8,
        })
        .to_string()
    }

    #[test]
    fn direct_invocation_payload_is_the_request_itself() {
        let value: serde_json::Value = serde_json::from_str(&request_json(Mode::Otsu)).unwrap();
        let request = request_from_event(&value).expect("direct payload parses");
        assert_eq!(request.mode, Mode::Otsu);
        assert_eq!(request.top, Some(8));
    }

    #[test]
    fn function_url_payload_is_unwrapped_from_body() {
        let value = serde_json::json!({
            "version": "2.0",
            "headers": {"x-img2cycle-token": "abc"},
            "body": request_json(Mode::Otsu),
            "isBase64Encoded": false,
        });
        let request = request_from_event(&value).expect("function url payload parses");
        assert_eq!(request.mode, Mode::Otsu);
    }

    #[test]
    fn function_url_body_may_be_base64_encoded() {
        let body = base64::engine::general_purpose::STANDARD.encode(request_json(Mode::Otsu));
        let value = serde_json::json!({
            "headers": {},
            "body": body,
            "isBase64Encoded": true,
        });
        assert!(request_from_event(&value).is_ok());
    }

    #[test]
    fn token_check_rejects_when_configured_and_wrong() {
        // Clean up on drop so other tests are unaffected.
        struct EnvGuard;
        impl Drop for EnvGuard {
            fn drop(&mut self) {
                std::env::remove_var("IMG2CYCLE_TOKEN");
            }
        }
        let _guard = EnvGuard;
        std::env::set_var("IMG2CYCLE_TOKEN", "s3cret");

        let mut wrong = std::collections::HashMap::new();
        wrong.insert("x-img2cycle-token".to_string(), "nope".to_string());
        assert!(matches!(check_token(&wrong), Err(Failure::Unauthorized)));

        let mut missing = std::collections::HashMap::new();
        missing.insert("content-type".to_string(), "application/json".to_string());
        assert!(matches!(check_token(&missing), Err(Failure::Unauthorized)));

        let mut right = std::collections::HashMap::new();
        right.insert("X-Img2Cycle-Token".to_string(), "s3cret".to_string());
        assert!(check_token(&right).is_ok(), "header lookup must be case-insensitive");

        std::env::remove_var("IMG2CYCLE_TOKEN");
        assert!(check_token(&missing).is_ok(), "no token configured means open");
    }

    #[test]
    fn constant_time_eq_matches_std_behaviour() {
        assert!(constant_time_eq(b"abc", b"abc"));
        assert!(!constant_time_eq(b"abc", b"abd"));
        assert!(!constant_time_eq(b"abc", b"ab"));
        assert!(constant_time_eq(b"", b""));
    }

    #[test]
    fn function_url_reply_is_an_http_envelope() {
        let set = process(request(Mode::Otsu, Some(4))).expect("pipeline");
        let value = reply(Ok(set), true);
        assert_eq!(value["statusCode"], 200);
        assert_eq!(value["isBase64Encoded"], false);
        // body is the version-2 contract, as a string
        let body: serde_json::Value =
            serde_json::from_str(value["body"].as_str().expect("body is a string")).unwrap();
        assert_eq!(body["version"], 2);
    }

    #[test]
    fn function_url_reply_maps_failures_to_status_codes() {
        let bad = reply(Err(Failure::InvalidInput("nope".into())), true);
        assert_eq!(bad["statusCode"], 400);

        let unauth = reply(Err(Failure::Unauthorized), true);
        assert_eq!(unauth["statusCode"], 401);

        let empty = reply(Err(Failure::NoForeground), true);
        assert_eq!(empty["statusCode"], 422);

        let model = reply(Err(Failure::ModelUnavailable("gone".into())), true);
        assert_eq!(model["statusCode"], 503);

        // The body keeps errorType/errorMessage, so clients can branch on it.
        let body: serde_json::Value =
            serde_json::from_str(bad["body"].as_str().unwrap()).unwrap();
        assert_eq!(body["errorType"], "InvalidInput");
    }

    #[test]
    fn direct_invocation_reply_stays_bare_json() {
        let set = process(request(Mode::Otsu, Some(4))).expect("pipeline");
        let value = reply(Ok(set), false);
        // No envelope: callers of `aws lambda invoke` get the object itself.
        assert_eq!(value["version"], 2);
        assert!(value.get("statusCode").is_none());
        assert!(value.get("body").is_none());

        let err = reply(Err(Failure::InvalidInput("nope".into())), false);
        assert_eq!(err["errorType"], "InvalidInput");
        assert!(err.get("statusCode").is_none());
    }
}
