//! Pipeline configuration and errors.

use std::fmt;

/// Knobs for the raster → contour stage. All values are resolution-relative
/// where it makes sense, so the same settings work on any image size.
#[derive(Debug, Clone)]
pub struct PipelineOptions {
    /// Number of points used for the DFT. Rounded up to the nearest power of
    /// two (minimum 16, maximum 65536).
    pub sample_points: usize,
    /// Douglas–Peucker tolerance as a fraction of the contour's bounding-box
    /// diagonal. `0.0` disables simplification.
    pub simplify_eps: f64,
    /// Explicit binarisation threshold (`0..=255`). `None` uses Otsu.
    pub threshold: Option<u8>,
}

impl Default for PipelineOptions {
    fn default() -> Self {
        PipelineOptions {
            sample_points: 1024,
            simplify_eps: 0.0,
            threshold: None,
        }
    }
}

impl PipelineOptions {
    /// Clamp `sample_points` to a power of two in `[16, 65536]`.
    pub fn effective_sample_points(&self) -> usize {
        self.sample_points.clamp(16, 65536).next_power_of_two()
    }
}

#[derive(Debug)]
pub enum Error {
    /// The input bytes could not be decoded as an image.
    Decode(String),
    /// A segmentation model could not be loaded or run.
    Model(String),
    /// No foreground object was found (empty or uniform image).
    NoForeground,
    /// The extracted contour was too small to analyse.
    ContourTooSmall(usize),
    /// Invalid option combination.
    InvalidOptions(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Decode(msg) => write!(f, "failed to decode image: {msg}"),
            Error::Model(msg) => write!(f, "segmentation model: {msg}"),
            Error::NoForeground => write!(f, "no foreground object found in image"),
            Error::ContourTooSmall(n) => {
                write!(f, "contour has only {n} point(s); need at least 3")
            }
            Error::InvalidOptions(msg) => write!(f, "invalid options: {msg}"),
        }
    }
}

impl std::error::Error for Error {}
