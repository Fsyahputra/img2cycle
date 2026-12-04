//! Public data model shared between the core pipeline and the styling layer.
//!
//! Everything here is pure mathematics in a canonical coordinate space:
//! the contour is centred on its centroid and scaled so that its farthest
//! point sits at distance `1.0` from the origin (unit circle). There are no
//! pixel coordinates, colours, widths or animation parameters in this model —
//! mapping to screen space is entirely up to the layer above.

use serde::Serialize;

/// A plain complex number (`a + bi`), serialised as `{ "re": .., "im": .. }`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Default)]
pub struct Complex {
    pub re: f64,
    pub im: f64,
}

impl Complex {
    pub const ZERO: Complex = Complex { re: 0.0, im: 0.0 };

    #[inline]
    pub fn new(re: f64, im: f64) -> Self {
        Complex { re, im }
    }

    /// `r * e^(i * theta)`
    #[inline]
    pub fn from_polar(r: f64, theta: f64) -> Self {
        Complex {
            re: r * theta.cos(),
            im: r * theta.sin(),
        }
    }

    #[inline]
    pub fn abs(self) -> f64 {
        self.re.hypot(self.im)
    }

    #[inline]
    pub fn arg(self) -> f64 {
        self.im.atan2(self.re)
    }

    #[inline]
    #[allow(clippy::should_implement_trait)]
    pub fn add(self, other: Complex) -> Complex {
        Complex::new(self.re + other.re, self.im + other.im)
    }

    #[inline]
    #[allow(clippy::should_implement_trait)]
    pub fn sub(self, other: Complex) -> Complex {
        Complex::new(self.re - other.re, self.im - other.im)
    }

    #[inline]
    pub fn scale(self, s: f64) -> Complex {
        Complex::new(self.re * s, self.im * s)
    }
}

impl std::ops::Add for Complex {
    type Output = Complex;
    #[inline]
    fn add(self, rhs: Complex) -> Complex {
        Complex::new(self.re + rhs.re, self.im + rhs.im)
    }
}

impl std::ops::Sub for Complex {
    type Output = Complex;
    #[inline]
    fn sub(self, rhs: Complex) -> Complex {
        Complex::new(self.re - rhs.re, self.im - rhs.im)
    }
}

impl std::ops::Mul<f64> for Complex {
    type Output = Complex;
    #[inline]
    fn mul(self, rhs: f64) -> Complex {
        Complex::new(self.re * rhs, self.im * rhs)
    }
}

/// One rotating vector of the epicycle chain.
///
/// `freq` is an integer (guaranteed by the DFT), so every circle completes a
/// whole number of turns per cycle: the path always closes at `t = 1`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Term {
    /// Integer angular frequency. Negative values spin in the opposite
    /// direction (and are required to reproduce asymmetric shapes).
    pub freq: i32,
    /// Radius of this circle.
    pub amp: f64,
    /// Start angle at `t = 0`, in radians.
    pub phase: f64,
}

/// A single closed contour expressed as a chain of rotating circles.
///
/// The reconstruction contract is:
///
/// ```text
/// z(t) = center + Σ_k amp_k · e^( i · (2π · freq_k · t + phase_k) ),  t ∈ [0, 1)
/// ```
///
/// `terms` is sorted by `amp` descending, so the first term is the largest
/// circle. The layer above can evaluate `z(t)` directly, or reconstruct the
/// position of every individual circle with a running sum.
#[derive(Debug, Clone, Serialize)]
pub struct Epicycle {
    /// DC component (mean of the path). With canonical normalisation this is
    /// approximately `{ 0, 0 }`, but it is kept so the formula stays generic.
    pub center: Complex,
    pub terms: Vec<Term>,
    /// Whether the contour is closed (always true for Fourier epicycles).
    pub closed: bool,
    /// Number of points used for the DFT (a power of two).
    pub point_count: usize,
    /// Total length of the contour in canonical units (`2π` ≈ unit circle).
    pub path_length: f64,
    /// Maximum absolute deviation between the original points and the
    /// reconstruction, in canonical units. Lower is better.
    pub reconstruction_error: f64,
}

impl Epicycle {
    /// Position of the pen at phase `t` (one full cycle is `t : 0 -> 1`).
    pub fn sample(&self, t: f64) -> Complex {
        let mut z = self.center;
        for term in &self.terms {
            let angle = std::f64::consts::TAU * term.freq as f64 * t + term.phase;
            z = z.add(Complex::from_polar(term.amp, angle));
        }
        z
    }

    /// Trace the pen over `[t0, t1)` with `steps` samples.
    pub fn trace(&self, t0: f64, t1: f64, steps: usize) -> Vec<Complex> {
        if steps == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(steps);
        let dt = (t1 - t0) / steps as f64;
        for i in 0..steps {
            out.push(self.sample(t0 + dt * i as f64));
        }
        out
    }

    /// Positions of every circle at phase `t`: for each term, the centre of
    /// the circle and its radius. Useful for rendering the epicycle chain.
    pub fn circles(&self, t: f64) -> Vec<(Complex, f64)> {
        let mut out = Vec::with_capacity(self.terms.len());
        let mut cursor = self.center;
        for term in &self.terms {
            let angle = std::f64::consts::TAU * term.freq as f64 * t + term.phase;
            out.push((cursor, term.amp));
            cursor = cursor.add(Complex::from_polar(term.amp, angle));
        }
        out
    }
}

/// Optional stage timings. Only populated on native targets; `None` inside
/// WebAssembly, where the standard clock is unavailable.
#[derive(Debug, Clone, Default, Serialize)]
pub struct Stats {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decode_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub segment_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub contour_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fft_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_ms: Option<f64>,
}

/// The final, styling-agnostic result of the pipeline.
#[derive(Debug, Clone, Serialize)]
pub struct EpicycleSet {
    pub version: u32,
    pub epicycles: Vec<Epicycle>,
    pub stats: Stats,
}
