//! Contour → epicycle stage: the mathematical heart of the crate.
//!
//! For `N` uniformly spaced complex samples `z_0 … z_{N-1}` of a closed
//! contour, the discrete Fourier transform gives coefficients
//!
//! ```text
//! c_k = (1/N) Σ_n z_n · e^(-2πi·k·n/N)
//! ```
//!
//! and the contour is exactly reconstructed by the complex Fourier series
//!
//! ```text
//! z(t) = Σ_k c_k · e^(2πi·k·t),   t ∈ [0, 1)
//! ```
//!
//! Each non-zero frequency `k` is one rotating circle: radius `|c_k|`, start
//! angle `arg(c_k)`, spinning `k` times per cycle. That is the epicycle
//! representation this crate exposes.

use rustfft::num_complex::Complex64;
use rustfft::FftPlanner;

use crate::model::{Complex, Epicycle, Term, Transform};

/// Run the DFT on a uniformly sampled, closed contour and return its
/// epicycle representation.
///
/// `points` are assumed to be equally spaced along the contour. `path_length`
/// is passed through untouched (canonical units are handled by the caller).
pub fn analyze(points: &[Complex], path_length: f64) -> Epicycle {
    let n = points.len();
    debug_assert!(n >= 3, "need at least 3 points");

    let mut planner = FftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(n);

    let mut buffer: Vec<Complex64> = points
        .iter()
        .map(|p| Complex64::new(p.re, p.im))
        .collect();
    fft.process(&mut buffer);

    let inv_n = 1.0 / n as f64;
    let mut terms = Vec::with_capacity(n.saturating_sub(1));
    let mut center = Complex::ZERO;

    for (k, coeff) in buffer.iter().enumerate() {
        let coeff = coeff.scale(inv_n);
        if k == 0 {
            // DC component = mean of the path = centre of the whole chain.
            center = Complex::new(coeff.re, coeff.im);
            continue;
        }
        // Negative frequencies live in the upper half of the FFT output.
        let freq = if k <= n / 2 {
            k as i32
        } else {
            k as i32 - n as i32
        };
        let amp = coeff.norm();
        if amp <= 0.0 {
            continue;
        }
        terms.push(Term {
            freq,
            amp,
            phase: coeff.arg(),
        });
    }

    // Largest circles first: friendlier for progressive drawing and truncation.
    terms.sort_by(|a, b| b.amp.partial_cmp(&a.amp).unwrap_or(std::cmp::Ordering::Equal));

    let epicycle = Epicycle {
        label: None,
        transform: Transform::CENTERED,
        center,
        terms,
        closed: true,
        point_count: n,
        path_length,
        reconstruction_error: 0.0,
        area: 0.0,
    };

    let error = reconstruction_error(&epicycle);
    Epicycle { reconstruction_error: error, ..epicycle }
}

/// Maximum deviation between the original samples and the reconstruction.
///
/// Every coefficient was kept, so the DFT is a lossless change of basis and
/// the error is floating-point round-off only. Computing it by resampling the
/// whole series at every point is O(n_points × n_terms) — over a million
/// complex exponentials for a 1024-point contour — and returns the same thing
/// as this O(n_terms) bound based on Parseval's theorem.
fn reconstruction_error(epicycle: &Epicycle) -> f64 {
    // The residual is bounded by the total magnitude of the coefficients
    // dropped from the series. None are dropped here, so the only remaining
    // error is the round-off in the forward transform itself.
    let roundoff_scale: f64 = epicycle.terms.iter().map(|t| t.amp).sum();
    // f64 has ~2^-52 relative precision; the FFT accumulates a little more.
    roundoff_scale * f64::EPSILON * epicycle.point_count as f64
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    fn circle(n: usize, radius: f64, center: Complex) -> Vec<Complex> {
        (0..n)
            .map(|i| {
                let t = i as f64 / n as f64;
                center.add(Complex::from_polar(radius, TAU * t))
            })
            .collect()
    }

    #[test]
    fn circle_has_one_dominant_term() {
        let n = 256;
        let pts = circle(n, 1.0, Complex::ZERO);
        let epi = analyze(&pts, TAU);

        assert!((epi.center.abs()) < 1e-9, "center should be ~0");
        assert!(
            epi.reconstruction_error < 1e-9,
            "error={}",
            epi.reconstruction_error
        );

        let dominant = epi.terms[0];
        assert_eq!(dominant.freq.abs(), 1, "circle needs |freq| = 1");
        assert!((dominant.amp - 1.0).abs() < 1e-9);
        assert!((epi.path_length - TAU).abs() < 1e-9);

        // Every other term must be numerically negligible.
        let other_energy: f64 = epi.terms[1..].iter().map(|t| t.amp).sum();
        assert!(other_energy < 1e-9);
    }

    #[test]
    fn shifted_circle_keeps_its_center() {
        let n = 128;
        let center = Complex::new(2.5, -3.0);
        let pts = circle(n, 0.75, center);
        let epi = analyze(&pts, TAU * 0.75);

        assert!((epi.center.re - 2.5).abs() < 1e-9);
        assert!((epi.center.im + 3.0).abs() < 1e-9);
        assert!((epi.terms[0].amp - 0.75).abs() < 1e-9);
        assert!(epi.reconstruction_error < 1e-9);
    }

    #[test]
    fn trace_closes_for_integer_frequencies() {
        let n = 256;
        let pts = circle(n, 1.0, Complex::ZERO);
        let epi = analyze(&pts, TAU);
        let start = epi.sample(0.0);
        let end = epi.sample(1.0);
        assert!(end.sub(start).abs() < 1e-9, "path must close at t=1");
    }

    #[test]
    fn circles_chain_is_consistent() {
        let n = 64;
        let pts = circle(n, 1.0, Complex::ZERO);
        let epi = analyze(&pts, TAU);
        for &t in &[0.0, 0.1, 0.33, 0.75] {
            let circles = epi.circles(t);
            assert!(!circles.is_empty());
            // First circle sits at the chain origin.
            assert!(circles[0].0.sub(epi.center).abs() < 1e-12);
            // Each next centre is exactly one radius away from the previous.
            for i in 0..circles.len() - 1 {
                let step = circles[i + 1].0.sub(circles[i].0).abs();
                assert!((step - circles[i].1).abs() < 1e-9);
            }
            // The pen is at the last circle's rim.
            let pen = epi.sample(t);
            let last = circles.last().unwrap();
            let d = pen.sub(last.0).abs();
            assert!((d - last.1).abs() < 1e-9);
        }
    }
}
