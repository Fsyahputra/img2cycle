//! `img2cycle-segment` — optional learned foreground segmentation.
//!
//! This crate exists so the core stays tiny. It runs a U²-Net style ONNX
//! saliency model (typically `u2netp.onnx`, ~4.6 MB) and returns a binary
//! mask, which can be handed straight to
//! [`img2cycle_core::run_pipeline_from_mask`].
//!
//! The model file is **never** embedded in the library. The caller supplies
//! the bytes — from disk in a CLI, or from `fetch()` in a browser — so the
//! deployed bundle stays small and the model can be cached separately.

pub mod face;

use std::path::Path;

use img2cycle_core::Error;
use tract_onnx::prelude::*;

/// Side length the u2netp model expects.
pub const MODEL_INPUT: usize = 320;

/// ImageNet normalisation used by U²-Net training.
const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];

pub struct Segmenter {
    model: std::sync::Arc<TypedRunnableModel>,
}

impl Segmenter {
    /// Load a model from `.onnx` bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Error> {
        let model = tract_onnx::onnx()
            .model_for_read(&mut std::io::Cursor::new(bytes))
            .map_err(|e| Error::Model(format!("onnx parse: {e}")))?
            // u2netp has a fixed 1x3x320x320 input; pinning it lets the
            // optimiser fold everything down to a static plan.
            .with_input_fact(0, f32::fact([1, 3, MODEL_INPUT, MODEL_INPUT]).into())
            .map_err(|e| Error::Model(format!("onnx input fact: {e}")))?
            .into_optimized()
            .map_err(|e| Error::Model(format!("onnx optimise: {e}")))?
            .into_runnable()
            .map_err(|e| Error::Model(format!("onnx runnable: {e}")))?;

        Ok(Segmenter { model })
    }

    /// Load a model from a file path.
    pub fn from_path(path: impl AsRef<Path>) -> Result<Self, Error> {
        let path = path.as_ref();
        if !path.exists() {
            return Err(Error::Model(format!(
                "model file not found: {} (download u2netp.onnx first)",
                path.display()
            )));
        }
        let bytes = std::fs::read(path).map_err(|e| {
            Error::Model(format!("cannot read {}: {e}", path.display()))
        })?;
        Self::from_bytes(&bytes)
    }

    /// Predict a saliency mask for `image`, thresholded at `threshold`
    /// (`0..=1`). Output pixels are `255` for foreground, `0` for background,
    /// with the same dimensions as the input.
    pub fn mask(&self, image: &image::DynamicImage, threshold: f32) -> Result<image::GrayImage, Error> {
        let (w, h) = (image.width(), image.height());
        let rgb = image.to_rgb8();
        let resized = image::imageops::resize(
            &rgb,
            MODEL_INPUT as u32,
            MODEL_INPUT as u32,
            image::imageops::FilterType::Triangle,
        );

        // HWC -> CHW, scaled to [0,1] then normalised.
        let mut input = tract_ndarray::Array4::<f32>::zeros((1, 3, MODEL_INPUT, MODEL_INPUT));
        for (x, y, px) in resized.enumerate_pixels() {
            for c in 0..3 {
                let v = px.0[c] as f32 / 255.0;
                input[[0, c, y as usize, x as usize]] = (v - MEAN[c]) / STD[c];
            }
        }

        let outputs = self
            .model
            .run(tvec!(tract_onnx::prelude::Tensor::from(input).into()))
            .map_err(|e| Error::Model(format!("onnx run: {e}")))?;

        // U²-Net emits several side outputs plus a fused one; the fused map is
        // the first output. Values are roughly in [0,1].
        let output = outputs
            .first()
            .ok_or_else(|| Error::Decode("model produced no output".into()))?;
        let saliency = output
            .to_plain_array_view::<f32>()
            .map_err(|e| Error::Model(format!("onnx output type: {e}")))?;

        let (sh, sw) = (saliency.shape()[2], saliency.shape()[3]);
        let mut small = image::GrayImage::new(sw as u32, sh as u32);
        let mut min = f32::INFINITY;
        let mut max = f32::NEG_INFINITY;
        for y in 0..sh {
            for x in 0..sw {
                let v = saliency[[0, 0, y, x]];
                min = min.min(v);
                max = max.max(v);
                small.put_pixel(x as u32, y as u32, image::Luma([0u8]));
            }
        }

        // Rescale to [0,1] before thresholding: some exports are not already
        // normalised, and a raw `> 0.5` test would then select everything.
        let span = (max - min).max(1e-6);
        for y in 0..sh {
            for x in 0..sw {
                let v = (saliency[[0, 0, y, x]] - min) / span;
                let px = if v >= threshold { 255 } else { 0 };
                small.put_pixel(x as u32, y as u32, image::Luma([px]));
            }
        }

        Ok(image::imageops::resize(
            &small,
            w,
            h,
            image::imageops::FilterType::Nearest,
        ))
    }
}
