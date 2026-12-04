//! BiSeNet face parsing: 19-class CelebAMask-HQ semantic segmentation.
//!
//! Produces a [`LabeledMask`] the core can turn into per-part epicycles.
//! The model is supplied as bytes by the caller — never embedded.
//!
//! # Class indices
//!
//! The classic CelebAMask-HQ taxonomy, which is what the widely used
//! `zllrunning/face-parsing.PyTorch` weights (and every ONNX export of them)
//! emit:
//!
//! | idx | class     | idx | class      |
//! |-----|-----------|-----|------------|
//! | 0   | background| 10  | mouth      |
//! | 1   | skin      | 11  | u_lip      |
//! | 2   | nose      | 12  | l_lip      |
//! | 3   | eye_g     | 13  | hair       |
//! | 4   | l_eye     | 14  | hat        |
//! | 5   | r_eye     | 15  | ear_r      |
//! | 6   | l_brow    | 16  | neck_l     |
//! | 7   | r_brow    | 17  | neck       |
//! | 8   | l_ear     | 18  | cloth      |
//! | 9   | r_ear     |     |            |

use img2cycle_core::{Error, LabeledMask};
use tract_onnx::prelude::*;

/// Side length the stock model was exported at.
pub const FACE_INPUT: usize = 512;

/// Smallest input we are willing to run. Below this the class map turns to
/// mush and small parts (brows, lips) stop being separate blobs.
pub const FACE_INPUT_MIN: usize = 128;

/// CelebAMask-HQ class names, index order.
pub const CLASS_NAMES: [&str; 19] = [
    "background",
    "skin",
    "nose",
    "eye_g",
    "l_eye",
    "r_eye",
    "l_brow",
    "r_brow",
    "l_ear",
    "r_ear",
    "mouth",
    "u_lip",
    "l_lip",
    "hair",
    "hat",
    "ear_r",
    "neck_l",
    "neck",
    "cloth",
];

// Class indices, named so callers do not write magic numbers.
pub const SKIN: u8 = 1;
pub const NOSE: u8 = 2;
pub const EYE_G: u8 = 3;
pub const L_EYE: u8 = 4;
pub const R_EYE: u8 = 5;
pub const L_BROW: u8 = 6;
pub const R_BROW: u8 = 7;
pub const L_EAR: u8 = 8;
pub const R_EAR: u8 = 9;
pub const MOUTH: u8 = 10;
pub const U_LIP: u8 = 11;
pub const L_LIP: u8 = 12;
pub const HAIR: u8 = 13;
pub const HAT: u8 = 14;
pub const EAR_R: u8 = 15;
pub const NECK_L: u8 = 16;
pub const NECK: u8 = 17;
pub const CLOTH: u8 = 18;

/// Groups that make sense as epicycles, paired with their class indices.
///
/// `parts` is the group list handed to
/// [`img2cycle_core::run_pipeline_from_labeled_mask`].
pub fn face_groups() -> Vec<(&'static str, Vec<u8>)> {
    vec![
        ("face", vec![SKIN]),
        ("hair", vec![HAIR]),
        ("nose", vec![NOSE]),
        ("eyes", vec![L_EYE, R_EYE]),
        ("brows", vec![L_BROW, R_BROW]),
        ("mouth", vec![MOUTH]),
        ("lips", vec![U_LIP, L_LIP]),
        ("ears", vec![L_EAR, R_EAR]),
        ("neck", vec![NECK]),
        ("cloth", vec![CLOTH]),
        ("glasses", vec![EYE_G]),
        ("hat", vec![HAT]),
        ("earrings", vec![EAR_R]),
        ("necklace", vec![NECK_L]),
    ]
}

pub struct FaceParser {
    model: std::sync::Arc<TypedRunnableModel>,
    /// Square side the network is actually run at.
    input: usize,
}

impl FaceParser {
    /// Load at the export resolution (512).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Error> {
        Self::from_bytes_with_input(bytes, FACE_INPUT)
    }

    /// Load and run at `input` × `input`.
    ///
    /// BiSeNet is fully convolutional apart from its global pooling branch, so
    /// it accepts any multiple-of-32 side. Lower resolutions cost quadratically
    /// less time; the class map is upscaled back to the image afterwards, which
    /// is fine because we only need the outline, not pixel-perfect edges.
    pub fn from_bytes_with_input(bytes: &[u8], input: usize) -> Result<Self, Error> {
        let input = input.max(FACE_INPUT_MIN);
        let model = tract_onnx::onnx()
            .model_for_read(&mut std::io::Cursor::new(bytes))
            .map_err(|e| Error::Model(format!("face onnx parse: {e}")))?
            .with_input_fact(0, f32::fact([1, 3, input, input]).into())
            .map_err(|e| Error::Model(format!("face onnx input: {e}")))?
            .into_optimized()
            .map_err(|e| Error::Model(format!("face onnx optimise: {e}")))?
            .into_runnable()
            .map_err(|e| Error::Model(format!("face onnx runnable: {e}")))?;
        Ok(FaceParser { model, input })
    }

    /// Side length this parser runs at.
    pub fn input_size(&self) -> usize {
        self.input
    }

    pub fn from_path(path: impl AsRef<std::path::Path>) -> Result<Self, Error> {
        let path = path.as_ref();
        if !path.exists() {
            return Err(Error::Model(format!(
                "face model not found: {} (download bisenet_resnet18.onnx first)",
                path.display()
            )));
        }
        let bytes = std::fs::read(path)
            .map_err(|e| Error::Model(format!("cannot read {}: {e}", path.display())))?;
        Self::from_bytes(&bytes)
    }

    /// Segment one face image into the 19 CelebAMask-HQ classes.
    ///
    /// The image should be roughly a face crop; a full body photo will still
    /// run, but the model was trained on face crops.
    pub fn parse(&self, image: &image::DynamicImage) -> Result<LabeledMask, Error> {
        let (w, h) = (image.width(), image.height());
        let rgb = image.to_rgb8();
        let resized = image::imageops::resize(
            &rgb,
            self.input as u32,
            self.input as u32,
            image::imageops::FilterType::Triangle,
        );

        // BiSeNet with a ResNet18 backbone is trained with ImageNet
        // normalisation (the stock `face-parsing.PyTorch` transform):
        // ToTensor then Normalize(mean=[0.485,0.456,0.406],
        // std=[0.229,0.224,0.225]). Skipping this makes the model label
        // almost everything as "skin".
        const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
        const STD: [f32; 3] = [0.229, 0.224, 0.225];

        let mut input = tract_ndarray::Array4::<f32>::zeros((1, 3, self.input, self.input));
        for (x, y, px) in resized.enumerate_pixels() {
            for c in 0..3 {
                let v = px.0[c] as f32 / 255.0;
                input[[0, c, y as usize, x as usize]] = (v - MEAN[c]) / STD[c];
            }
        }

        let outputs = self
            .model
            .run(tvec!(Tensor::from(input).into()))
            .map_err(|e| Error::Model(format!("face onnx run: {e}")))?;
        let output = outputs
            .first()
            .ok_or_else(|| Error::Model("face model produced no output".into()))?;
        let logits = output
            .to_plain_array_view::<f32>()
            .map_err(|e| Error::Model(format!("face onnx output: {e}")))?;

        // Shape is [1, 19, H, W]: argmax over the class axis.
        let shape = logits.shape();
        if shape.len() != 4 {
            return Err(Error::Model(format!("unexpected face output rank {shape:?}")));
        }
        let (classes, oh, ow) = (shape[1], shape[2], shape[3]);

        let mut small = vec![0u8; oh * ow];
        for y in 0..oh {
            for x in 0..ow {
                let mut best = 0usize;
                let mut best_v = f32::NEG_INFINITY;
                for c in 0..classes {
                    let v = logits[[0, c, y, x]];
                    if v > best_v {
                        best_v = v;
                        best = c;
                    }
                }
                // Clamp to the 19 known classes so downstream indexing is safe.
                small[y * ow + x] = (best.min(CLASS_NAMES.len() - 1)) as u8;
            }
        }

        let small_img = image::GrayImage::from_raw(ow as u32, oh as u32, small)
            .ok_or_else(|| Error::Model("face output buffer mismatch".into()))?;
        let upscaled = image::imageops::resize(
            &small_img,
            w,
            h,
            image::imageops::FilterType::Nearest,
        );

        Ok(LabeledMask::new(
            w,
            h,
            upscaled.into_raw(),
            CLASS_NAMES.iter().map(|s| s.to_string()).collect(),
        ))
    }
}
