//! BiSeNet face parsing: 19-class CelebAMask-HQ semantic segmentation.
//!
//! Produces a [`LabeledMask`] the core can turn into per-part epicycles.
//! The model is supplied as bytes by the caller — never embedded.
//!
//! # Class indices
//!
//! An ONNX file stores weights and tensor shapes, **not** class names: the
//! output is `[1, 19, H, W]` and nothing in the 52 MB graph says what channel
//! 14 means. The order is defined by whatever produced the *training masks*.
//!
//! These weights are `zllrunning/face-parsing.PyTorch` (mirrored as
//! `thedemons/mirayu-models/bisenet-resnet18-celebamask`), and that repo builds
//! its masks in `prepropess_data.py` with:
//!
//! ```python
//! atts = ['skin', 'l_brow', 'r_brow', 'l_eye', 'r_eye', 'eye_g', 'l_ear',
//!         'r_ear', 'ear_r', 'nose', 'mouth', 'u_lip', 'l_lip', 'neck',
//!         'neck_l', 'cloth', 'hair', 'hat']
//! for l, att in enumerate(atts, 1):     # 1-based
//! ```
//!
//! That is the authority. It is **not** the ordering in the CelebAMask-HQ paper
//! (which puts `nose` at 2 and `hat` at 14) — using that order silently swaps
//! most labels, so `hat` lands on the neck and `hair` on the lips. Verified
//! empirically against real masks before changing this table.
//!
//! | idx | class     | idx | class      |
//! |-----|-----------|-----|------------|
//! | 0   | background| 10  | nose       |
//! | 1   | skin      | 11  | mouth      |
//! | 2   | l_brow    | 12  | u_lip      |
//! | 3   | r_brow    | 13  | l_lip      |
//! | 4   | l_eye     | 14  | neck       |
//! | 5   | r_eye     | 15  | neck_l     |
//! | 6   | eye_g     | 16  | cloth      |
//! | 7   | l_ear     | 17  | hair       |
//! | 8   | r_ear     | 18  | hat        |
//! | 9   | ear_r     |     |            |

use img2cycle_core::{Error, LabeledMask};
use tract_onnx::prelude::*;

/// Side length the stock model was exported at.
pub const FACE_INPUT: usize = 512;

/// Smallest input we are willing to run. Below this the class map turns to
/// mush and small parts (brows, lips) stop being separate blobs.
pub const FACE_INPUT_MIN: usize = 128;

/// CelebAMask-HQ class names, index order.
///
/// Order comes from `prepropess_data.py` in the weights' repository, not from
/// the paper. See the module docs for why that distinction matters.
pub const CLASS_NAMES: [&str; 19] = [
    "background",
    "skin",
    "l_brow",
    "r_brow",
    "l_eye",
    "r_eye",
    "eye_g",
    "l_ear",
    "r_ear",
    "ear_r",
    "nose",
    "mouth",
    "u_lip",
    "l_lip",
    "neck",
    "neck_l",
    "cloth",
    "hair",
    "hat",
];

// Class indices, named so callers do not write magic numbers.
pub const SKIN: u8 = 1;
pub const L_BROW: u8 = 2;
pub const R_BROW: u8 = 3;
pub const L_EYE: u8 = 4;
pub const R_EYE: u8 = 5;
pub const EYE_G: u8 = 6;
pub const L_EAR: u8 = 7;
pub const R_EAR: u8 = 8;
pub const EAR_R: u8 = 9;
pub const NOSE: u8 = 10;
pub const MOUTH: u8 = 11;
pub const U_LIP: u8 = 12;
pub const L_LIP: u8 = 13;
pub const NECK: u8 = 14;
pub const NECK_L: u8 = 15;
pub const CLOTH: u8 = 16;
pub const HAIR: u8 = 17;
pub const HAT: u8 = 18;

/// Groups that make sense as epicycles, paired with their class indices.
///
/// `parts` is the group list handed to
/// [`img2cycle_core::run_pipeline_from_labeled_mask`].
///
/// `ears` keeps both left and right; `earrings` is the model's `ear_r` class,
/// which is genuinely earrings and not an ear.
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

/// The groups `--parts-main` keeps: the ones a viewer expects on a face.
///
/// Kept here rather than in each binary so the CLI and the Lambda cannot drift.
pub const MAIN_GROUPS: [&str; 7] =
    ["face", "hair", "eyes", "brows", "nose", "mouth", "lips"];

/// [`face_groups`] filtered to [`MAIN_GROUPS`].
pub fn face_groups_main() -> Vec<(&'static str, Vec<u8>)> {
    face_groups()
        .into_iter()
        .filter(|(name, _)| MAIN_GROUPS.contains(name))
        .collect()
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

#[cfg(test)]
mod tests {
    use super::*;

    /// The class order is defined by the training-mask script of the weights,
    /// not by the ONNX file (which stores none) and not by the paper (which
    /// differs). This test is the tripwire: swapping two names passes type
    /// checking and every geometry test, and only shows up as a part landing in
    /// the wrong place on a real face.
    #[test]
    fn class_names_match_the_weights_training_script() {
        // Copied verbatim from `prepropess_data.py` in zllrunning/face-parsing.
        let from_script = [
            "skin", "l_brow", "r_brow", "l_eye", "r_eye", "eye_g", "l_ear",
            "r_ear", "ear_r", "nose", "mouth", "u_lip", "l_lip", "neck",
            "neck_l", "cloth", "hair", "hat",
        ];
        assert_eq!(CLASS_NAMES.len(), from_script.len() + 1);
        assert_eq!(CLASS_NAMES[0], "background");
        for (i, name) in from_script.iter().enumerate() {
            assert_eq!(
                CLASS_NAMES[i + 1],
                *name,
                "class {} is {}, but the weights' masks put {name} there",
                i + 1,
                CLASS_NAMES[i + 1],
            );
        }
    }

    /// Every named constant must point at the same slot as the name in
    /// `CLASS_NAMES`, so the constants can stay readable without drifting.
    #[test]
    fn index_constants_agree_with_class_names() {
        let named: [(u8, &str); 18] = [
            (SKIN, "skin"),
            (L_BROW, "l_brow"),
            (R_BROW, "r_brow"),
            (L_EYE, "l_eye"),
            (R_EYE, "r_eye"),
            (EYE_G, "eye_g"),
            (L_EAR, "l_ear"),
            (R_EAR, "r_ear"),
            (EAR_R, "ear_r"),
            (NOSE, "nose"),
            (MOUTH, "mouth"),
            (U_LIP, "u_lip"),
            (L_LIP, "l_lip"),
            (NECK, "neck"),
            (NECK_L, "neck_l"),
            (CLOTH, "cloth"),
            (HAIR, "hair"),
            (HAT, "hat"),
        ];
        for (index, name) in named {
            assert_eq!(CLASS_NAMES[index as usize], name, "constant {name} is off");
        }

        // The constants cover 1..=18 exactly once: no duplicates, no gaps.
        let mut seen: Vec<u8> = named.iter().map(|&(i, _)| i).collect();
        seen.sort_unstable();
        assert_eq!(seen, (1..=18).collect::<Vec<u8>>());
    }

    /// `--parts-main` must keep exactly the expected groups, by name.
    ///
    /// This is a name-level filter, so with a wrong taxonomy it silently kept
    /// the wrong *classes*: under the old table "hair" meant class 13 (lips) and
    /// "mouth" meant class 10 (nose). Comparing names alone would not catch
    /// that, so the expected indices are asserted too.
    #[test]
    fn main_groups_keep_the_expected_classes() {
        let groups = face_groups_main();
        let names: Vec<&str> = groups.iter().map(|(n, _)| *n).collect();
        assert_eq!(
            names,
            vec!["face", "hair", "nose", "eyes", "brows", "mouth", "lips"],
        );

        let find = |name: &str| -> Vec<u8> {
            groups
                .iter()
                .find(|(n, _)| *n == name)
                .map(|(_, c)| c.clone())
                .unwrap_or_else(|| panic!("missing group {name}"))
        };
        assert_eq!(find("hair"), vec![HAIR]);
        assert_eq!(find("mouth"), vec![MOUTH]);
        assert_eq!(find("nose"), vec![NOSE]);
        assert_eq!(find("eyes"), vec![L_EYE, R_EYE]);
        assert_eq!(find("brows"), vec![L_BROW, R_BROW]);
        assert_eq!(find("lips"), vec![U_LIP, L_LIP]);
        assert_eq!(find("face"), vec![SKIN]);

        // The excluded groups must really be absent.
        for excluded in ["neck", "cloth", "glasses", "hat", "earrings", "necklace", "ears"] {
            assert!(
                !names.contains(&excluded),
                "--parts-main must not include {excluded}",
            );
        }
    }

    /// Group names must not collide, and every index they mention must be a
    /// real, non-background class.
    #[test]
    fn face_groups_reference_real_classes() {
        let groups = face_groups();
        let mut names: Vec<&str> = groups.iter().map(|(n, _)| *n).collect();
        let count = names.len();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), count, "duplicate group name");

        for (name, indices) in groups {
            assert!(!indices.is_empty(), "group {name} is empty");
            for &index in &indices {
                assert!(index > 0, "group {name} references background");
                assert!(
                    (index as usize) < CLASS_NAMES.len(),
                    "group {name} references class {index}, out of range",
                );
            }
        }
    }

    /// The anatomical ordering is the property that actually broke. Brows sit
    /// above eyes, eyes above the nose, the nose above the mouth — and the
    /// index order must reflect that top-to-bottom layout, because that is how
    /// the training masks numbered them.
    #[test]
    fn class_order_is_anatomically_plausible() {
        // Written as a list of comparisons rather than bare `assert!(A < B)` on
        // constants, so clippy does not suggest hoisting them into a const
        // block and a failure still names both indices.
        let ordering: [(u8, &str, u8, &str); 10] = [
            (SKIN, "skin", L_BROW, "l_brow"),
            (L_BROW, "l_brow", R_BROW, "r_brow"),
            (R_BROW, "brows", L_EYE, "eyes"),
            (L_EYE, "l_eye", R_EYE, "r_eye"),
            (EYE_G, "eye_g", NOSE, "nose"),
            (NOSE, "nose", MOUTH, "mouth"),
            (MOUTH, "mouth", U_LIP, "u_lip"),
            (L_LIP, "l_lip", NECK, "neck"),
            (NECK, "neck", CLOTH, "cloth"),
            (CLOTH, "cloth", HAT, "hat"),
        ];
        for (lower, lower_name, higher, higher_name) in ordering {
            assert!(
                lower < higher,
                "{lower_name} (class {lower}) should come before {higher_name} (class {higher})",
            );
        }
    }
}
