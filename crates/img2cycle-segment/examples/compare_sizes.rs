//! Side-by-side visual comparison of face-parsing input sizes.
//!
//! Produces one PNG: the source face, then the class map for each size laid
//! out in a grid. The point is to answer "is the big picture still there?"
//! without reading numbers.
//!
//! cargo run --release -p img2cycle-segment --example compare_sizes -- \
//!     models/bisenet_resnet18.onnx portrait.jpg out.png

use img2cycle_segment::face::{FaceParser, CLASS_NAMES};

/// Distinct, readable colours per class (background stays near-black).
fn palette() -> Vec<[u8; 3]> {
    let mut p = vec![[12, 12, 16]; CLASS_NAMES.len()];
    let hues = [
        [240, 200, 170], // skin
        [255, 120, 120], // nose
        [255, 255, 120], // eye_g
        [120, 220, 255], // l_eye
        [120, 220, 255], // r_eye
        [255, 200, 90],  // l_brow
        [255, 200, 90],  // r_brow
        [200, 160, 120], // l_ear
        [200, 160, 120], // r_ear
        [140, 90, 90],   // mouth
        [230, 80, 120],  // u_lip
        [230, 80, 120],  // l_lip
        [120, 80, 200],  // hair
        [100, 100, 100], // hat
        [255, 240, 100], // ear_r
        [160, 200, 160], // neck_l
        [180, 180, 170], // neck
        [80, 110, 200],  // cloth
    ];
    for (i, c) in hues.iter().enumerate() {
        p[i + 1] = *c;
    }
    p
}

fn colorize(labels: &[u8], w: u32, h: u32) -> image::RgbImage {
    let pal = palette();
    let mut out = image::RgbImage::new(w, h);
    for (i, &l) in labels.iter().enumerate() {
        let c = pal[(l as usize).min(pal.len() - 1)];
        out.put_pixel((i as u32) % w, (i as u32) / w, image::Rgb([c[0], c[1], c[2]]));
    }
    out
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let model = args.get(1).expect("usage: compare_sizes MODEL IMAGE OUT.png");
    let input = args.get(2).expect("usage: compare_sizes MODEL IMAGE OUT.png");
    let out = args.get(3).expect("usage: compare_sizes MODEL IMAGE OUT.png");

    let bytes = std::fs::read(model)?;
    let img = image::open(input)?;
    let (w, h) = (img.width(), img.height());

    let sizes = [128usize, 192, 256, 320, 384, 512];
    let cols = 4usize;
    let rows = (sizes.len() + 1).div_ceil(cols);
    let pad = 8u32;
    let cw = 512u32;
    let ch = 512u32; // normalised cell so shapes are comparable

    let mut sheet: image::RgbImage = image::RgbImage::from_pixel(
        cols as u32 * cw + (cols as u32 + 1) * pad,
        rows as u32 * ch + (rows as u32 + 1) * pad,
        image::Rgb([24, 24, 28]),
    );

    // Cell 0: the source, resized to the cell.
    let src = image::imageops::resize(&img.to_rgb8(), cw, ch, image::imageops::FilterType::Triangle);
    image::imageops::replace(&mut sheet, &src, pad as i64, pad as i64);

    for (i, &size) in sizes.iter().enumerate() {
        let parser = FaceParser::from_bytes_with_input(&bytes, size)?;
        let labeled = parser.parse(&img)?;
        let colored = colorize(&labeled.labels, w, h);
        let cell = image::imageops::resize(&colored, cw, ch, image::imageops::FilterType::Nearest);

        let idx = i + 1;
        let x = pad + (idx as u32 % cols as u32) * (cw + pad);
        let y = pad + (idx as u32 / cols as u32) * (ch + pad);
        image::imageops::replace(&mut sheet, &cell, x as i64, y as i64);
        println!("cell {idx}: input {size}");
    }

    sheet.save(out)?;
    println!("wrote {out}");
    Ok(())
}
