use img2cycle_core::{run_pipeline_from_labeled_mask, PipelineOptions};
use img2cycle_segment::face::{face_groups, FaceParser};

fn colour(class: u8) -> [u8; 3] {
    match class {
        1 => [230, 190, 160],  // skin
        2 => [80, 60, 40],     // nose
        3 => [0, 0, 0],        // eye_g / glasses
        4 | 5 => [40, 40, 220],// eyes
        6 | 7 => [140, 60, 20],// brows
        8 | 9 => [200, 150, 120],
        10 => [120, 20, 20],   // mouth
        11 | 12 => [240, 60, 60], // lips
        13 => [40, 30, 20],    // hair
        14 => [30, 30, 30],    // hat
        15 => [255, 220, 0],   // earrings
        16 => [200, 200, 200],
        17 => [215, 175, 145], // neck
        18 => [60, 90, 160],   // cloth
        _ => [0, 0, 0],
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let model = &args[1];
    let input = &args[2];
    let out_prefix = &args[3];

    let img = image::open(input)?.to_rgba8();
    let parser = FaceParser::from_path(model)?;
    let labeled = parser.parse(&image::DynamicImage::ImageRgba8(img.clone()))?;

    // 1. Colour overlay of the raw class map.
    let mut overlay = img.clone();
    for (i, &l) in labeled.labels.iter().enumerate() {
        let x = (i as u32) % labeled.width;
        let y = (i as u32) / labeled.width;
        if l == 0 {
            continue;
        }
        let px = overlay.get_pixel_mut(x, y);
        let c = colour(l);
        px.0[0] = ((px.0[0] as u16 + c[0] as u16) / 2) as u8;
        px.0[1] = ((px.0[1] as u16 + c[1] as u16) / 2) as u8;
        px.0[2] = ((px.0[2] as u16 + c[2] as u16) / 2) as u8;
    }
    overlay.save(format!("{out_prefix}_labels.png"))?;

    // 2. Independent outline render driven only by the JSON contract:
    //    screen = viewport_origin + (z * scale + offset) * viewport_size
    let opts = PipelineOptions::default();
    let set = run_pipeline_from_labeled_mask(&labeled, &face_groups(), &opts)?;

    let (w, h) = (labeled.width as f32, labeled.height as f32);
    let mut canvas = image::RgbaImage::new(w as u32, h as u32);
    for px in canvas.pixels_mut() {
        *px = image::Rgba([12, 12, 16, 255]);
    }

    for e in &set.epicycles {
        let Some(label) = e.label.as_deref() else { continue };
        let base = match label.split('#').next().unwrap_or(label) {
            "face" => [230, 190, 160],
            "nose" => [255, 140, 60],
            "eyes" => [90, 200, 255],
            "brows" => [255, 220, 90],
            "mouth" => [255, 80, 80],
            "lips" => [255, 60, 140],
            "hair" => [120, 110, 230],
            "ears" => [200, 150, 120],
            "neck" => [150, 170, 200],
            "cloth" => [90, 140, 200],
            "hat" => [160, 160, 160],
            "glasses" => [120, 255, 200],
            _ => [130, 130, 130],
        };
        // Sample the model directly; transform places it in image space.
        for i in 0..1200 {
            let t = i as f64 / 1200.0;
            let z = e.sample(t);
            let nx = z.re * e.transform.scale + e.transform.offset.re;
            let ny = z.im * e.transform.scale + e.transform.offset.im;
            let px = (nx * w as f64).round() as i32;
            let py = (ny * h as f64).round() as i32;
            for dx in -1..=1 {
                for dy in -1..=1 {
                    let x = px + dx;
                    let y = py + dy;
                    if x >= 0 && y >= 0 && (x as u32) < labeled.width && (y as u32) < labeled.height {
                        canvas.put_pixel(
                            x as u32,
                            y as u32,
                            image::Rgba([base[0], base[1], base[2], 255]),
                        );
                    }
                }
            }
        }
    }
    canvas.save(format!("{out_prefix}_recon.png"))?;

    println!(
        "wrote {out_prefix}_labels.png and {out_prefix}_recon.png ({} epicycles)",
        set.epicycles.len()
    );
    Ok(())
}
