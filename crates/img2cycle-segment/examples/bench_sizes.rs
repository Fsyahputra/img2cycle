//! Compare face-parsing input sizes: time, group IoU, and blob counts.
//!
//! The outline only needs the big picture, so a smaller network input may be
//! just as usable at a fraction of the cost. This measures that instead of
//! guessing.
//!
//! cargo run --release -p img2cycle-segment --example bench_sizes -- \
//!     models/bisenet_resnet18.onnx img1.jpg [img2.jpg ...]

use std::time::Instant;

use img2cycle_segment::face::{face_groups, FaceParser, FACE_INPUT};

fn iou(a: &[u8], b: &[u8], classes: &[u8]) -> f64 {
    let (mut inter, mut union) = (0usize, 0usize);
    for (x, y) in a.iter().zip(b) {
        let in_a = classes.contains(x);
        let in_b = classes.contains(y);
        inter += (in_a && in_b) as usize;
        union += (in_a || in_b) as usize;
    }
    if union == 0 {
        f64::NAN
    } else {
        inter as f64 / union as f64
    }
}

/// Count 4-connected blobs, so a fragmented part is visible in the numbers.
fn blobs(labels: &[u8], w: usize, h: usize, classes: &[u8]) -> usize {
    let mut seen = vec![false; labels.len()];
    let mut stack = Vec::new();
    let mut n = 0;
    for start in 0..labels.len() {
        if seen[start] || !classes.contains(&labels[start]) {
            continue;
        }
        n += 1;
        seen[start] = true;
        stack.push(start);
        while let Some(i) = stack.pop() {
            let (x, y) = (i % w, i / w);
            let mut push = |j: usize| {
                if !seen[j] && classes.contains(&labels[j]) {
                    seen[j] = true;
                    stack.push(j);
                }
            };
            if x > 0 {
                push(i - 1);
            }
            if x + 1 < w {
                push(i + 1);
            }
            if y > 0 {
                push(i - w);
            }
            if y + 1 < h {
                push(i + w);
            }
        }
    }
    n
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let model = args.get(1).expect("usage: bench_sizes MODEL IMAGE...");
    let images: Vec<String> = args[2..].to_vec();
    assert!(!images.is_empty(), "need at least one image");

    let bytes = std::fs::read(model)?;
    let groups = face_groups();
    let sizes = [128, 192, 256, 320, 384, 512];

    for path in &images {
        let img = image::open(path)?;
        println!("\n### {}", path);
        println!("size  load_ms  infer_ms   mean_iou  min_iou  blobs");

        // Reference first: 512 is the export resolution, so everything else is
        // scored against it.
        let reference = {
            let parser = FaceParser::from_bytes_with_input(&bytes, FACE_INPUT)?;
            parser.parse(&img)?.labels
        };

        for &size in &sizes {
            let t = Instant::now();
            let parser = FaceParser::from_bytes_with_input(&bytes, size)?;
            let load_ms = t.elapsed().as_secs_f64() * 1e3;

            let _ = parser.parse(&img)?; // warm up
            let t = Instant::now();
            let labeled = parser.parse(&img)?;
            let infer_ms = t.elapsed().as_secs_f64() * 1e3;

            let (w, h) = (labeled.width as usize, labeled.height as usize);

            let (mut sum, mut n, mut min) = (0.0, 0, f64::INFINITY);
            let mut blob_total = 0usize;
            for (_, classes) in &groups {
                let v = iou(&reference, &labeled.labels, classes);
                if !v.is_nan() {
                    sum += v;
                    n += 1;
                    min = min.min(v);
                }
                blob_total += blobs(&labeled.labels, w, h, classes);
            }
            let mean = if n > 0 { sum / n as f64 } else { f64::NAN };

            println!(
                "{size:4}  {load_ms:7.1}  {infer_ms:8.1}   {mean:7.3}  {min:7.3}  {blob_total}"
            );
        }
    }
    Ok(())
}
