use img2cycle_core::{run_pipeline_from_labeled_mask, PipelineOptions};
use img2cycle_segment::face::{face_groups, FaceParser, CLASS_NAMES};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let model = &args[1];
    let input = &args[2];

    let parser = FaceParser::from_path(model)?;
    let img = image::open(input)?;
    let labeled = parser.parse(&img)?;

    // Class histogram makes it obvious whether the model actually ran.
    let mut hist = [0u64; 19];
    for &l in &labeled.labels {
        hist[l as usize] += 1;
    }
    let total: u64 = hist.iter().sum();
    println!("classes present:");
    for (i, &c) in hist.iter().enumerate() {
        if c > 0 {
            println!(
                "  {:2} {:10} {:7.2}%",
                i,
                CLASS_NAMES[i],
                100.0 * c as f64 / total as f64
            );
        }
    }

    let opts = PipelineOptions::default();
    let set = run_pipeline_from_labeled_mask(&labeled, &face_groups(), &opts)?;
    println!("\nepicycles: {}", set.epicycles.len());
    for e in &set.epicycles {
        println!(
            "  {:10} area={:.4} scale={:.4} offset=({:.3},{:.3}) terms={}",
            e.label.as_deref().unwrap_or("-"),
            e.area,
            e.transform.scale,
            e.transform.offset.re,
            e.transform.offset.im,
            e.terms.len()
        );
    }
    Ok(())
}
