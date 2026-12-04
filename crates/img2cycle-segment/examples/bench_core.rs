//! Where does the core pipeline spend its time on a face mask?
//!
//! The CLI reports `contour≈790 ms` for a labelled face mask, which is larger
//! than the model itself. This attributes that time.

use std::time::Instant;

use img2cycle_core::internals::{
    connected_region_crops, epicycle_from_crop, mask_for_classes,
};
use img2cycle_core::{run_pipeline_from_labeled_mask, PipelineOptions};
use img2cycle_segment::face::{face_groups, FaceParser};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let model = &args[1];
    let input = &args[2];

    let bytes = std::fs::read(model)?;
    let parser = FaceParser::from_bytes(&bytes)?;
    let img = image::open(input)?;
    let labeled = parser.parse(&img)?;
    let groups = face_groups();
    let opts = PipelineOptions::default();
    println!(
        "mask {}x{} = {} px, {} groups",
        labeled.width,
        labeled.height,
        labeled.width as u64 * labeled.height as u64,
        groups.len()
    );

    // 1. mask_for_classes for every group.
    let t = Instant::now();
    let masks: Vec<_> = groups
        .iter()
        .map(|(_, classes)| mask_for_classes(&labeled, classes))
        .collect();
    println!(
        "mask_for_classes x{}  {:7.1} ms",
        groups.len(),
        t.elapsed().as_secs_f64() * 1e3
    );

    // 2. connected components for every group.
    let t = Instant::now();
    let comps: Vec<_> = masks
        .iter()
        .map(|m| connected_region_crops(m, 4, 8))
        .collect();
    let n: usize = comps.iter().map(|c| c.len()).sum();
    println!(
        "connected_region_crops x{}  {:7.1} ms  ({} components)",
        groups.len(),
        t.elapsed().as_secs_f64() * 1e3,
        n
    );

    // 3. contour extraction, one call per component.
    let t = Instant::now();
    let mut ok = 0;
    for cs in &comps {
        for c in cs {
            if epicycle_from_crop(
                &c.mask,
                "x",
                labeled.width,
                labeled.height,
                c.origin.0 as f32,
                c.origin.1 as f32,
                &opts,
            )
            .is_ok()
            {
                ok += 1;
            }
        }
    }
    println!(
        "epicycle_from_crop x{}  {:7.1} ms",
        ok,
        t.elapsed().as_secs_f64() * 1e3
    );

    // 4. the whole thing, for reference.
    let t = Instant::now();
    let set = run_pipeline_from_labeled_mask(&labeled, &groups, &opts)?;
    println!(
        "full pipeline x1  {:7.1} ms  ({} epicycles)",
        t.elapsed().as_secs_f64() * 1e3,
        set.epicycles.len()
    );
    Ok(())
}
