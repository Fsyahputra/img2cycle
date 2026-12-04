use img2cycle_segment::Segmenter;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let model = &args[1];
    let input = &args[2];
    let out = &args[3];
    let thresh: f32 = args.get(4).map(|s| s.parse().unwrap()).unwrap_or(0.5);

    let seg = Segmenter::from_path(model)?;
    let img = image::open(input)?;
    let mask = seg.mask(&img, thresh)?;
    mask.save(out)?;

    let fg = mask.pixels().filter(|p| p.0[0] > 0).count();
    let total = (mask.width() * mask.height()) as usize;
    println!(
        "mask {}x{}  foreground={:.1}%  -> {}",
        mask.width(),
        mask.height(),
        100.0 * fg as f64 / total as f64,
        out
    );
    Ok(())
}
