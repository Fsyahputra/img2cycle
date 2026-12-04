use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let path = &args[1];
    let input = &args[2];
    let reps: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(3);

    let t = Instant::now();
    let bytes = std::fs::read(path)?;
    println!("read      {:7.1} ms  ({} MiB)", t.elapsed().as_secs_f64() * 1e3, bytes.len() >> 20);

    let t = Instant::now();
    let parser = img2cycle_segment::face::FaceParser::from_bytes(&bytes)?;
    println!("load      {:7.1} ms  <- cold start", t.elapsed().as_secs_f64() * 1e3);

    let img = image::open(input)?;
    // warm-up
    let _ = parser.parse(&img)?;
    for i in 0..reps {
        let t = Instant::now();
        let labeled = parser.parse(&img)?;
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let nonzero = labeled.labels.iter().filter(|&&l| l != 0).count();
        println!("infer {i}   {:7.1} ms  ({}x{}, {nonzero} foreground px)", ms, labeled.width, labeled.height);
    }
    Ok(())
}
