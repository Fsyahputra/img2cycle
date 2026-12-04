# img2cycle

Turn an image into a chain of rotating circles — an **epicycle** representation of its main outline.

The crate is deliberately **styling-agnostic**: it consumes image bytes and emits pure, normalised mathematics. Mapping that to pixels, colours, stroke widths or animation speed is the caller's job.

```
image bytes ──▶ segment largest foreground (Otsu + connected components)
            ──▶ Suzuki–Abe contour (imageproc)
            ──▶ [Douglas–Peucker] + uniform resampling + normalisation
            ──▶ FFT ──▶ EpicycleSet (JSON)
```

## Workspace

| Crate | Purpose |
| --- | --- |
| `img2cycle-core` | The library: segmentation, contour extraction, FFT/epicycle model. No CLI, no styling. |
| `img2cycle-cli`  | Thin binary: image → JSON. |

## Reconstruction contract

Every contour becomes a chain of terms evaluated with one shared clock:

```text
z(t) = center + Σ_k amp_k · e^( i · (2π · freq_k · t + phase_k) ),  t ∈ [0, 1)
```

- `t = 0 … 1` is **one full cycle** (not seconds); the styling layer chooses animation speed.
- `freq` is an integer (guaranteed by the DFT). Negative values spin the other way and are required for asymmetric shapes.
- Integer frequencies mean the path always closes at `t = 1`, even after truncation.
- All terms share the same `t`, so every circle is synchronised by construction.

### Canonical coordinates

There are no pixel coordinates in the output. Each contour is centred on its centroid and scaled so its farthest point is exactly `1.0` from the origin (unit circle). The styling layer maps it to the screen:

```js
screen_x = origin_x + z.re * scale;
screen_y = origin_y + z.im * scale;
```

## Output

```json
{
  "version": 1,
  "epicycles": [
    {
      "center": { "re": 0.0, "im": 0.0 },
      "terms": [
        { "freq": -1, "amp": 0.997, "phase": -1.629 }
      ],
      "closed": true,
      "point_count": 1024,
      "path_length": 6.476,
      "reconstruction_error": 2.4e-15
    }
  ],
  "stats": { "decode_ms": 12, "segment_ms": 8, "contour_ms": 4, "fft_ms": 3, "total_ms": 27 }
}
```

- `terms` is sorted by `amp` descending (largest circle first) and contains **all** terms.
- `path_length` is in canonical units (`2π` ≈ unit circle).
- `reconstruction_error` is the maximum absolute deviation of the **full** model against the sampled contour. `--top K` only trims the serialised terms for the styling layer; it does not rewrite this value.
- `stats` timings are `null`/absent on WebAssembly (no clock).

## CLI

```sh
cargo run -p img2cycle-cli -- input.png --pretty

# Common options
img2cycle input.png -o out.json --points 1024 --eps 0.0 \
          --threshold 128 --top 64 --pretty --stats
```

| Flag | Meaning |
| --- | --- |
| `--points N` | FFT samples, rounded up to a power of two (default `1024`, min 16, max 65536). |
| `--eps E` | Douglas–Peucker tolerance as a fraction of the bounding-box diagonal (`0` = off). |
| `--threshold T` | Explicit binarisation threshold `0-255`; Otsu when omitted. |
| `--top K` | Keep only the K largest terms per contour (styling-level truncation). |
| `--pretty` / `--stats` | Pretty JSON / timing summary on stderr. |

## Library usage

```rust
use img2cycle_core::{run_pipeline, PipelineOptions};

let bytes = std::fs::read("input.png")?;
let set = run_pipeline(&bytes, &PipelineOptions::default())?;
println!("{}", serde_json::to_string(&set)?);
```

If you segment the image yourself (e.g. with an ONNX saliency model), feed the
binary mask directly:

```rust
let set = img2cycle_core::run_pipeline_from_mask(&mask, &options)?;
```

## Segmentation notes

- **Otsu + largest connected component** by default (pure Rust).
- Both threshold polarities are evaluated; the candidate that touches fewer
  image borders wins, so both dark-on-light and light-on-dark subjects work.
- Transparent pixels are composited over white before analysis.
- The mask is padded by 1px so subjects touching the image edge still get a
  closed contour.
- A uniform image reports `NoForeground`.

## TUI test bench

`tools/tui.py` is a two-pane terminal bench: the left pane shows the live
camera, the right pane animates the epicycle reconstruction from the core's
numeric output. All maths comes from the Rust core; Python only draws.

```sh
# one-time setup
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python numpy opencv-python-headless rich

# run (needs target/release/img2cycle built)
.venv/bin/python tools/tui.py
.venv/bin/python tools/tui.py --source photo.png        # still image
.venv/bin/python tools/tui.py --once --width 120 --height 40   # single frame
```

Keys: `q` quit · `space` pause · `c` toggle circles · `r` restart cycle ·
`+`/`-` speed · `[`/`]` zoom · `a` re-analyse.

Detail notes: the preview sharpen + CLAHE before downscaling, then dithers
with an 8×8 Bayer matrix so thin structures survive as texture. The right pane
samples the reconstructed path at ~1.6 samples per braille dot, so the drawn
curve keeps every wiggle the canvas can show. `--analysis-size` controls the
square resolution handed to the core (default 512).

Override the core binary location with `IMG2CYCLE_BIN=/path/to/img2cycle`.

## WebAssembly

`img2cycle-core` compiles to `wasm32-unknown-unknown` (`cargo check -p
img2cycle-core --target wasm32-unknown-unknown`). Timings are omitted there.
For browser inference with a learned segmenter, the plan is a separate
dynamically loaded WASM module plus an ONNX model fetched at runtime — never
bundled.

## Develop

```sh
cargo test --workspace
cargo clippy --workspace --all-targets
```

Golden tests cover: a disc → a single `±1` term with amplitude ≈ 1, a square
→ accurate closed reconstruction, largest-object selection, transparent
backgrounds, and the JSON shape.

## License

MIT
