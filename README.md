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
| `img2cycle-segment` | Optional ONNX models: saliency (u2netp) and face parsing (BiSeNet). Loaded at runtime, never bundled. |
| `img2cycle-lambda` | AWS Lambda handler: `bootstrap` binary, same JSON contract. Model cached per execution environment. |

There is also a TypeScript client, [`sdk/ts`](sdk/ts), published to GitHub
Packages as `@fsyahputra/img2cycle-sdk`. It calls a deployed Lambda and
returns **screen coordinates** — paths, rings, pen positions — so the caller
only does styling:

```ts
import { Img2Cycle } from "@fsyahputra/img2cycle-sdk";

const scene = await new Img2Cycle({ url, token }).scene(bytes, {
  viewport: { width: 800, height: 600 },
  mode: "face",
});
for (const part of scene.parts) ctx.fill(new Path2D(part.svgPath));
```

See [`sdk/ts/README.md`](sdk/ts/README.md) for installation (the registry needs
declaring) and the full option list.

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
  "version": 2,
  "epicycles": [
    {
      "label": "eyes#0",
      "transform": {
        "scale": 0.0338,
        "offset": { "re": 0.545, "im": 0.336 }
      },
      "center": { "re": 0.0, "im": 0.0 },
      "terms": [
        { "freq": -1, "amp": 0.62, "phase": -1.63 },
        { "freq": 2, "amp": 0.31, "phase": 0.24 }
      ],
      "closed": true,
      "point_count": 1024,
      "path_length": 4.71,
      "reconstruction_error": 2.4e-15,
      "area": 0.0014
    }
  ],
  "stats": { "contour_ms": 4, "total_ms": 9 }
}
```

### Placing more than one contour

`transform` is what makes multi-part output usable. Every epicycle also
reports *where* it belongs, in image-normalised space:

```text
screen = viewport_origin + (z * transform.scale + transform.offset) * viewport_size
```

- `transform.scale` — the canonical unit circle as a fraction of the shorter
  image side.
- `transform.offset` — contour centre in `0..1` image coordinates (`0,0` is
  top-left, `1,1` bottom-right).
- `label` — `"eyes#0"`, `"nose"`, `"body"`, … `None` in single-object mode.
- `area` — fraction of the image covered, so the styling layer can drop specks.

In single-object mode `transform` is `{ scale: 0.5, offset: {0.5, 0.5} }`, which
reproduces the old centred behaviour exactly.

The canonical `center` is still approximately `{0,0}`: normalising each contour
independently is what keeps `amp` easy to interpret; placement is `transform`'s
job, not `center`'s.

- `terms` is sorted by `amp` descending (largest circle first) and contains **all** terms.
- `path_length` is in canonical units (`2π` ≈ unit circle).
- `reconstruction_error` is the maximum absolute deviation of the **full** model against the sampled contour. `--top K` only trims the serialised terms for the styling layer; it does not rewrite this value.
- `stats` timings are `null`/absent when the core runs without a clock (the
  WASM build).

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
| `--segment-model M` | Use an ONNX saliency model (e.g. `u2netp.onnx`) instead of Otsu. |
| `--segment-threshold T` | Saliency threshold for the model (default 0.5). |
| `--mask P` | Write the segmentation mask (what was treated as the subject). |
| `--face-model M` | Parse a face into 19 parts with a BiSeNet ONNX model. |
| `--parts-main` | Limit face output to the main parts. |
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

Two modes:

**1. Otsu (default, pure Rust, no model)** — fastest, good for clean/contrasty
images. Both threshold polarities are evaluated; the candidate that touches
fewer image borders wins, so both dark-on-light and light-on-dark subjects
work. Transparent pixels are composited over white. The mask is padded by 1px
so subjects touching the edge still get a closed contour. A uniform image
reports `NoForeground`.

**2. ONNX saliency model (for real photos)** — `img2cycle-segment` runs a
U²-Net model and is kept in a **separate crate** so the core stays tiny and
wasm-friendly. The model is loaded at runtime, never baked into the binary:

```sh
# fetch u2netp once (4.6 MB), then use it
curl -L -o u2netp.onnx \
  https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx

img2cycle photo.jpg --segment-model u2netp.onnx --mask mask.png
```

The model file can also be fetched at runtime in a browser deployment
(`/models/u2netp.onnx`), which keeps the Worker/Pages bundle small (Workers:
64 MiB uncompressed total; Pages: 25 MiB per file).

**3. Face parts (BiSeNet, 19 classes)** — splits a face into eyes, brows, nose,
mouth, lips, skin, hair, ears, neck, cloth, glasses, hat, earrings, necklace.
Each part becomes its own epicycle, placed by `transform`:

```sh
img2cycle portrait.jpg --face-model bisenet_resnet18.onnx --pretty
img2cycle portrait.jpg --face-model bisenet_resnet18.onnx --parts-main --top 64
```

The class order comes from the weights' own training-mask script, not from the
ONNX file (which stores none) and not from the CelebAMask-HQ paper (which
differs). Using the paper's order silently swaps `hat` onto the neck; see the
*Models* section of `AGENTS.md`.

Both models are optional and loaded at runtime:

```sh
./tools/fetch_models.sh          # u2netp (4.6 MB) + bisenet (53 MB)
```

> `bisenet_resnet18.onnx` is ~53 MB, which exceeds the 25 MiB per-file cap on
> Cloudflare Pages. In production serve it from R2 or a CDN and `fetch()` it.

The core never sees a face: it receives a `LabeledMask` (one class index per
pixel) plus a list of `(label, classes)` groups and returns one epicycle per
connected component. Face knowledge lives entirely in `img2cycle-segment`.

## Visual examples

Render an animated GIF + phase contact sheet for every sample shape:

```sh
cargo build -p img2cycle-cli
uv run examples/render.py                 # star, heart, spiral, eight, letter
uv run examples/render.py --shape spiral   # one shape
uv run examples/render.py --size 720 --frames 144 --points 2048
```

Each frame shows three panels — **source**, **epicycle chain**, and the
**reconstruction** — plus the numbers the core reported. Output lands in
`examples/out/` (`*_epicycles.gif`, `*_phases.png`, `*_frame.png`).

| Shape | terms | dominant | err |
| --- | --- | --- | --- |
| star | 48 | f−1 amp 0.677 | 3.4e−15 |
| heart | 48 | f−1 amp 0.745 | 3.5e−15 |
| spiral | 48 | f−1 amp 0.350 | 3.2e−15 |
| eight | 48 | f−1 amp 0.767 | 3.8e−15 |
| letter | 48 | f−1 amp 0.624 | 4.2e−15 |

## TUI test bench

`tools/tui.py` is a three-pane terminal bench following a
**capture → pipeline → result** flow (not a live stream):

```
 1 CAPTURED          2 FOREGROUND           3 EPICYCLES
 (frame that was     (segmentation mask —    (animated epicycle
  sent to the core)   background removed)     reconstruction)
```

Press `space` to capture a new frame and run the whole pipeline again. The
left pane freezes on exactly the frame the pipeline consumed, so what you see
is what was analysed. All maths comes from the Rust core; Python only draws.

```sh
# one-time setup
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python numpy opencv-python-headless rich

# run (needs target/release/img2cycle built)
.venv/bin/python tools/tui.py
.venv/bin/python tools/tui.py --source photo.png        # still image
.venv/bin/python tools/tui.py --once --width 130 --height 30   # single frame
.venv/bin/python tools/tui.py --auto-every 5            # auto re-capture
```

Keys: `space` capture · `q` quit · `p` pause · `c` circles · `r` restart ·
`+`/`-` speed · `[`/`]` zoom.

Zoom applies to the epicycle pane as well as the camera preview. Face parts are
tiny relative to the whole frame (an eye is ~3% of the image), so at 1x they are
only a few braille dots; press `]` to zoom in and each part's own chain and pen
become legible. `--zoom 2` sets the starting magnification.

Detail notes: the preview sharpens + applies CLAHE before downscaling, then
dithers with an 8×8 Bayer matrix so thin structures survive as texture. The
right pane samples the reconstructed path at ~1.6 samples per braille dot, so
the drawn curve keeps every wiggle the canvas can show. `--analysis-size`
controls the square resolution handed to the core (default 512).

Override the core binary location with `IMG2CYCLE_BIN=/path/to/img2cycle`.

## WebAssembly (not the deployment target)

The service ships as a **native** binary on AWS Lambda (see *Deploying*).
WebAssembly was a constraint from an earlier Cloudflare Workers plan that was
dropped: both learned models exceed the 128 MB Workers isolate, so WASM is no
longer a gate on dependency choices.

`img2cycle-core` nevertheless still compiles to `wasm32-unknown-unknown`:

```sh
cargo build -p img2cycle-core --target wasm32-unknown-unknown
```

That property costs nothing today (no threads, no clock, no wasm-only shims) and
is cheap to keep, so it still builds. It is **not** part of the normal workflow
and **not** a requirement: a native-only crate is acceptable if it earns its
place. Build it only when a browser consumer is actually planned.

## Deploying

See [`docs/deployment.md`](docs/deployment.md). The short version: AWS Lambda,
native x86_64, `provided.al2023`, shipped as a zip.

A local release build links against glibc 2.43/2.44 and **will not start** on
AL2023's glibc 2.34. Build the artifact with the glibc pinned instead of using
Docker:

```sh
uv pip install --python .venv/bin/python ziglang   # one-time, no root

PATH="$PWD/.venv/lib/python3.13/site-packages/ziglang:$PATH" \
  cargo zigbuild --release --target x86_64-unknown-linux-gnu.2.34 -p img2cycle-cli
```

That takes the required glibc down to 2.34 with zero symbols above it, at the
cost of a 27 MiB binary instead of 20 MiB. Verify before every deploy:

```sh
objdump -T target/x86_64-unknown-linux-gnu/release/img2cycle \
  | grep -oE "GLIBC_2\.[0-9]+" | sort -Vu | tail -1   # must say GLIBC_2.34
```

## Develop

```sh
cargo build -p img2cycle-cli     # the profile you want; see below
cargo test --workspace
cargo clippy --workspace --all-targets
```

### Binary size

`target/debug/img2cycle` is **409 MiB** and that is fine — 277 MiB of it is
debug info, which is what makes rebuilds take a second. `strip` brings it to
88 MiB. The shipped `--release` binary is **20 MiB**. Never quote the debug
size as a deployment artifact.

### Build profiles

There are two, and the difference matters a lot:

| Command | Link/rebuild | Face inference | Binary |
| --- | --- | --- | --- |
| `cargo build` | **~1 s** after an edit | **521 ms** | 409 MiB (debug info) |
| `cargo build --release` | ~15 s after an edit | 537 ms | **20 MiB** |

`--release` turns on whole-workspace LTO with a single codegen unit. Here it is
**2% slower** at inference than the normal profile, while making every rebuild
15 seconds of link time. Use the default profile for everything — iterating,
the CLI, the TUI, and benchmarking — and reserve `--release` for shipping.

> More hard-won detail (why `--release` is slower, why the binary is 409 MiB,
> the CPU-governor trap when benchmarking) is in [`AGENTS.md`](AGENTS.md).

Dependencies (`tract-onnx`, `image`, `rustfft`) are built at `-O3` even in the
default profile, via `[profile.dev.package."*"]` in `Cargo.toml`. A stock
`opt-level = 0` dev build runs ONNX inference roughly 20× slower, so timings
taken from one are meaningless.

### Face-parsing cost

Measured on a 512×451 portrait, `bisenet_resnet18_main`, 512×512 input,
default build profile:

| Step | Time |
| --- | --- |
| read model bytes (50 MiB) | ~8 ms |
| parse + optimise ONNX (cold start) | ~86 ms |
| inference, warm | ~490 ms |
| segmentation → 12 epicycles | ~15 ms |
| **end to end** | **~640 ms** |

Two things matter far more than the model itself:

1. **The model has three outputs, two of which are training-only auxiliary
   heads.** Every consumer ignores them, but tract computes them anyway. Run
   `tools/prune_face_model.py` to strip them: 188 → 156 nodes, and inference
   drops from 640 ms to 490 ms with a byte-identical class map.
2. **`reconstruction_error` used to resample the whole Fourier series at every
   contour point** — O(n_points × n_terms), over a million complex
   exponentials per contour. For 12 face parts that was ~600 ms, more than the
   model. It is now an O(n_terms) round-off bound, and the whole
   mask → epicycle stage takes 15 ms instead of ~790 ms.

Reducing the input side does **not** work as a shortcut: BiSeNet is
convolutional, so 128 px runs 12× faster, but the class map collapses — 40% of
the face is labelled "cloth" and brows/lips stop existing as separate classes.
384 px already loses eyebrows and lips. 512 px is the floor for usable part
segmentation.

Multithreading (`tract-linalg/multithread-mm`) was measured and is **slower**
here — 887 ms vs 640 ms — because the matrices are small enough that rayon
dispatch overhead dominates.

> **Measuring on a laptop:** the CPU governor may be `powersave`, which lets
> the clock fall to ~400 MHz and inflates every number by up to 10×. Check
> with `cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor` before
> trusting a benchmark, and compare ratios rather than absolute milliseconds.

Golden tests cover: a disc → a single `±1` term with amplitude ≈ 1, a square
→ accurate closed reconstruction, largest-object selection, transparent
backgrounds, and the JSON shape.

## License

MIT
