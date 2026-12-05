# AGENTS.md

Notes for whoever (human or agent) picks this repo up next. These are things
that cost real time to learn the hard way — read before changing the build,
the models, or the numbers in the README.

Deeper detail lives in [`docs/deployment.md`](docs/deployment.md) (Lambda vs
Workers, the glibc trap, cost) and the README's *Develop* section.

## Deployment target: AWS Lambda, native x86_64

The service target is a Lambda container image running the **native** binary
(`x86_64-unknown-linux-gnu` target built on Amazon Linux 2023). WebAssembly is
**not a requirement any more** — it was a constraint from an earlier Cloudflare
Workers plan, and that plan was dropped because both learned models exceed the
128 MB isolate limit (see `docs/deployment.md`).

What that changes in practice:

- **Dependency choice is unconstrained.** It is now fine to pull in a crate that
  only builds natively (an `onnxruntime` binding, `rayon`, `std::thread`, a C
  library) if it measurably helps. Do not reject a dependency because it is not
  wasm-ready.
- **`img2cycle-core` still happens to compile for `wasm32-unknown-unknown`** and
  it is nice if it keeps doing so, because it costs nothing today (no wasm-only
  shims, no threads, no clock). Treat it as a bonus to preserve, not a gate to
  pass: if a native-only dependency earns its place, take the dependency.
- **Threads in the core are still off**, for a different reason than before: at
  the 2 GB Lambda memory size you get ~1 vCPU, and `tract-linalg/multithread-mm`
  measured *slower* here (887 ms vs 640 ms) because the matrices are too small
  for rayon dispatch to pay off. If the memory size is raised, re-measure before
  assuming threads stay useless.
- **The core stays clock-free** regardless. Timing belongs to the caller
  (`--stats` in the CLI), not to a numerics library.

## Build: use the default profile, not `--release`

| Command | Rebuild after touching a `.rs` | Face inference |
| --- | --- | --- |
| `cargo build` | **~1.2 s** | **521 ms** |
| `cargo build --release` | ~15 s | 537 ms |

`--release` enables whole-workspace LTO with `codegen-units = 1`. Here that is
**2% slower at inference** while making every rebuild 15 s of link time. It
exists only for shipping artifacts.

`[profile.dev.package."*"] opt-level = 3` in `Cargo.toml` builds dependencies
(`tract-onnx`, `image`, `rustfft`) at `-O3` even in the default profile. Without
it, ONNX inference runs ~20× slower and every measurement you take is garbage.
Do not remove it.

### Binary sizes (do not be alarmed)

| Artifact | Size | What it is |
| --- | --- | --- |
| `target/debug/img2cycle` | **409 MiB** | working binary, has debug info |
| same, after `strip` | 88 MiB | |
| `target/release/img2cycle` | **20 MiB** | the one to ship |

68% of the 409 MiB is `.debug_str` + `.debug_info` + `.debug_line` +
`.debug_ranges` + `.debug_loc` (277 MiB total). That is the deliberate cost of
1-second incremental builds — it is not bloat and has nothing to do with what
gets deployed. Only ever quote the `--release` size for distribution.

## Measuring: check the CPU governor first

Before trusting any benchmark:

```sh
cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor
```

On this machine it is `powersave`, which lets the clock drop to **400 MHz** and
inflates timings by up to 10×. Symptoms: the same binary alternating between
500 ms and 9 s, with a load average near zero and temperatures ~59 °C. Compare
**ratios**, not absolute milliseconds, unless the governor is `performance`.

Also: never benchmark while `cargo build` is running. Cargo locks `target/`, and
rustc competing for cores invalidates everything.

## Model optimisation results (all measured, keep the reasons)

Baseline was ~2321 ms end-to-end for a 512×451 portrait. It is now ~640 ms.

1. **`reconstruction_error` was O(n_points × n_terms).** It resampled the whole
   Fourier series at all 1024 contour points — ~1M complex exponentials per
   part, ×12 parts ≈ 600 ms. Every coefficient is kept, so the series is
   lossless and the residual is round-off only. It is now an O(n_terms)
   Parseval bound: `analyze()` 54 ms → 0.7 ms, mask→epicycles 790 ms → 14 ms.
   **Do not "restore" the brute-force version** — it returns the same number.
   The 13 core tests assert on this value.

2. **The BiSeNet export has three outputs; two are training-only heads.**
   Every consumer ignores them, but tract computes them anyway.
   `tools/prune_face_model.py` rewrites the graph to the single main output:
   188 → 156 nodes, 640 ms → 490 ms, byte-identical class map. It runs
   automatically from `tools/fetch_models.sh` when `onnx` is installed.

3. **Smaller model input does not work as a shortcut.** BiSeNet is
   convolutional, so 128 px is 12× faster — but it labels 40% of the face
   "cloth" and brows/lips stop existing as separate classes. 384 px still loses
   eyebrows and lips. **512 px is the floor** for usable part segmentation.

4. **Multithreading is slower here.** `tract-linalg/multithread-mm` measured
   887 ms vs 640 ms; the matrices are too small for rayon dispatch overhead to
   pay off. Don't re-add it without re-measuring on the actual target.

## Deployment: cross-compiling for Lambda (solved)

A local `--release` build on Arch links against **glibc 2.43/2.44**. Amazon
Linux 2023 — the Lambda runtime — has **glibc 2.34**. That binary will not
start there. Only nine libm symbols cause it (`sinh`, `cosh`, `asinf`, `acosf`,
`asinhf`, …).

**Always build Lambda artifacts with the glibc pinned to 2.34.** No Docker, no
root:

```sh
# one-time, no system install
uv pip install --python .venv/bin/python ziglang

PATH="$PWD/.venv/lib/python3.13/site-packages/ziglang:$PATH" \
  cargo zigbuild --release --target x86_64-unknown-linux-gnu.2.34 -p img2cycle-cli
```

The `.2.34` suffix is the trick: Zig links normally but refuses newer glibc
symbols. `cargo-lambda` uses this same mechanism by default.

Verified result: highest required glibc went from **2.44 to 2.34**, zero symbols
≥ 2.35, binary 27.1 MiB for the CLI (23.5 MiB now that the AVIF encoder is
gone; 24.2 MiB for the `bootstrap` handler, which drops `clap`), and both the
Otsu (11.6 ms) and face (14 ms pipeline, 12 parts) paths run correctly. Cold
build 8m31, incremental afterwards.

The runtime test above only proves the code works — it ran on this host, which
has glibc 2.44. Lambda compatibility comes from the symbol table; that is what
`objdump` is for.

Verify **every** artifact before shipping:

```sh
objdump -T target/x86_64-unknown-linux-gnu/release/img2cycle \
  | grep -oE "GLIBC_2\.[0-9]+" | sort -Vu | tail -1
# must print GLIBC_2.34
```

A plain `cargo build --release` or a `cargo zigbuild` **without** the `.2.34`
suffix both produce a binary that will not start on Lambda.

Rejected alternatives: Docker on `provided:al2023` (works, but the daemon needs
a sudo password here — keep as fallback), `*-musl` (unnecessary once glibc can
be pinned), and `-C target-feature=+crt-static` (breaks proc-macro crates, and
`zig cc` does not support it for `*-gnu`).

## Platform constraints

- Cloudflare Workers: **128 MB memory per isolate**. Face inference peaks at
  ~163 MiB, so the face path does not fit. The Otsu path (14 MiB) does.
- Cloudflare Pages: **25 MiB per file**. The face model (50 MiB) cannot be
  bundled; serve it from R2 and `fetch()` it.
- Lambda runtime: **`provided.al2023` only** — `provided.al2` reached EOL on
  30 Jun 2026. `provided.al2023` deprecates 30 Jun 2029.
- Lambda packaging: **zip 50 MB via console / 250 MB unzipped via S3**;
  container images up to 10 GB. Measured full payload (`bootstrap` 24.2 MiB +
  face model 50.2 MiB + u2netp 4.4 MiB) = **78.7 MiB unzipped / 59.9 MiB
  zipped**, so a zip fits — but only via S3. The console caps uploads at 50 MB.
- Lambda limits: memory 128 MB–10 GB (2 GB gives ~1 vCPU); `/tmp` 512 MB–10 GB;
  buffered response capped at 6 MB. Our full output is 830 KiB for all terms,
  or 54 KiB with `--top 64`.
- Lambda bills the INIT phase. The model parse is ~86–243 ms depending on load,
  so keep it in a `OnceCell` outside the handler.

### Rust crate versions (re-check, they move)

| Crate | Version at last check |
| --- | --- |
| `lambda_runtime` | 1.5.0 (released 2026-10-21), MSRV 1.84.0 |
| `cargo-lambda` | 1.9.2; default compiler `cargo-zigbuild` |
| `cargo-zigbuild` | 0.24.1 |

`lambda_runtime` **1.x** uses `service_fn` + `LambdaEvent` +
`lambda_runtime::run`. The 0.x handler shape is gone — do not copy old
examples from memory.


## Code invariants

- **Never add `include_bytes!` for a model.** Models load at runtime; that is
  an invariant of `img2cycle-segment`, not a packaging detail.
- **`image` is declared once, in `[workspace.dependencies]`, with explicit
  formats.** Never add a bare `image = "0.25"` to a crate: image features are
  additive across the workspace, so one crate using defaults drags the AVIF
  encoder (`ravif` → `rav1e`) into every binary. AVIF is deliberately absent —
  `image` can write it there but cannot read it back (the decoder is a
  different feature, `avif-native`/`dav1d`).
- **`--mask` is restricted to png/bmp/tiff/pnm** via `save_mask`. The set was
  derived by testing: `jpg` is lossy, `avif`/`tga` are write-only, and
  `qoi`/`gif`/`ico`/`hdr` reject the `L8` colour type a mask is. Do not widen
  it without testing read-back.
- `img2cycle-core` must never depend on `tract-onnx` or know what a face is.
  It receives a `LabeledMask` (one class index per pixel) plus `(label,
  classes)` groups. Face knowledge lives in `img2cycle-segment`.
- Core is pure numerics: no pixel coordinates in the output, no styling.
  Placement is `transform`'s job; `center` stays ~`{0,0}`.
- Core stays clock-free and, for now, single-threaded — but **not** because of
  WebAssembly. See *Deployment target* above for the actual reasons.
- `img2cycle-core` still compiles for `wasm32-unknown-unknown`; keep that
  working if it is free, but it is not a hard requirement (see above).
- Return **all** Fourier terms. Truncation is `--top` at the CLI/styling layer.
- Single-object mode keeps `transform = { scale: 0.5, offset: {0.5, 0.5} }` so
  old consumers keep working. `crates/img2cycle-core/src/lib.rs` has a test
  pinning this.
- Render contract:
  `screen = viewport_origin + (z * transform.scale + transform.offset) * viewport_size`
  where `offset` is `0..1` image space with y down.

## Lambda handler gotchas

- **The function is deployed.** Account `057704056985`, region `ap-southeast-2`,
  function `img2cycle`, **1536 MB**, `provided.al2023`, log retention 7 days.
  Measured there: `otsu` ~18 ms, `face` 1789 ms cold → 825 ms warm,
  `segment` 1655 ms warm. See `docs/deployment.md`.
- **One handler, two shapes.** A direct invocation (`aws lambda invoke`, SDK)
  puts the request JSON in the event and gets bare JSON back; a Function URL
  puts it in `body` and needs a `{statusCode, headers, body}` envelope. Detect
  with `event.get("body").is_some()`.
- **Direct invocations must return `Err(Failure)` on failure**, not `Ok` with an
  error object. Only `Err` makes the runtime post to `/invocation/{id}/error`
  and set `FunctionError`; wrapping it in `Ok` reports a 200 "success" that
  callers ignore. Function URL callers instead need the envelope so they get a
  real 401/400/422. `respond()` splits the two; do not merge them.
- **A public Function URL needs TWO permissions** and `CreateFunctionUrlConfig`
  grants neither: `lambda:InvokeFunctionUrl` (with
  `--function-url-auth-type NONE`) *and* `lambda:InvokeFunction`. Without both,
  every request is `403 AccessDeniedException` before the handler runs. The
  second `add-permission` must omit `--function-url-auth-type`.
- `IMG2CYCLE_TOKEN` enables the `x-img2cycle-token` check. It is a filter, not
  authentication — say so rather than implying the URL is protected.
- **Do not lower memory below 1536 MB without re-measuring.** Lambda scales
  CPU with memory: 1024 MB makes `face` 50% and `segment` 39% slower while
  saving nothing over 1536 (measured). 1536 leaves 4x headroom over the
  385 MB peak and absorbs larger inputs.
- **Delivered output differs from local builds at 1e-14, not more.** The
  zigbuild binary links glibc 2.34 while a local build uses 2.44, and the libm
  `sin`/`cos` differ in the last bits. Frequencies match exactly; `amp`/`phase`
  differ by at most ~3.5e-14 relative. Do not chase this as a bug.
- The crate is `crates/img2cycle-lambda`, binary name **`bootstrap`** (custom
  runtimes look for that exact file). It depends on core + segment, never the
  CLI.
- **`lambda_runtime` 1.x API**: `service_fn` + `LambdaEvent` + `run`.
  `handler_fn` is deprecated, and the 0.x handler shape is gone.
- **`service_fn` takes an `FnMut` returning a future**, not an `async fn`
  directly. `async fn handler(e: LambdaEvent<T>) -> Result<T, Error>` works
  because it already returns a future.
- **Model caching is `OnceLock<Arc<T>>`, storing only successful loads.** A
  failed load is *not* cached: `from_path` stats the file first, so the common
  "model missing" case already fails in microseconds, while caching a transient
  failure would poison a warm environment permanently. `tract`'s `Runnable` is
  `Send + Sync`, so an `Arc` is safe to share across worker threads.
- **Inference goes on `spawn_blocking`.** It is ~500 ms of synchronous SIMD;
  running it inline would stall the Tokio runtime.
- Model paths resolve as: env override (`IMG2CYCLE_FACE_MODEL` /
  `IMG2CYCLE_SEGMENT_MODEL`), then `/var/task/models/…`, then `models/…`.
- Cargo runs tests with the CWD set to the crate directory. Tests must build
  fixture paths from `env!("CARGO_MANIFEST_DIR")`, not `models/…`.
- **Unit tests do not prove the binary speaks Lambda.** Use
  `tools/test_lambda_local.py`, which runs the real `bootstrap` against a fake
  Runtime API on `AWS_LAMBDA_RUNTIME_API`. It checks the success path posts to
  `/invocation/{id}/response` and failures post to `/invocation/{id}/error`.
- `AWS_LAMBDA_FUNCTION_NAME`, `AWS_LAMBDA_FUNCTION_MEMORY_SIZE`,
  `AWS_LAMBDA_FUNCTION_VERSION`, `AWS_LAMBDA_LOG_STREAM_NAME` and
  `AWS_LAMBDA_LOG_GROUP_NAME` must all be set or `Config::from_env` panics. The
  harness sets them; a bare `./bootstrap` from a shell will not work.
- `tools/build_lambda.sh` is the only supported way to produce the artifact: it
  pins glibc to 2.34, refuses to package an artifact requiring anything newer,
  and zips `bootstrap` + `models/` for S3 upload.

## TUI gotchas

- `tools/tui.py` prefers `target/debug` over `target/release`. It used to
  prefer release, and a stale release binary silently shadowed the one under
  development — that produced confusing "image format could not be determined"
  errors. Keep that order.
- The TUI is capture-based, not a stream: capture → pipeline → show. `--once`
  renders a single frame and exits.
- A binary mask peaks at 255, a class map peaks at 18. `render_mask` rescales
  when `max <= 32` or the mask pane goes black.

## Verification before committing

Only two commands. Run these, nothing more:

```sh
cargo test -q --workspace                       # 13 tests
cargo clippy -q --workspace --all-targets       # expect 0 warnings
```

If you touched the pipeline, also diff the JSON against the previous commit on
a real portrait. The performance work above changed nothing in the output —
prove you did the same:

```sh
./target/debug/img2cycle examples/out/source/portrait.jpg \
    --face-model models/bisenet_resnet18_main.onnx -o /tmp/new.json
```

### WASM: on request only

Do **not** run a `wasm32-unknown-unknown` build as part of normal work or as a
pre-commit step. It is not a priority and it is not the deployment target
(see *Deployment target* above). Run it only when explicitly asked, or when
someone intends to consume the core from a browser:

```sh
cargo build --target wasm32-unknown-unknown -p img2cycle-core
```

## Models

Never commit `.onnx` files (`/models/*.onnx` is gitignored). Fetch and prune:

```sh
./tools/fetch_models.sh          # u2netp 4.6 MB + bisenet 50.7 MB, then prunes
./tools/prune_face_model.py IN OUT
```

BiSeNet needs ImageNet normalisation (mean `0.485/0.456/0.406`, std
`0.229/0.224/0.225`). Skipping it makes the model label 89% of a face "skin" —
this was a real bug here.

**ONNX files do not carry class names.** The face model's output is
`[1, 19, H, W]`; nothing in the 52 MB graph says what channel 14 means (grep
the file for `brow`/`neck`/`hair` and you get zero hits). The order is defined
by whatever built the training masks, so it must be read from the weights'
source, not from memory or from the CelebAMask-HQ paper.

These weights are `zllrunning/face-parsing.PyTorch` (mirrored at
`thedemons/mirayu-models/bisenet-resnet18-celebamask`). Its
`prepropess_data.py` is the authority:

```python
atts = ['skin', 'l_brow', 'r_brow', 'l_eye', 'r_eye', 'eye_g', 'l_ear',
        'r_ear', 'ear_r', 'nose', 'mouth', 'u_lip', 'l_lip', 'neck',
        'neck_l', 'cloth', 'hair', 'hat']
for l, att in enumerate(atts, 1):
```

The paper's ordering (`nose` at 2, `hat` at 14) is **different** and was used
here for a long time. It does not fail — it silently mislabels: `hat` landed on
the neck, `hair` on the lips, `neck` 24 px off from its own mask centroid.
Anything that swaps two class names will pass every type check and every unit
test that does not compare against a real mask. If you touch `CLASS_NAMES`,
verify against `--mask` output, not by reading the diff.
