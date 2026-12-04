# Deploying img2cycle as a service

**Decision: AWS Lambda, native x86_64, as a container image.** Cloudflare
Workers was evaluated and rejected — both learned models exceed the 128 MB
isolate limit. This is why WebAssembly is no longer a requirement anywhere in
the codebase; see `AGENTS.md`.

The rest of this document keeps the measurements behind that decision, because
they are the reason the constraint was dropped and they should not be
re-litigated from memory.

## What we actually need to run

| Path | Model | Peak RSS | Time (default build) |
| --- | --- | --- | --- |
| Otsu / largest component | none | **14 MiB** | **0.10 s** |
| u2netp saliency | 4.6 MB | **198 MiB** | 2.3 s |
| BiSeNet face parts | 50.7 MB | **163 MiB** | 0.64 s |

Output contract v2 JSON: **830 KiB** with every Fourier term, **54 KiB** with
`--top 64`.

Model load (cold start) is 86–243 ms depending on machine load. Keep the parsed
model in a `OnceCell` outside the handler so it is paid once per execution
environment, not per request.

## Why Lambda, not Workers

**Cloudflare Workers give 128 MB per isolate.** The Otsu path fits (14 MiB).
The two model paths do not: u2netp peaks at 198 MiB and BiSeNet at 163 MiB.
Running WASM Tract would also be roughly 2–4× slower than native, and Workers
would still have to pull the model in from R2.

Lambda has no such problem: 128 MB–10 GB of memory, and the model can be baked
into the deployment artifact instead of fetched.

**Consequence for the codebase:** the WASM target is no longer a gate. Native
dependencies are allowed if they help — an `onnxruntime` binding, rayon, a C
library. `img2cycle-core` still compiles for `wasm32-unknown-unknown` because it
currently costs nothing, and that build is kept as a smoke test, but it must not
block a better native implementation.

## The one real Lambda blocker: glibc

`target/release/img2cycle` built on Arch links against **glibc 2.43/2.44**.
Amazon Linux 2023, the Lambda runtime, ships **glibc 2.34**. The binary will
fail to start with a symbol version error.

Only nine symbols are responsible, all from libm:

```sh
objdump -T target/release/img2cycle | grep -E "GLIBC_2\.(3[5-9]|4[0-9])"
# GLIBC_2.35  hypot
# GLIBC_2.43  acosf acoshf asinf coshf log10f sinhf
# GLIBC_2.44  cosh sinh
```

Three ways out, none of which work out of the box on this machine:

| Option | Blocker here |
| --- | --- |
| Build inside `public.ecr.aws/lambda/provided:al2023` | docker daemon is inactive; `sudo systemctl start docker` needs a password |
| `x86_64-unknown-linux-musl` target | needs `musl-gcc` (or `zig` as CC); neither installed, no passwordless package install |
| `RUSTFLAGS="-C target-feature=+crt-static"` | breaks proc-macro crates: `cannot produce proc-macro for arg_enum_proc_macro ... does not support these crate types` |

`zig` is available in the Arch `extra` repo and can act as a musl cross-compiler
with `cargo-zigbuild`, which would avoid Docker entirely. That is the shortest
path if a passwordless option is needed.

## Deployment plan (once the toolchain is available)

**Package: container image, not zip.** A zip is 53.5 MiB compressed / ~71 MiB
unzipped — the unzipped figure is fine via S3 (250 MB limit) but over the 50 MB
console limit. A container image allows 10 GB and removes the guesswork.

1. **Handler crate** — `img2cycle-lambda`, custom runtime `provided.al2023`,
   binary named `bootstrap`. Depends on `img2cycle-core` and
   `img2cycle-segment`, not the CLI.
2. **Event** — accept either a base64 image or an S3 key, plus `mode`
   (`otsu` / `segment` / `face`), `top`, and `threshold`.
3. **Model** — `OnceCell<FaceParser>` initialised lazily inside the handler
   context, from `/var/task/models/`.
4. **Dockerfile** — multi-stage, builder on `public.ecr.aws/lambda/provided:al2023`
   so the binary links against AL2023's glibc. Copy the pruned model in.
5. **Measure** — deploy with `--package-type Image --memory-size 2000`, then
   read cold vs warm from CloudWatch before fixing the memory size.

## Cost, for sizing decisions (us-east-1, x86_64)

$0.0000166667 per GB-s, $0.20 per million requests. Lambda now bills the INIT
phase.

| Configuration | Per 1M requests |
| --- | --- |
| 1769 MB, 1.35 s warm | **~$39** |
| 2048 MB, 1.35 s warm | ~$45 |
| u2netp path, 512 MB | ~$1 |
| Otsu path, 256 MB | ~$1 |

For a demo this is free-tier territory. The face path is the only expensive
one, and it is expensive because the model is 50 MB — not because of the
pipeline, which is now 14 ms.

## Response size

Buffered Lambda responses cap at **6 MB**; streaming responses go to 200 MB.
We are nowhere near it: 830 KiB for all terms. If that ever grows, `--top`
truncates at the styling layer without touching the core contract.
