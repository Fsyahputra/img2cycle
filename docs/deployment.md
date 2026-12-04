# Deploying img2cycle as a service

**Decision: AWS Lambda, native x86_64, packaged as a zip (container image is
the fallback).** Cloudflare Workers was evaluated and rejected — both learned
models exceed the 128 MB isolate limit. This is why WebAssembly is no longer a
requirement anywhere in the codebase; see `AGENTS.md`.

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

## Cross-compiling for Lambda: solved, no Docker needed

A local `--release` build on Arch links against **glibc 2.43/2.44**. Amazon
Linux 2023, the Lambda runtime, ships **glibc 2.34**, so that binary would fail
to start. Only nine libm symbols cause it:

```sh
objdump -T target/release/img2cycle | grep -E "GLIBC_2\.(3[5-9]|4[0-9])"
# GLIBC_2.35  hypot
# GLIBC_2.43  acosf acoshf asinf coshf log10f sinhf
# GLIBC_2.44  cosh sinh
```

**The fix is to pin the glibc version when cross-compiling with Zig.** This is
the method `cargo-lambda` itself uses by default, and it needs neither Docker
nor root.

```sh
# One-time: Zig from PyPI, no system install
uv pip install --python .venv/bin/python ziglang

# Build against AL2023's glibc
PATH="$PWD/.venv/lib/python3.13/site-packages/ziglang:$PATH" \
  cargo zigbuild --release --target x86_64-unknown-linux-gnu.2.34 -p img2cycle-cli
```

The `.2.34` suffix is the whole trick: Zig links normally but refuses symbols
newer than glibc 2.34.

### Verified result

| Check | Plain `--release` | `zigbuild .2.34` |
| --- | --- | --- |
| Highest glibc required | GLIBC_2.44 | **GLIBC_2.34** |
| Symbols ≥ 2.35 | 9 | **0** |
| Would start on AL2023 | no | **yes** |
| Otsu path runs | yes (on this host only) | yes, 11.6 ms |
| Face path runs | yes (on this host only) | yes, 14 ms pipeline, 12 parts |
| Binary size | 20.0 MiB | 27.1 MiB |
| Cold build time | — | 8m31 (incremental afterwards) |

Both binaries were tested on this machine, which has glibc 2.44 — so "runs"
here only proves the code works. What makes the second one Lambda-compatible is
the symbol table, not the runtime test.

Verify any artifact before shipping it:

```sh
objdump -T target/x86_64-unknown-linux-gnu/release/img2cycle \
  | grep -oE "GLIBC_2\.[0-9]+" | sort -Vu | tail -1
# must print GLIBC_2.34
```

### Rejected approaches

| Option | Why it was not used |
| --- | --- |
| Build inside `public.ecr.aws/lambda/provided:al2023` | Works, but the docker daemon is inactive here and starting it needs a sudo password. Kept as a fallback. |
| `x86_64-unknown-linux-musl` | Needs `musl-gcc` or Zig. Zig is now available, so this is viable, but a fully static binary is unnecessary: pinning glibc is enough and smaller. |
| `RUSTFLAGS="-C target-feature=+crt-static"` | Breaks proc-macro crates (`cannot produce proc-macro for arg_enum_proc_macro ...`). Also `zig cc` does not support crt-static for `*-gnu` targets. |

> The build **must** pass `--target x86_64-unknown-linux-gnu.2.34`. A plain
> `cargo build --release` and a plain `cargo zigbuild` without the suffix both
> produce a binary that will not start on Lambda.


## Deployment plan

**Package: zip, not container image.** This changed once cross-compiling was
solved. Measured: the `zigbuild .2.34` binary is 27.1 MiB and the pruned face
model is 50.2 MiB, so the payload is **77.3 MiB uncompressed / 57.0 MiB
zipped**. That is under the **250 MB unzipped** zip limit (upload via S3; the
console limit is 50 MB). A container image allows 10 GB but adds an ECR
round-trip for no benefit here. Keep Docker/ECR as the fallback if the payload
ever outgrows the zip limit.

1. **Handler crate** — `img2cycle-lambda`, custom runtime `provided.al2023`,
   binary named `bootstrap`. Depends on `img2cycle-core` and
   `img2cycle-segment`, not the CLI.
2. **Runtime versions** — `lambda_runtime = "1"` (currently 1.5.0, MSRV 1.84).
   The 1.x API is `service_fn` + `LambdaEvent` + `lambda_runtime::run`, not the
   0.x `handler` shape.
3. **Event** — `{ image_base64, mode: "otsu"|"segment"|"face", top?, threshold? }`.
   Base64 keeps it a single function with no S3 SDK dependency, and buffered
   responses cap at 6 MB. Skip `aws-sdk-s3` until an S3 key input is actually
   needed — it is hundreds of KB of cold start for nothing.
4. **Model** — `OnceCell<FaceParser>` initialised lazily in the handler,
   reading `models/bisenet_resnet18_main.onnx` from `/var/task/`. Pay the
   86–243 ms parse once per execution environment, not per request.
5. **Measure** — deploy with `--memory-size 2000`, then read cold vs warm from
   CloudWatch before settling the memory size.

## Runtime facts to check before writing code

Re-verify these rather than trusting memory; they moved:

| Thing | Value as of the check |
| --- | --- |
| OS-only runtime | `provided.al2023` only. **`provided.al2` reached EOL 30 Jun 2026** |
| Runtime deprecation | `provided.al2023` deprecates 30 Jun 2029 |
| glibc in AL2023 | 2.34 |
| `lambda_runtime` | 1.5.0 (released 2026-10-21), MSRV 1.84.0 |
| `cargo-lambda` | 1.9.2; default compiler is `cargo-zigbuild` |
| `cargo-zigbuild` | 0.24.1 |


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
