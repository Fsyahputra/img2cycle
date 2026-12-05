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
| Binary size | 20.0 MiB | 27.1 MiB (CLI; `bootstrap` is 24.2) |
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


## The handler (written, tested locally)

`crates/img2cycle-lambda/` is a custom-runtime handler: the binary is named
`bootstrap`, depends on `img2cycle-core` + `img2cycle-segment` (not the CLI),
and speaks `lambda_runtime` 1.x (`service_fn` + `LambdaEvent` +
`lambda_runtime::run`).

**Event** — only `image_base64` is required:

```json
{
  "image_base64": "…",
  "mode": "otsu | segment | face",
  "top": 64,
  "threshold": 200,
  "points": 1024,
  "eps": 0.0,
  "parts_main": false
}
```

`image_base64` tolerates a `data:` URL prefix and the newlines the `base64`
CLI inserts. Responses are the same version-2 epicycle JSON the CLI emits, so
there is one contract everywhere.

**Model caching.** `OnceLock<Arc<FaceParser>>`, populated on first *successful*
load — only successes are stored. A missing file already fails fast because
`from_path` stats it first, whereas caching a transient failure would leave a
warm environment permanently broken after an otherwise healthy deploy.
`tract`'s `Runnable` is `Send + Sync`, so one parser is shared across the
runtime's worker threads. `face` and `segment` load their model lazily; `otsu`
never touches a model.

**CPU work runs on `spawn_blocking`.** Inference is ~500 ms of synchronous
SIMD; leaving it on a Tokio worker would stall the runtime handle.

**Model paths** resolve in this order: `IMG2CYCLE_FACE_MODEL` /
`IMG2CYCLE_SEGMENT_MODEL` env override, then `/var/task/models/…` (deployed),
then repo-relative `models/…` (local runs and tests).

### Local verification

Unit tests in the crate (6) cover decoding, the v2 contract, `top`
truncation, data-URL tolerance, and the face path. Beyond those,
`tools/test_lambda_local.py` runs the **shipping binary** against a fake
Runtime API — the only local check that proves `bootstrap` actually speaks the
Lambda protocol:

```sh
./tools/build_lambda.sh                      # produces target/lambda/img2cycle-lambda.zip
python3 tools/test_lambda_local.py --mode otsu
python3 tools/test_lambda_local.py --mode face
```

It asserts the success path posts to `/invocation/{id}/response`, and that an
invalid payload posts a Lambda-shaped error to `/invocation/{id}/error` instead
of a response.

## Deployed: live in ap-southeast-2

Deployed and verified on 2026-12-05 in account `057704056985`, region
`ap-southeast-2`. Everything below is measured from the running function, not
projected.

| Resource | Name |
| --- | --- |
| Function | `img2cycle` |
| Role | `img2cycle-lambda` (only `AWSLambdaBasicExecutionRole`) |
| Bucket | `img2cycle-lambda-057704056985` (public access blocked) |
| Log group | `/aws/lambda/img2cycle`, **retention 7 days** |

Configuration: `provided.al2023`, x86_64, **1536 MB**, 30 s timeout,
code 62,778,075 bytes.

**Package: zip, not container image.** Measured: `bootstrap` is **24.2 MiB**
(smaller than the 27.1 MiB CLI — no `clap`), the pruned face model 50.2 MiB,
u2netp 4.4 MiB, so the payload is **78.7 MiB uncompressed / 59.9 MiB zipped**.
Under the 250 MB unzipped zip limit; over the 50 MB console limit, so it must
be uploaded via S3.

### Measured in AWS

| Mode | Duration (cold) | Duration (warm) | Max memory | Parts |
| --- | --- | --- | --- | --- |
| `otsu` | — | **17.8 ms** | 226 MB | 1 |
| `face` | **1833 ms** billed (1777 ms duration + 48.8 ms init) | **745–756 ms** | 226 MB | 12 |
| `segment` | 1641 ms | — | 360 MB | 1 |

The face model parse logs as `face model loaded (cold) ... ms=960` on the
first call and is **absent** on every later call to the same environment — the
`OnceLock` cache is doing exactly what it was written for. Cold → warm is a
**2.4× speed-up** on the face path.

### Memory sizing: 1536 MB (measured, not guessed)

Memory is not the constraint it looked like. Measured peaks on the live
function: **226 MB** for `face` (BiSeNet) and **385 MB** for `segment`. But
Lambda scales CPU proportionally to memory, so "lower memory" trades latency
for cost and the trade is not free.

Warm durations at each size, same payload:

| Memory | `face` warm | `segment` warm | Cost/invocation (`face`) |
| --- | --- | --- | --- |
| 2000 MB | 1833 ms* | 1641 ms | $0.0000599 |
| **1536 MB** | **825 ms** | **1655 ms** | **$0.0000208** |
| 1024 MB | 1240 ms | 2306 ms | $0.0000209 |

\* the 2000 MB figure is the cold-start run; 1024/1536 warm figures are from
repeated calls in the same environment.

**1536 MB wins.** Cost is essentially flat between 1536 and 1024 (−65% vs 2000
either way), but 1024 MB makes `face` 50% slower and `segment` 39% slower for
no further saving. Going below 1536 buys nothing and costs latency.

The saving itself is small in absolute terms: at 1,000 face invocations/month,
2000 → 1024 MB saves **$0.16 per year**. The reason to sit at 1536 MB is honest
sizing, not the bill. Headroom above the 385 MB peak is 4×, which also absorbs
larger input images.

### HTTP access: a public Function URL with a shared secret

The function serves two shapes from one handler, chosen by the event itself:

| Caller | Request | Reply |
| --- | --- | --- |
| `aws lambda invoke`, any SDK | request JSON directly | bare JSON object |
| Function URL | request JSON inside the HTTP `body` | `{statusCode, headers, body}` |

URL: `https://n3msdgdtwb7zsmeipqvvbkqxqe0vnnhe.lambda-url.ap-southeast-2.on.aws/`,
`AuthType: NONE`, `BUFFERED`, CORS allows `POST` from any origin.

**A shared secret is required, not real authentication.** `IMG2CYCLE_TOKEN` is
set in the function's environment; a request must send it in
`x-img2cycle-token`. The comparison is constant-time. Anyone who learns both
the URL and the token can call the function and spend the account's credits —
this filters casual discovery, nothing more.

Status codes are meaningful, so a browser or `curl` caller can tell what went
wrong:

| Situation | Status |
| --- | --- |
| success | 200 |
| malformed request / undecodable image | 400 |
| missing or wrong token | 401 |
| no foreground found | 422 |
| model missing or failed to load | 503 |

Direct invocations keep Lambda's normal failure semantics: the handler returns
`Err`, the runtime posts to `/invocation/{id}/error`, and `FunctionError` is
set. An earlier revision wrapped errors in `Ok` for both paths, which made a
failed direct invocation look like a 200 with an error object inside — the
local harness caught it.

**Two permissions are required for a public URL, and `CreateFunctionUrlConfig`
does not add them.** Without both, every request returns
`403 AccessDeniedException` before reaching the handler:

```sh
aws lambda add-permission --function-name img2cycle \
  --statement-id FunctionURLAllowPublicAccess --action lambda:InvokeFunctionUrl \
  --principal '*' --function-url-auth-type NONE

aws lambda add-permission --function-name img2cycle \
  --statement-id FunctionURLAllowPublicInvoke --action lambda:InvokeFunction \
  --principal '*'
```

The second call must **not** pass `--function-url-auth-type`; AWS rejects it
for `lambda:InvokeFunction` with `InvalidParameterValueException`.

Measured over the internet from this machine, base64 in and JSON out:

| Mode | Round trip | Output |
| --- | --- | --- |
| `otsu`, 32 terms | 1085 ms (cold) | 4.4 KiB |
| `face`, 64 terms | 3987 ms (cold), 2494 ms (warm) | 97 KiB, 12 parts |

The gap over Lambda's own duration is HTTP + base64 + the 20 KiB upload, so the
196 KB request body is not the bottleneck; inference is.

### Correctness in AWS

Output was compared against the local CLI for the same portrait: **12 parts,
identical labels and identical frequencies for all 64 terms**, with a maximum
relative difference of **3.5e-14** (float rounding, not a behavioural
difference). The error path returns `{"errorType":"InvalidInput", ...}` with
HTTP 200 + `FunctionError: Unhandled`, as Lambda expects.

### Cost

Rates are the published ap-southeast-2 x86_64 prices, applied to measured
durations:

| Usage | Cost |
| --- | --- |
| 100 invocations/month (30% cold) | $0.0035 |
| 1,000 invocations/month (10% cold) | $0.028 |
| 10,000 invocations/month (5% cold) | $0.26 |
| S3 storage 59.9 MiB | $0.0015/month |

The account is on the **FREE plan** with **$119.999973** of credits valid
until **2027-06-03**. Lambda's 1M requests + 400k GB-seconds per month is an
*Always Free* offer that applies to both plan types, so ordinary usage is
covered; S3 falls outside it and draws on credits at ~$0.0015/month. The
binding limit is the plan expiry date, not money.

### Deploying again

1. `./tools/build_lambda.sh` — zigbuilds with the glibc pin, refuses to
   package an artifact requiring anything newer than `GLIBC_2.34`, then zips.
2. Upload the zip to the bucket (via S3; it is over the 50 MB console limit).
3. `aws lambda update-function-code --function-name img2cycle --s3-bucket
   img2cycle-lambda-057704056985 --s3-key img2cycle-lambda.zip`
4. Re-run the local harness first: `python3 tools/test_lambda_local.py
   --mode face` catches protocol and payload mistakes without spending a
   deploy.

### Measured locally (this machine, powersave governor — trust ratios)

One process, three invocations, so the model cache is exercised:

| Mode | Cold | Warm | Parts |
| --- | --- | --- | --- |
| `otsu` | 11.6 ms | 8.7 / 9.0 ms | 1 |
| `face` | 466 ms (77–112 ms of it is the model parse) | 385 / 387 ms | 12 |
| `segment` | 918 ms (104 ms parse) | 813 / 815 ms | 1 |

`face` is the one to watch: the model parse is ~20% of the cold cost and zero
of the warm cost, which is exactly what the `OnceLock` is for.

### Mask output is restricted to lossless, readable formats

`--mask` calls `save()`, which dispatches purely on the file extension. That
was a real footgun: a mask is two discrete values per pixel, yet the CLI would
happily write a **lossy** AVIF (quality 80) of it — and then fail to read the
file back, because the AVIF decoder needs a feature we do not enable.

The allowed set was derived by testing every extension, not by reading the
feature list:

| Extension | Verdict |
| --- | --- |
| `png`, `bmp`, `tiff`, `pnm` | allowed |
| `jpg` | rejected — lossy |
| `avif`, `tga` | rejected — this build can write but cannot read back |
| `qoi`, `gif`, `ico`, `hdr` | rejected — encoder rejects the `L8` (single-channel) colour type |

Anything else is refused with a message naming the reason and the four formats
that work. `ico` is worth noting specifically: it also caps dimensions at
256 px, so a 512 px mask could never have worked there regardless.

### The AVIF encoder: removed

`image`'s default features used to pull **`ravif` → `rav1e`**, a full AV1
encoder, into every binary that built the workspace together. The reason it was
removable is an asymmetry inside `image` 0.25:

| Feature | Encoder | Decoder |
| --- | --- | --- |
| `avif` (was on by default) | yes, `ravif` → `rav1e` | **no** |
| `avif-native` (never enabled) | — | yes, `dav1d` |

So the default setup could **write** AVIF and could not **read** it back:
`--mask out.avif` produced a lossy (quality 80) file of a binary mask that
nothing here could reopen. That is why it was removed — not for size.

It was never a Lambda win. Measured `rav1e` markers: 33 426 in the debug CLI,
1 250 in local `--release`, 37 in the zigbuild CLI, and **0** in the zigbuild
`bootstrap` — because the handler already passed `default-features = false`,
and feature unification is a workspace effect.

What changed:

- `image` is now declared once in `[workspace.dependencies]` with an explicit
  format list; all four crates use `workspace = true`. One crate opting back
  into defaults would reintroduce the encoder for every binary, which is why
  the definition lives in one place with a comment.
- `rayon` is off. It only gated the `par_*` buffer helpers, which this codebase
  never calls. Tested after the change: no measurable difference on the Otsu
  pipeline (11.5–12.1 ms before, 12.2–14.0 ms after, inside governor noise).
- `tga` was dropped from the list even though it is encodable: `image` has no
  magic-byte sniffer for it, so it is write-only, the same trap in quieter form.

Result: **288 → 237 packages** in `Cargo.lock`, no `rav1e`/`ravif`/
`avif-serialize`/`y4m`, `rav1e` markers 33 426 → 0 in the debug CLI and
37 → 0 in the zigbuild CLI (which also went 27.1 → **23.5 MiB**), and the
pipeline output is byte-identical ignoring the `stats` timings, for both the
Otsu and face paths. The Lambda artifact went 24.8 → **24.2 MiB**.

Verified by comparing the old and new binaries side by side over every
extension: the behaviour is identical for png/jpg/webp/bmp/tiff/pnm and for the
ones that already failed (gif/ico/qoi/hdr/tga). The only difference is `avif`
write, `yes → no`, which is the whole point.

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
