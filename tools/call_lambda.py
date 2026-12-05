#!/usr/bin/env python3
"""Call the deployed img2cycle Lambda and save the epicycle JSON.

Two modes, because the deployment supports two things:

  --url    call the Function URL with plain HTTPS (no AWS credentials needed,
           but the shared secret header must match IMG2CYCLE_TOKEN)
  (none)   invoke directly through the AWS SDK, which needs credentials

Examples
--------
    # Function URL (fast to share, needs the token)
    IMG2CYCLE_TOKEN=... python3 tools/call_lambda.py photo.jpg --url https://abc.lambda-url.ap-southeast-2.on.aws/

    # Direct invocation via boto3/CLI credentials
    python3 tools/call_lambda.py photo.jpg

    # Face parts, keep 32 Fourier terms
    python3 tools/call_lambda.py portrait.jpg --mode face --top 32

Only stdlib is used for the --url path. Direct invocation shells out to the
`aws` CLI, so no boto3 install is required either.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FUNCTION = "img2cycle"
DEFAULT_REGION = "ap-southeast-2"
TOKEN_HEADER = "x-img2cycle-token"

# Lambda's buffered response cap. Base64 inflates by ~4/3, so the image ceiling
# is about 3/4 of this.
MAX_RESPONSE_BYTES = 6 * 1024 * 1024


def build_payload(image: Path, mode: str, top: int | None, **extra) -> dict:
    raw = image.read_bytes()
    size_mb = len(raw) / 1024 / 1024
    if size_mb > 4.4:
        print(
            f"warning: {image.name} is {size_mb:.1f} MB; base64 makes it "
            f"{size_mb * 4 / 3:.1f} MB, near Lambda's 6 MB response limit",
            file=sys.stderr,
        )
    payload = {
        "image_base64": base64.b64encode(raw).decode(),
        "mode": mode,
    }
    if top:
        payload["top"] = top
    payload.update({k: v for k, v in extra.items() if v is not None})
    return payload


def call_url(url: str, payload: dict, token: str | None, timeout: float) -> dict:
    body = json.dumps(payload).encode()
    request = urllib.request.Request(url, data=body, method="POST")
    request.add_header("content-type", "application/json")
    if token:
        request.add_header(TOKEN_HEADER, token)

    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            text = response.read().decode("utf-8", "replace")
            status = response.status
    except urllib.error.HTTPError as err:
        text = err.read().decode("utf-8", "replace")
        status = err.code

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        raise SystemExit(f"non-JSON reply (HTTP {status}): {text[:400]}")

    if status != 200:
        raise SystemExit(
            f"HTTP {status}: {parsed.get('errorType')}: {parsed.get('errorMessage')}"
        )
    return parsed


def call_direct(function: str, region: str, payload: dict, timeout: float) -> dict:
    with tempfile_payload(payload) as path:
        proc = subprocess.run(
            [
                "aws", "lambda", "invoke",
                "--function-name", function,
                "--region", region,
                "--cli-binary-format", "raw-in-base64-out",
                "--payload", f"fileb://{path}",
                "--cli-read-timeout", str(int(timeout)),
                "/dev/stdout",
            ],
            capture_output=True,
        )
    if proc.returncode != 0:
        raise SystemExit(proc.stderr.decode("utf-8", "replace")[:800])

    text = proc.stdout.decode("utf-8", "replace").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        raise SystemExit(f"unexpected output: {text[:400]}")


def tempfile_payload(payload: dict):
    import tempfile

    handle = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
    json.dump(payload, handle)
    handle.close()

    class _Guard:
        def __enter__(self):
            return handle.name

        def __exit__(self, *_):
            Path(handle.name).unlink(missing_ok=True)

    return _Guard()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--url", help="Function URL; omit to invoke directly")
    parser.add_argument("--function", default=DEFAULT_FUNCTION)
    parser.add_argument("--region", default=DEFAULT_REGION)
    parser.add_argument("--mode", default="otsu", choices=["otsu", "segment", "face"])
    parser.add_argument("--top", type=int, default=64)
    parser.add_argument("--threshold", type=int)
    parser.add_argument("--points", type=int)
    parser.add_argument("--parts-main", action="store_true", dest="parts_main")
    parser.add_argument("-o", "--output", type=Path, help="write JSON here")
    parser.add_argument("--timeout", type=float, default=120.0)
    args = parser.parse_args()

    if not args.image.exists():
        raise SystemExit(f"no such image: {args.image}")

    payload = build_payload(
        args.image,
        args.mode,
        args.top,
        threshold=args.threshold,
        points=args.points,
        parts_main=True if args.parts_main else None,
    )

    started = __import__("time").perf_counter()
    if args.url:
        token = os.environ.get("IMG2CYCLE_TOKEN")
        if not token:
            print(
                "note: IMG2CYCLE_TOKEN is not set; if the function requires one "
                "this will fail with 401",
                file=sys.stderr,
            )
        result = call_url(args.url, payload, token, args.timeout)
        via = "function url"
    else:
        result = call_direct(args.function, args.region, payload, args.timeout)
        via = f"direct ({args.function} @ {args.region})"
    elapsed = __import__("time").perf_counter() - started

    if "errorType" in result:
        raise SystemExit(f"{result['errorType']}: {result.get('errorMessage')}")

    parts = len(result.get("epicycles", []))
    labels = [e.get("label") for e in result.get("epicycles", []) if e.get("label")]
    print(f"via      : {via}")
    print(f"roundtrip: {elapsed * 1000:.0f} ms")
    print(f"version  : {result.get('version')}")
    print(f"epicycles: {parts}" + (f"  ({', '.join(labels[:6])}{' …' if len(labels) > 6 else ''})" if labels else ""))

    text = json.dumps(result, indent=2)
    if args.output:
        args.output.write_text(text)
        print(f"written  : {args.output}  ({len(text) / 1024:.1f} KiB)")
    elif len(text) > MAX_RESPONSE_BYTES:
        print("(output too large to print; use -o FILE)", file=sys.stderr)
    else:
        print(text[:400] + ("…" if len(text) > 400 else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
