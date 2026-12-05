#!/usr/bin/env python3
"""Run the Lambda `bootstrap` binary against a fake Runtime API.

This is the closest thing to a real Lambda invocation without deploying. It
proves three things a unit test cannot:

  1. the shipping binary speaks the Runtime API (`/invocation/next` long-poll),
  2. it posts the result to `/invocation/{id}/response` as JSON, and
  3. failures go to `/invocation/{id}/error` with a Lambda-shaped body.

The binary under test is the artifact `tools/build_lambda.sh` produces, so this
validates exactly what would be uploaded.

    python3 tools/test_lambda_local.py                 # otsu, synthetic image
    python3 tools/test_lambda_local.py --mode face     # uses models/ + portrait
    python3 tools/test_lambda_local.py --binary target/debug/bootstrap

Only stdlib is used: no boto3, no extra packages.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BINARY = ROOT / "target/x86_64-unknown-linux-gnu/release/bootstrap"

PORTAL_PREFIX = "/2018-06-01/runtime"


class Collector:
    """Collects what the runtime posts back."""

    def __init__(self, expected: int = 1) -> None:
        self.responses: list[bytes] = []
        self.errors: list[bytes] = []
        self.request_ids: list[str] = []
        self.expected = expected
        self.done = threading.Event()

    @property
    def response(self) -> bytes | None:
        return self.responses[0] if self.responses else None

    @property
    def error(self) -> bytes | None:
        return self.errors[0] if self.errors else None

    def record_response(self, body: bytes) -> None:
        self.responses.append(body)
        if len(self.responses) + len(self.errors) >= self.expected:
            self.done.set()

    def record_error(self, body: bytes) -> None:
        self.errors.append(body)
        if len(self.responses) + len(self.errors) >= self.expected:
            self.done.set()


class QuietServer(ThreadingHTTPServer):
    """A keep-alive connection often dies while we SIGTERM the runtime; that is
    expected and should not print a traceback."""

    daemon_threads = True

    def handle_error(self, request, client_address):
        import sys as _sys

        exc = _sys.exc_info()[1]
        if isinstance(exc, (BrokenPipeError, ConnectionResetError)):
            return
        super().handle_error(request, client_address)


def make_handler(collector: Collector, events: list[bytes], deadline_ms: str):
    counter = {"next": 0}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_args):  # silence
            pass

        def _reply(self, code: int, body: bytes = b"", headers=None):
            try:
                self.send_response(code)
                for key, value in (headers or {}).items():
                    self.send_header(key, value)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if body:
                    self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                # The runtime may close the connection right after reading the
                # event, before we finish writing. Harmless.
                pass

        def do_GET(self):
            if self.path == f"{PORTAL_PREFIX}/invocation/next":
                index = counter["next"]
                counter["next"] += 1
                if index >= len(events):
                    # No more work: block until the harness kills the process.
                    time.sleep(3600)
                    return
                request_id = f"req-{index + 1:03d}"
                collector.request_ids.append(request_id)
                self._reply(
                    200,
                    events[index],
                    {
                        "Lambda-Runtime-Aws-Request-Id": request_id,
                        "Lambda-Runtime-Deadline-Ms": deadline_ms,
                        "Lambda-Runtime-Invoked-Function-Arn": "arn:aws:lambda:us-east-1:000000000000:function:img2cycle-test",
                        "Lambda-Runtime-Trace-Id": "Root=1-00000000-000000000000000000000000",
                        "Content-Type": "application/json",
                    },
                )
            else:
                self._reply(404)

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length else b""
            if self.path.endswith("/response"):
                collector.record_response(body)
                self._reply(202)
            elif self.path.endswith(("/error", "/init/error")):
                collector.record_error(body)
                self._reply(202)
            else:
                self._reply(404)

    return Handler


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def synthetic_png() -> bytes:
    """A 96x96 white canvas with a black square, encoded with zlib+struct.

    Hand-rolled so the harness works even if Pillow is absent.
    """
    import struct
    import zlib

    size, margin = 96, 24
    rows = []
    for y in range(size):
        row = bytearray([0])  # filter type 0
        for x in range(size):
            inside = margin <= x < size - margin and margin <= y < size - margin
            row.append(0 if inside else 255)
        rows.append(bytes(row))
    raw = b"".join(rows)

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    header = struct.pack(">IIBBBBB", size, size, 8, 0, 0, 0, 0)  # 8-bit grayscale
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(raw, 9))
        + chunk(b"IEND", b"")
    )


def invoke(binary: Path, events: list[dict], timeout: float = 120.0) -> dict:
    """Run one process through `events`; return what the runtime posted back.

    Several events in one process is how Lambda actually behaves: a warm
    execution environment serves invocation after invocation, so this is the
    only way to observe that the model cache really is reused.
    """
    collector = Collector(expected=len(events))
    port = free_port()
    deadline_ms = str(int(time.time() * 1000) + int(timeout * 1000))

    server = QuietServer(
        ("127.0.0.1", port),
        make_handler(collector, [json.dumps(e).encode() for e in events], deadline_ms),
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    env = {
        **os.environ,
        "AWS_LAMBDA_RUNTIME_API": f"127.0.0.1:{port}",
        "AWS_LAMBDA_FUNCTION_NAME": "img2cycle-test",
        "AWS_LAMBDA_FUNCTION_MEMORY_SIZE": "2048",
        "AWS_LAMBDA_FUNCTION_VERSION": "$LATEST",
        "AWS_LAMBDA_LOG_STREAM_NAME": "test-stream",
        "AWS_LAMBDA_LOG_GROUP_NAME": "/aws/lambda/img2cycle-test",
        "AWS_LAMBDA_INITIALIZATION_TYPE": "on-demand",
        "RUST_LOG": os.environ.get("RUST_LOG", "info"),
    }

    started = time.perf_counter()
    process = subprocess.Popen(
        [str(binary)],
        cwd=str(ROOT),  # so `models/…` and fixtures resolve
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    got = collector.done.wait(timeout)
    elapsed = time.perf_counter() - started
    process.send_signal(signal.SIGTERM)
    try:
        log, _ = process.communicate(timeout=15)
    except subprocess.TimeoutExpired:
        process.kill()
        log, _ = process.communicate()

    server.shutdown()
    server.server_close()

    return {
        "answered": got,
        "elapsed_s": elapsed,
        "responses": collector.responses,
        "errors": collector.errors,
        "request_ids": collector.request_ids,
        "log": log or "",
    }


def describe(payload: bytes | None) -> dict | None:
    if payload is None:
        return None
    try:
        return json.loads(payload.decode())
    except (UnicodeDecodeError, json.JSONDecodeError):
        return {"_raw_preview": payload[:400].decode("utf-8", "replace")}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--binary",
        type=Path,
        default=DEFAULT_BINARY,
        help=f"bootstrap binary (default: {DEFAULT_BINARY.relative_to(ROOT)})",
    )
    parser.add_argument("--mode", default="otsu", choices=["otsu", "segment", "face"])
    parser.add_argument("--top", type=int, default=64)
    parser.add_argument("--image", type=Path, default=ROOT / "examples/out/source/portrait.jpg")
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument(
        "--skip-url",
        action="store_true",
        help="skip the Function URL envelope checks",
    )
    args = parser.parse_args()

    if not args.binary.exists():
        print(f"error: {args.binary} not found.", file=sys.stderr)
        print("build it with ./tools/build_lambda.sh", file=sys.stderr)
        return 1

    image = args.image.read_bytes() if args.image.exists() else synthetic_png()
    source = str(args.image.relative_to(ROOT)) if args.image.exists() else "synthetic PNG"
    print(f"binary : {args.binary.relative_to(ROOT)}")
    print(f"image  : {source} ({len(image) / 1024:.0f} KiB)")
    print(f"mode   : {args.mode}")

    failures = 0

    # --- warm environment: three invocations in one process -----------------
    # This is what a real Lambda execution environment does, and the only way
    # to observe that the model is loaded once rather than per request.
    print("\n== success case (3 invocations, one process)")
    burst = invoke(
        args.binary,
        [
            {
                "image_base64": base64.b64encode(image).decode(),
                "mode": args.mode,
                "top": args.top,
            }
            for _ in range(3)
        ],
        timeout=args.timeout,
    )
    print(f"answered : {burst['answered']}  ({burst['elapsed_s']:.2f} s wall for 3 calls)")

    if len(burst["responses"]) == 3:
        first = describe(burst["responses"][0])
        print(f"version  : {first.get('version')}")
        print(f"epicycles: {len(first['epicycles'])}")
        labels = [e.get("label") for e in first["epicycles"] if e.get("label")]
        if labels:
            print(f"labels   : {', '.join(labels[:8])}{' …' if len(labels) > 8 else ''}")
        terms = len(first["epicycles"][0].get("terms", [])) if first["epicycles"] else 0
        print(f"terms[0] : {terms} (top={args.top})")
        assert first.get("version") == 2, "contract version must be 2"
        assert terms <= args.top, "top truncation not applied"
        assert all(describe(r) is not None for r in burst["responses"]), "all calls must answer"
    else:
        failures += 1
        print(f"FAILED: expected 3 responses, got {len(burst['responses'])}")
        for err in burst["errors"]:
            print(json.dumps(describe(err), indent=2))

    # The model must be loaded exactly once across the burst.
    cold_loads = burst["log"].count("model loaded (cold)")
    invocations = burst["log"].count("mode=")
    if args.mode in ("face", "segment"):
        if cold_loads == 1:
            print(f"cache    : model loaded once across {invocations} invocations ✓")
        else:
            failures += 1
            print(f"FAILED: model loaded {cold_loads} times, expected exactly 1")
    else:
        print("cache    : n/a (otsu uses no model)")

    # --- Function URL shape -----------------------------------------------
    # The deployed function serves both direct invocations and a Function URL.
    # These checks prove the envelope and the status mapping without deploying.
    if not args.skip_url:
        print("\n== function url envelope")
        inner = {
            "image_base64": base64.b64encode(image).decode(),
            "mode": args.mode,
            "top": args.top,
        }
        envelope = {
            "version": "2.0",
            "routeKey": "$default",
            "rawPath": "/",
            "headers": {"content-type": "application/json"},
            "body": json.dumps(inner),
            "isBase64Encoded": False,
        }
        url_result = invoke(args.binary, [envelope], timeout=args.timeout)
        url_body = describe(url_result["responses"][0]) if url_result["responses"] else None
        if url_body and url_body.get("statusCode") == 200:
            print("status   : 200")
            inner_body = json.loads(url_body["body"])
            print(f"version  : {inner_body.get('version')}  epicycles: {len(inner_body.get('epicycles', []))}")
        else:
            failures += 1
            print("FAILED: function url envelope did not return statusCode 200")
            if url_body:
                print(json.dumps(url_body, indent=2)[:800])

        # Bad input must produce a 4xx with the errorType/errorMessage body.
        bad_env = dict(envelope)
        bad_env["body"] = json.dumps({"image_base64": "!!! not base64"})
        bad_result = invoke(args.binary, [bad_env], timeout=args.timeout)
        bad_body = describe(bad_result["responses"][0]) if bad_result["responses"] else None
        if bad_body and bad_body.get("statusCode") == 400:
            inner_err = json.loads(bad_body["body"])
            print(f"bad input: 400, errorType={inner_err.get('errorType')}")
            assert inner_err.get("errorType") == "InvalidInput"
        else:
            failures += 1
            print("FAILED: bad input did not map to 400")
            if bad_body:
                print(json.dumps(bad_body, indent=2)[:600])

    # --- error path --------------------------------------------------------
    print("\n== error case (invalid base64)")
    bad = invoke(
        args.binary,
        [{"image_base64": "definitely not base64 !!", "mode": "otsu"}],
        timeout=args.timeout,
    )
    error_body = describe(bad["errors"][0] if bad["errors"] else None)
    print(f"answered : {bad['answered']}  ({bad['elapsed_s']:.2f} s wall)")
    if error_body:
        print(f"errorType    : {error_body.get('errorType')}")
        print(f"errorMessage : {str(error_body.get('errorMessage'))[:120]}")
        assert not bad["responses"], "a failed invocation must not post a response"
        # A type name from std::any::type_name is useless to a client; the
        # handler defines its own taxonomy.
        assert error_body.get("errorType") == "InvalidInput", (
            f"expected errorType=InvalidInput, got {error_body.get('errorType')!r}"
        )
    else:
        failures += 1
        print("FAILED: runtime did not report the failure to /error")

    # --- runtime log -------------------------------------------------------
    interesting = [
        line
        for line in burst["log"].splitlines()
        if any(k in line for k in ("model loaded", "ok request", "failed", "panic", "error"))
    ]
    if interesting:
        print("\n== runtime log")
        for line in interesting[:12]:
            print(f"  {line}")

    print("\nRESULT:", "PASS" if failures == 0 else f"FAIL ({failures})")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
