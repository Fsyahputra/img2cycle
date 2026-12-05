/**
 * Client tests against a local HTTP server.
 *
 * No network: the server is a `node:http` instance on a random port, so the
 * full transport path (fetch → JSON → error mapping → retry) is exercised for
 * real rather than mocked away.
 */

import { test, before, after } from "node:test";
import assert from "node:assert/strict";
import { createServer, type Server, type IncomingMessage, type ServerResponse } from "node:http";
import type { AddressInfo } from "node:net";

import { Img2Cycle, MAX_IMAGE_BYTES, normalizeUrl } from "../src/client.ts";
import {
  Img2CycleError,
  InvalidInputError,
  NoForegroundError,
  ServiceUnavailableError,
  TransportError,
  UnauthorizedError,
} from "../src/errors.ts";
import { makePng } from "./images.ts";

/** A tiny valid reply, so the client's shape checks pass. */
const REPLY = {
  version: 2,
  epicycles: [
    {
      transform: { scale: 0.5, offset: { re: 0.5, im: 0.5 } },
      center: { re: 0, im: 0 },
      terms: [{ freq: 1, amp: 1, phase: 0 }],
      closed: true,
      point_count: 64,
      path_length: 6.28,
      reconstruction_error: 0,
      area: 0.2,
    },
  ],
};

interface Recorded {
  path: string;
  headers: Record<string, string | string[] | undefined>;
  body: string;
}

/** A server whose behaviour each test sets. */
let server: Server;
let baseUrl: string;
let recorded: Recorded[] = [];
let responder: (req: IncomingMessage, res: ServerResponse) => void;

before(async () => {
  server = createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on("data", (chunk: Buffer) => chunks.push(chunk));
    req.on("end", () => {
      recorded.push({
        path: req.url ?? "",
        headers: req.headers,
        body: Buffer.concat(chunks).toString("utf8"),
      });
      responder(req, res);
    });
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const address = server.address() as AddressInfo;
  baseUrl = `http://127.0.0.1:${address.port}`;
});

after(async () => {
  await new Promise<void>((resolve) => server.close(() => resolve()));
});

function reset(handler: (req: IncomingMessage, res: ServerResponse) => void): void {
  recorded = [];
  responder = handler;
}

function json(res: ServerResponse, status: number, body: unknown): void {
  res.writeHead(status, { "content-type": "application/json" });
  res.end(JSON.stringify(body));
}

function client(overrides: { token?: string; maxRetries?: number } = {}): Img2Cycle {
  return new Img2Cycle({
    url: `${baseUrl}/`,
    token: overrides.token ?? "secret-token",
    maxRetries: overrides.maxRetries ?? 0,
  });
}

test("sends the token header and a JSON payload with base64", async () => {
  reset((_req, res) => json(res, 200, REPLY));

  const image = makePng(20, 10);
  await client().analyze(image, { mode: "face", top: 8 });

  assert.equal(recorded.length, 1);
  assert.equal(recorded[0]!.headers["x-img2cycle-token"], "secret-token");
  assert.equal(recorded[0]!.headers["content-type"], "application/json");

  const payload = JSON.parse(recorded[0]!.body);
  assert.equal(payload.mode, "face");
  assert.equal(payload.top, 8);
  assert.ok(typeof payload.image_base64 === "string" && payload.image_base64.length > 0);
});

test("omits options that were not set", async () => {
  reset((_req, res) => json(res, 200, REPLY));
  await client().analyze(makePng(4, 4), {});
  const payload = JSON.parse(recorded[0]!.body);
  assert.deepEqual(Object.keys(payload).sort(), ["image_base64"]);
});

test("400 maps to InvalidInputError and is not retried", async () => {
  reset((_req, res) =>
    json(res, 400, { errorType: "InvalidInput", errorMessage: "not base64" }),
  );
  const err = await client({ maxRetries: 3 }).analyze(makePng(4, 4)).catch((e) => e);
  assert.ok(err instanceof InvalidInputError);
  assert.equal(err.status, 400);
  assert.equal(err.errorType, "InvalidInput");
  assert.equal(recorded.length, 1, "a 400 must not be retried");
});

test("401 maps to UnauthorizedError and is not retried", async () => {
  reset((_req, res) =>
    json(res, 401, { errorType: "Unauthorized", errorMessage: "bad token" }),
  );
  const err = await client({ maxRetries: 3 }).analyze(makePng(4, 4)).catch((e) => e);
  assert.ok(err instanceof UnauthorizedError);
  assert.equal(recorded.length, 1);
});

test("422 maps to NoForegroundError", async () => {
  reset((_req, res) =>
    json(res, 422, { errorType: "NoForeground", errorMessage: "nothing found" }),
  );
  const err = await client().analyze(makePng(4, 4)).catch((e) => e);
  assert.ok(err instanceof NoForegroundError);
});

test("503 is retried once, then succeeds", async () => {
  let calls = 0;
  reset((_req, res) => {
    calls += 1;
    if (calls === 1) {
      json(res, 503, { errorType: "ModelUnavailable", errorMessage: "cold" });
      return;
    }
    json(res, 200, REPLY);
  });

  const reply = await client({ maxRetries: 1 }).analyze(makePng(4, 4));
  assert.equal(reply.version, 2);
  assert.equal(recorded.length, 2, "expected exactly one retry");
});

test("503 on every attempt surfaces ServiceUnavailableError", async () => {
  reset((_req, res) =>
    json(res, 503, { errorType: "ModelUnavailable", errorMessage: "always" }),
  );
  const err = await client({ maxRetries: 1 }).analyze(makePng(4, 4)).catch((e) => e);
  assert.ok(err instanceof ServiceUnavailableError);
  assert.equal(recorded.length, 2);
});

test("a non-JSON reply is a TransportError, not a parse error", async () => {
  reset((_req, res) => {
    res.writeHead(502, { "content-type": "text/html" });
    res.end("<html>bad gateway</html>");
  });
  const err = await client().analyze(makePng(4, 4)).catch((e) => e);
  assert.ok(err instanceof TransportError);
  assert.equal(err.status, 502);
});

test("an AWS-shaped JSON error without errorType still maps", async () => {
  // What a Function URL without its resource policy returns.
  reset((_req, res) =>
    json(res, 403, { Message: "Forbidden. Invoking a Function URL requires both…" }),
  );
  const err = await client().analyze(makePng(4, 4)).catch((e) => e);
  assert.ok(err instanceof UnauthorizedError);
  assert.match(err.message, /Forbidden/);
});

test("an oversized image never reaches the network", async () => {
  reset((_req, res) => json(res, 200, REPLY));
  const huge = new Uint8Array(MAX_IMAGE_BYTES + 1);
  const err = await client().analyze(huge).catch((e) => e);
  assert.ok(err instanceof Img2CycleError);
  assert.equal(err.errorType, "ImageTooLarge");
  assert.equal(recorded.length, 0, "no request may be sent");
});

test("an empty image is rejected before sending", async () => {
  reset((_req, res) => json(res, 200, REPLY));
  const err = await client().analyze(new Uint8Array(0)).catch((e) => e);
  assert.ok(err instanceof InvalidInputError);
  assert.equal(recorded.length, 0);
});

test("scene() sniffs the image size and returns pixels", async () => {
  reset((_req, res) => json(res, 200, REPLY));
  const scene = await client().scene(makePng(400, 200), {
    viewport: { width: 400, height: 200 },
  });
  assert.deepEqual(scene.image, { width: 400, height: 200 });
  assert.equal(scene.parts.length, 1);
  assert.ok(scene.parts[0]!.svgPath.endsWith("Z"));
});

test("scene() honours an explicit imageSize override", async () => {
  reset((_req, res) => json(res, 200, REPLY));
  const scene = await client().scene(new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]), {
    viewport: { width: 400, height: 400 },
    imageSize: { width: 1000, height: 500 },
  });
  assert.deepEqual(scene.image, { width: 1000, height: 500 });
});

test("scene() refuses an unknown format instead of guessing", async () => {
  reset((_req, res) => json(res, 200, REPLY));
  const err = await client()
    .scene(new Uint8Array([9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9]), {
      viewport: { width: 400, height: 400 },
    })
    .catch((e) => e);
  assert.ok(err instanceof Img2CycleError);
  assert.equal(err.errorType, "ImageSizeUnknown");
  assert.equal(recorded.length, 0, "nothing should be sent without a known size");
});

test("a timeout surfaces as TransportError", async () => {
  reset(() => {
    // Never respond.
  });
  const slow = new Img2Cycle({
    url: `${baseUrl}/`,
    token: "t",
    timeoutMs: 60,
    maxRetries: 0,
  });
  const err = await slow.analyze(makePng(4, 4)).catch((e) => e);
  assert.ok(err instanceof TransportError);
  assert.match(err.message, /timed out/);
});

test("a connection failure surfaces as TransportError", async () => {
  const dead = new Img2Cycle({
    url: "http://127.0.0.1:1/",
    token: "t",
    maxRetries: 0,
  });
  const err = await dead.analyze(makePng(4, 4)).catch((e) => e);
  assert.ok(err instanceof TransportError);
});

test("a JSON body without epicycles is a TransportError", async () => {
  reset((_req, res) => json(res, 200, { ok: true }));
  const err = await client().analyze(makePng(4, 4)).catch((e) => e);
  assert.ok(err instanceof TransportError);
});

test("toString never reveals the token", () => {
  const c = new Img2Cycle({ url: "https://example.test/", token: "super-secret-value" });
  assert.ok(!c.toString().includes("super-secret-value"));
  assert.match(c.toString(), /\*\*\*/);
  assert.ok(!JSON.stringify(c).includes("super-secret-value"));
});

test("the constructor rejects a missing URL, a missing token, and an empty token", () => {
  assert.throws(() => new Img2Cycle({ token: "t" }), /missing Function URL/);
  assert.throws(() => new Img2Cycle({ url: "https://x.test/" }), /missing token/);
  assert.throws(
    () => new Img2Cycle({ url: "https://x.test/", token: "" }),
    /token is empty/,
  );
});

test("normalizeUrl collapses trailing slashes but keeps the scheme", () => {
  assert.equal(normalizeUrl("https://x.test"), "https://x.test/");
  assert.equal(normalizeUrl("https://x.test/"), "https://x.test/");
  assert.equal(normalizeUrl("https://x.test/a//"), "https://x.test/a/");
  assert.throws(() => normalizeUrl("x.test/"), /http/);
});
