/**
 * Live test against the deployed Function URL. Opt-in.
 *
 *     IMG2CYCLE_LIVE=1 npm test
 *
 * This is the only test that touches the network, and the only one that costs
 * anything, so it is skipped unless asked for explicitly.
 */

import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { join } from "node:path";

import { fromEnv } from "../src/node.ts";
import { detectImageSize } from "../src/image.ts";

const enabled = process.env.IMG2CYCLE_LIVE === "1";
const PORTRAIT = join(import.meta.dirname, "..", "..", "..", "examples/out/source/portrait.jpg");

test("live: otsu round trip", { skip: !enabled }, async () => {
  const client = fromEnv();
  const bytes = new Uint8Array(readFileSync(PORTRAIT));

  const scene = await client.scene(bytes, {
    viewport: { width: 800, height: 600 },
    mode: "otsu",
    terms: 16,
  });

  assert.deepEqual(scene.image, { width: 512, height: 451 });
  assert.equal(scene.parts.length, 1);
  assert.ok(scene.parts[0]!.svgPath.endsWith("Z"));
  assert.ok(scene.parts[0]!.bounds.width > 100);
});

test("live: face round trip keeps every part inside the image box", { skip: !enabled }, async () => {
  const client = fromEnv();
  const bytes = new Uint8Array(readFileSync(PORTRAIT));

  const scene = await client.scene(bytes, {
    viewport: { width: 640, height: 640 },
    mode: "face",
    terms: 32,
  });

  assert.ok(scene.parts.length >= 10, `expected a full face, got ${scene.parts.length}`);
  assert.equal(scene.image.width, 512);
  assert.match(detectImageSize(bytes) ? "known" : "unknown", /known/);

  const { x, y, width, height } = scene.bounds();
  assert.ok(x >= -1, `left edge ${x} escaped the viewport`);
  assert.ok(y >= -1, `top edge ${y} escaped the viewport`);
  assert.ok(x + width <= 641, "right edge escaped the viewport");
  assert.ok(y + height <= 641, "bottom edge escaped the viewport");
});

test("live: a bad token is rejected", { skip: !enabled }, async () => {
  const client = fromEnv();
  const wrong = new (client.constructor as typeof import("../src/client.ts").Img2Cycle)({
    url: client.url,
    token: "definitely-not-the-token",
    maxRetries: 0,
  });
  const err = await wrong
    .analyze(new Uint8Array(readFileSync(PORTRAIT)))
    .catch((e: unknown) => e);
  const { UnauthorizedError } = await import("../src/errors.ts");
  assert.ok(err instanceof UnauthorizedError);
});
