/**
 * Base64 tests. The encoder is hand-written (no `Buffer`, no `btoa`), so it
 * needs to be right for every remainder length and for a multi-chunk input.
 */

import { test } from "node:test";
import assert from "node:assert/strict";

import { base64Decode, base64Encode } from "../src/base64.ts";

const cases: Array<[string, string]> = [
  ["", ""],
  ["f", "Zg=="],
  ["fo", "Zm8="],
  ["foo", "Zm9v"],
  ["foob", "Zm9vYg=="],
  ["fooba", "Zm9vYmE="],
  ["foobar", "Zm9vYmFy"],
];

test("matches the reference vectors", () => {
  for (const [plain, encoded] of cases) {
    assert.equal(base64Encode(new TextEncoder().encode(plain)), encoded, `encode ${plain}`);
    assert.equal(new TextDecoder().decode(base64Decode(encoded)), plain, `decode ${plain}`);
  }
});

test("round-trips every binary value", () => {
  const bytes = new Uint8Array(256);
  for (let i = 0; i < 256; i += 1) bytes[i] = i;
  assert.deepEqual(base64Decode(base64Encode(bytes)), bytes);
});

test("round-trips an input larger than one chunk", () => {
  // The encoder works in 4096×3 byte chunks; make sure the joins are seamless.
  const size = 4096 * 3 * 3 + 7;
  const bytes = new Uint8Array(size);
  for (let i = 0; i < size; i += 1) bytes[i] = (i * 31) & 0xff;

  const encoded = base64Encode(bytes);
  assert.equal(encoded.length, Math.ceil(size / 3) * 4);
  assert.deepEqual(base64Decode(encoded), bytes);
});

test("decodes whitespace and a data: URL prefix", () => {
  const wrapped = "data:image/png;base64,Zm9v\nYmFy";
  assert.equal(new TextDecoder().decode(base64Decode(wrapped)), "foobar");
});

test("rejects an invalid character instead of producing garbage", () => {
  assert.throws(() => base64Decode("Zm9v!!!!"), /invalid base64/);
});

test("an empty input encodes to an empty string", () => {
  assert.equal(base64Encode(new Uint8Array(0)), "");
});
