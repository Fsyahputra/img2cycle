/**
 * The sniffer has to agree with `image` (the crate) on dimensions, because a
 * mismatch does not throw — it shifts every part a few per cent.
 *
 * These tests are written against behaviour verified by running the real core
 * binary on generated images, so they encode observations, not guesses.
 */

import { test } from "node:test";
import assert from "node:assert/strict";

import { detectImageSize, mimeTypeOf } from "../src/image.ts";
import {
  makeBmp,
  makeGif,
  makeHdr,
  makeIco,
  makeJpeg,
  makePng,
  makePnm,
  makeQoi,
  makeTiff,
  makeWebp,
} from "./images.ts";

test("PNG reads IHDR", () => {
  assert.deepEqual(detectImageSize(makePng(401, 267)), { width: 401, height: 267 });
});

test("JPEG reads SOF0", () => {
  assert.deepEqual(detectImageSize(makeJpeg(454, 400)), { width: 454, height: 400 });
});

test("JPEG progressive (SOF2) is read the same way", () => {
  const bytes = makeJpeg(1200, 800, { progressive: true });
  assert.deepEqual(detectImageSize(bytes), { width: 1200, height: 800 });
});

test("JPEG with EXIF orientation is NOT rotated", () => {
  // Verified against the real core: injecting Orientation=6 (rotate 90 CW) into
  // an otherwise identical JPEG leaves `offset`/`scale` byte-identical, because
  // image::load_from_memory never calls apply_orientation.
  const plain = makeJpeg(454, 400);
  const tagged = makeJpeg(454, 400, { exifOrientation: 6 });
  assert.deepEqual(detectImageSize(tagged), detectImageSize(plain));
  assert.deepEqual(detectImageSize(tagged), { width: 454, height: 400 });
});

test("WebP lossy reads the 14-bit frame dimensions", () => {
  assert.deepEqual(detectImageSize(makeWebp(640, 480, "lossy")), { width: 640, height: 480 });
});

test("WebP lossless reads VP8L bit packing", () => {
  assert.deepEqual(detectImageSize(makeWebp(640, 480, "lossless")), { width: 640, height: 480 });
});

test("WebP extended reads the VP8X canvas minus one", () => {
  assert.deepEqual(detectImageSize(makeWebp(1, 1, "extended")), { width: 1, height: 1 });
  assert.deepEqual(detectImageSize(makeWebp(16384, 9000, "extended")), {
    width: 16384,
    height: 9000,
  });
});

test("GIF uses the logical screen descriptor, not the first frame", () => {
  // The core decodes an animated GIF as one canvas. The fixture's frames are
  // half the canvas on purpose, so reporting frame 0 would fail here.
  const bytes = makeGif(300, 180, 3);
  assert.deepEqual(detectImageSize(bytes), { width: 300, height: 180 });
});

test("BMP handles a negative height (top-down)", () => {
  assert.deepEqual(detectImageSize(makeBmp(403, 269)), { width: 403, height: 269 });
  assert.deepEqual(detectImageSize(makeBmp(403, 269, true)), { width: 403, height: 269 });
});

test("PNM skips comments before the dimensions", () => {
  assert.deepEqual(detectImageSize(makePnm(405, 273)), { width: 405, height: 273 });
});

test("TIFF reads IFD0 in both byte orders", () => {
  assert.deepEqual(detectImageSize(makeTiff(800, 600, true)), { width: 800, height: 600 });
  assert.deepEqual(detectImageSize(makeTiff(800, 600, false)), { width: 800, height: 600 });
});

test("HDR scans the header for -Y/+X", () => {
  assert.deepEqual(detectImageSize(makeHdr(1024, 512)), { width: 1024, height: 512 });
});

test("QOI reads the header", () => {
  assert.deepEqual(detectImageSize(makeQoi(77, 55)), { width: 77, height: 55 });
});

test("ICO picks by bits-per-pixel first, then area — like image::best_entry", () => {
  // image compares (bits_per_pixel, width * height) as a tuple, bits first and
  // *higher is better*. A deeper 256x256 entry therefore wins over a shallower
  // 16x16 one even though it is also larger; the interesting case is a deep
  // small entry against a shallow big one, which is what a naive
  // "take the biggest" would get wrong.
  const ico = makeIco([
    { size: 256, bitsPerPixel: 16 },
    { size: 16, bitsPerPixel: 32 },
  ]);
  assert.deepEqual(
    detectImageSize(ico),
    { width: 16, height: 16 },
    "32bpp must outrank 16bpp regardless of area",
  );
});

test("ICO breaks a bpp tie on area, and size 0 means 256", () => {
  const tie = makeIco([
    { size: 64, bitsPerPixel: 32 },
    { size: 256, bitsPerPixel: 32 },
  ]);
  assert.deepEqual(detectImageSize(tie), { width: 256, height: 256 });

  const zero = makeIco([{ size: 256, bitsPerPixel: 24 }]);
  assert.deepEqual(detectImageSize(zero), { width: 256, height: 256 });
});

test("unrecognised bytes return null rather than a guess", () => {
  assert.equal(detectImageSize(new Uint8Array(64)), null);
  // AVIF is deliberately unsupported: the core has no decoder for it.
  const avif = new Uint8Array(64);
  avif.set([0, 0, 0, 0x0c, 0x66, 0x74, 0x79, 0x70], 0);
  assert.equal(detectImageSize(avif), null);
});

test("a zero dimension is rejected", () => {
  const broken = makePng(10, 10);
  new DataView(broken.buffer).setUint32(20, 0, false); // IHDR height = 0
  assert.equal(detectImageSize(broken), null);
});

test("mimeTypeOf matches the magic bytes", () => {
  assert.equal(mimeTypeOf(makePng(4, 4)), "image/png");
  assert.equal(mimeTypeOf(makeJpeg(4, 4)), "image/jpeg");
  assert.equal(mimeTypeOf(makeWebp(4, 4)), "image/webp");
  assert.equal(mimeTypeOf(makeGif(4, 4)), "image/gif");
  assert.equal(mimeTypeOf(makeBmp(4, 4)), "image/bmp");
  assert.equal(mimeTypeOf(makeTiff(4, 4)), "image/tiff");
});
