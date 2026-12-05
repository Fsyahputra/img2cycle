/**
 * Synthetic image builders for the tests.
 *
 * Every fixture is generated here rather than committed: a 6 MB binary in git
 * is worse than thirty lines of header writing, and generating it lets a test
 * state the dimensions it expects on the same line that makes them.
 */

import { deflateSync } from "node:zlib";

function crc32(bytes: Uint8Array): number {
  let crc = 0xffffffff;
  for (let i = 0; i < bytes.length; i += 1) {
    crc ^= bytes[i]!;
    for (let k = 0; k < 8; k += 1) {
      crc = crc & 1 ? (crc >>> 1) ^ 0xedb88320 : crc >>> 1;
    }
  }
  return (crc ^ 0xffffffff) >>> 0;
}

function pngChunk(type: string, data: Uint8Array): Uint8Array {
  const out = new Uint8Array(12 + data.length);
  const view = new DataView(out.buffer);
  view.setUint32(0, data.length, false);
  for (let i = 0; i < 4; i += 1) out[4 + i] = type.charCodeAt(i);
  out.set(data, 8);
  view.setUint32(8 + data.length, crc32(out.subarray(4, 8 + data.length)), false);
  return out;
}

function concat(parts: Uint8Array[]): Uint8Array {
  const total = parts.reduce((n, p) => n + p.length, 0);
  const out = new Uint8Array(total);
  let at = 0;
  for (const part of parts) {
    out.set(part, at);
    at += part.length;
  }
  return out;
}

/** A greyscale PNG with a black disc in the upper-left quadrant. */
export function makePng(width: number, height: number): Uint8Array {
  const rows: Uint8Array[] = [];
  const cx = Math.floor(width / 4);
  const cy = Math.floor(height / 4);
  const r = Math.max(2, Math.floor(Math.min(width, height) / 8));
  for (let y = 0; y < height; y += 1) {
    const row = new Uint8Array(1 + width);
    row[0] = 0; // filter: none
    for (let x = 0; x < width; x += 1) {
      const inside = (x - cx) ** 2 + (y - cy) ** 2 <= r * r;
      row[1 + x] = inside ? 0 : 255;
    }
    rows.push(row);
  }

  const ihdr = new Uint8Array(13);
  const ihdrView = new DataView(ihdr.buffer);
  ihdrView.setUint32(0, width, false);
  ihdrView.setUint32(4, height, false);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 0; // greyscale

  return concat([
    new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    pngChunk("IHDR", ihdr),
    pngChunk("IDAT", deflateSync(concat(rows))),
    pngChunk("IEND", new Uint8Array(0)),
  ]);
}

/** A SOI + minimal APP0 + SOF segment carrying the given dimensions. */
export function makeJpeg(
  width: number,
  height: number,
  options: { progressive?: boolean; exifOrientation?: number } = {},
): Uint8Array {
  const parts: Uint8Array[] = [new Uint8Array([0xff, 0xd8])];

  if (options.exifOrientation !== undefined) {
    // Minimal little-endian TIFF with one IFD entry: tag 0x0112 (Orientation).
    const tiff = new Uint8Array(8 + 2 + 12 + 4);
    tiff.set([0x49, 0x49, 0x2a, 0x00], 0);
    new DataView(tiff.buffer).setUint32(4, 8, true);
    new DataView(tiff.buffer).setUint16(8, 1, true); // one entry
    new DataView(tiff.buffer).setUint16(10, 0x0112, true);
    new DataView(tiff.buffer).setUint16(12, 3, true); // SHORT
    new DataView(tiff.buffer).setUint32(14, 1, true); // count
    new DataView(tiff.buffer).setUint16(18, options.exifOrientation, true);
    const payload = concat([new Uint8Array([0x45, 0x78, 0x69, 0x66, 0x00, 0x00]), tiff]);
    const app1 = new Uint8Array(4 + payload.length);
    app1.set([0xff, 0xe1], 0);
    new DataView(app1.buffer).setUint16(2, payload.length + 2, false);
    app1.set(payload, 4);
    parts.push(app1);
  }

  // APP0 (JFIF) so the segment walk has something to skip.
  parts.push(new Uint8Array([0xff, 0xe0, 0x00, 0x10, 0x4a, 0x46, 0x49, 0x46, 0x00, 0x01, 0x01, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00]));

  const isProgressive = options.progressive === true;
  const sofLength = 17;
  const sof = new Uint8Array(2 + 2 + sofLength);
  sof.set([0xff, isProgressive ? 0xc2 : 0xc0], 0);
  new DataView(sof.buffer).setUint16(2, sofLength + 2, false);
  sof[4] = 8; // precision
  new DataView(sof.buffer).setUint16(5, height, false);
  new DataView(sof.buffer).setUint16(7, width, false);
  sof[9] = 3; // components
  parts.push(sof);

  parts.push(new Uint8Array([0xff, 0xd9]));
  return concat(parts);
}

/** WebP, choosing the sub-format that stores dimensions differently. */
export function makeWebp(
  width: number,
  height: number,
  variant: "lossy" | "lossless" | "extended" = "lossy",
): Uint8Array {
  const header = new Uint8Array(20);
  header.set([0x52, 0x49, 0x46, 0x46], 0); // "RIFF"
  header.set([0x57, 0x45, 0x42, 0x50], 8); // "WEBP"

  if (variant === "lossless") {
    header.set([0x56, 0x50, 0x38, 0x4c], 12); // "VP8L"
    const body = new Uint8Array(5);
    body[0] = 0x2f;
    const bits = (width - 1) | ((height - 1) << 14);
    new DataView(body.buffer).setUint32(1, bits >>> 0, true);
    return concat([header, body]);
  }

  if (variant === "extended") {
    header.set([0x56, 0x50, 0x38, 0x58], 12); // "VP8X"
    const body = new Uint8Array(10);
    body[4] = (width - 1) & 0xff; // canvas width-1, 24-bit LE
    body[5] = ((width - 1) >> 8) & 0xff;
    body[6] = ((width - 1) >> 16) & 0xff;
    body[7] = (height - 1) & 0xff;
    body[8] = ((height - 1) >> 8) & 0xff;
    body[9] = ((height - 1) >> 16) & 0xff;
    return concat([header, body]);
  }

  header.set([0x56, 0x50, 0x38, 0x20], 12); // "VP8 "
  const body = new Uint8Array(10);
  // Frame tag (3 bytes) then the start code 9d 01 2a.
  body.set([0x9d, 0x01, 0x2a], 3);
  new DataView(body.buffer).setUint16(6, width & 0x3fff, false);
  new DataView(body.buffer).setUint16(8, height & 0x3fff, false);
  return concat([header, body]);
}

/** GIF89a with the given logical screen size and frame count (headers only). */
export function makeGif(width: number, height: number, frames = 1): Uint8Array {
  const parts: Uint8Array[] = [];
  const head = new Uint8Array(13);
  head.set([0x47, 0x49, 0x46, 0x38, 0x39, 0x61], 0); // "GIF89a"
  new DataView(head.buffer).setUint16(6, width, true);
  new DataView(head.buffer).setUint16(8, height, true);
  head[10] = 0xf0; // global colour table flag
  parts.push(head);

  // A smaller first frame, deliberately different from the canvas: a decoder
  // that reports frame 0 instead of the canvas would be caught by this.
  for (let k = 0; k < frames; k += 1) {
    const frame = new Uint8Array(10);
    frame[0] = 0x2c; // image descriptor
    new DataView(frame.buffer).setUint16(1, 0, true);
    new DataView(frame.buffer).setUint16(3, 0, true);
    new DataView(frame.buffer).setUint16(5, Math.max(1, Math.floor(width / 2)), true);
    new DataView(frame.buffer).setUint16(7, Math.max(1, Math.floor(height / 2)), true);
    parts.push(frame, new Uint8Array([0x02, 0x02, 0x44, 0x01, 0x00]));
  }
  parts.push(new Uint8Array([0x3b]));
  return concat(parts);
}

/** 24-bit BMP. `topDown` writes a negative height. */
export function makeBmp(width: number, height: number, topDown = false): Uint8Array {
  const rowSize = Math.ceil((width * 3) / 4) * 4;
  const out = new Uint8Array(54 + rowSize * height);
  const view = new DataView(out.buffer);
  out.set([0x42, 0x4d], 0); // "BM"
  view.setUint32(2, out.length, true);
  view.setUint32(10, 54, true);
  view.setUint32(14, 40, true); // BITMAPINFOHEADER
  view.setInt32(18, width, true);
  view.setInt32(22, topDown ? -height : height, true);
  view.setUint16(26, 1, true);
  view.setUint16(28, 24, true);
  return out;
}

/** Binary PPM (`P6`) with a comment before the dimensions. */
export function makePnm(width: number, height: number): Uint8Array {
  const header = new TextEncoder().encode(`P6\n# made by a test\n${width} ${height}\n255\n`);
  return concat([header, new Uint8Array(width * height * 3)]);
}

/**
 * ICO with explicit entries. Each entry is `{ size, bitsPerPixel }`.
 *
 * `image` picks by `(bits_per_pixel, width * height)` in that order, so the
 * tests use this to prove the sniffer reproduces that and not "the largest".
 */
export function makeIco(
  entries: Array<{ size: number; bitsPerPixel: number }>,
): Uint8Array {
  const dirSize = 6 + entries.length * 16;
  const payloadSize = 8;
  const out = new Uint8Array(dirSize + entries.length * payloadSize);
  const view = new DataView(out.buffer);
  view.setUint16(0, 0, true); // reserved
  view.setUint16(2, 1, true); // type: icon
  view.setUint16(4, entries.length, true);

  entries.forEach((entry, index) => {
    const at = 6 + index * 16;
    out[at] = entry.size === 256 ? 0 : entry.size;
    out[at + 1] = entry.size === 256 ? 0 : entry.size;
    view.setUint16(at + 4, 1, true); // colour planes
    view.setUint16(at + 6, entry.bitsPerPixel, true);
    view.setUint32(at + 8, payloadSize, true);
    view.setUint32(at + 12, dirSize + index * payloadSize, true);
  });
  return out;
}

/** Bare TIFF header with IFD0 carrying width/height as SHORT. */
export function makeTiff(width: number, height: number, little = true): Uint8Array {
  const out = new Uint8Array(8 + 2 + 2 * 12 + 4);
  const view = new DataView(out.buffer);
  if (little) {
    out.set([0x49, 0x49, 0x2a, 0x00], 0);
    view.setUint32(4, 8, true);
    view.setUint16(8, 2, true); // two entries
    view.setUint16(10, 256, true);
    view.setUint16(12, 3, true); // SHORT
    view.setUint32(14, 1, true);
    view.setUint16(18, width, true);
    view.setUint16(22, 257, true);
    view.setUint16(24, 3, true);
    view.setUint32(26, 1, true);
    view.setUint16(30, height, true);
  } else {
    out.set([0x4d, 0x4d, 0x00, 0x2a], 0);
    view.setUint32(4, 8, false);
    view.setUint16(8, 2, false);
    view.setUint16(10, 256, false);
    view.setUint16(12, 3, false);
    view.setUint32(14, 1, false);
    view.setUint16(18, width, false);
    view.setUint16(22, 257, false);
    view.setUint16(24, 3, false);
    view.setUint32(26, 1, false);
    view.setUint16(30, height, false);
  }
  return out;
}

/** Radiance HDR text header, with the resolution line placed second. */
export function makeHdr(width: number, height: number): Uint8Array {
  const text = `#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y ${height} +X ${width}\n`;
  return new TextEncoder().encode(text);
}

/** QOI header. */
export function makeQoi(width: number, height: number): Uint8Array {
  const out = new Uint8Array(14);
  out.set([0x71, 0x6f, 0x69, 0x66], 0); // "qoif"
  const view = new DataView(out.buffer);
  view.setUint32(4, width, false);
  view.setUint32(8, height, false);
  return out;
}
