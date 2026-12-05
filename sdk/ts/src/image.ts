/**
 * Source image dimensions, read from the file header.
 *
 * Why this exists at all: the Lambda reply carries three placement numbers
 * (`transform.scale`, `transform.offset.re`, `transform.offset.im`) but they
 * were produced with three *different* divisors:
 *
 * ```text
 * scale     = radius_px        / min(width, height)
 * offset.re = centroid_x_px    / width
 * offset.im = centroid_y_px    / height
 * ```
 *
 * So recovering pixels needs the image size, and it cannot be derived from the
 * reply. The reply does not include it, and this SDK is the side that holds the
 * bytes, so the bytes are what we read.
 *
 * Three rules keep this in agreement with `image` (the crate the core uses):
 *
 * 1. **Never apply EXIF orientation.** `image::load_from_memory` does not call
 *    `apply_orientation`, so the core's width/height are the ones in the file
 *    header. A phone JPEG tagged `Orientation=6` is decoded unrotated. Applying
 *    the tag here would rotate our result against the server's.
 * 2. **GIF uses the logical screen descriptor**, not the first frame: the core
 *    decodes a multi-frame GIF as one canvas. Verified with a 3-frame 300x180
 *    GIF that reports the centroid of a blob on a 300x180 canvas.
 * 3. **ICO goes through `best_entry`**, not the first entry: `image` scores
 *    entries by `(bits_per_pixel, width * height)`, bits first. Taking entry 0
 *    would silently pick the smallest icon when a 16-bit entry appears later.
 *
 * Anything unrecognised returns `null` and the caller raises
 * `ImageSizeUnknownError`; guessing here would shift every part on screen by a
 * few percent, which is much harder to notice than an error.
 */

import type { Size } from "./types.ts";

/** Width/height of an encoded image, or `null` if the header is unrecognised. */
export function detectImageSize(bytes: Uint8Array): Size | null {
  if (bytes.length < 8) return null;
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);

  const png = detectPng(view, bytes);
  if (png) return png;
  const jpeg = detectJpeg(bytes);
  if (jpeg) return jpeg;
  const webp = detectWebp(view, bytes);
  if (webp) return webp;
  const gif = detectGif(view, bytes);
  if (gif) return gif;
  const bmp = detectBmp(view, bytes);
  if (bmp) return bmp;
  const pnm = detectPnm(bytes);
  if (pnm) return pnm;
  const ico = detectIco(view, bytes);
  if (ico) return ico;
  const tiff = detectTiff(view, bytes);
  if (tiff) return tiff;
  const qoi = detectQoi(view, bytes);
  if (qoi) return qoi;
  return detectHdr(bytes);
}

/** The MIME type implied by the magic bytes, for a `data:` URL. */
export function mimeTypeOf(bytes: Uint8Array): string {
  const startsWith = (...sig: number[]): boolean =>
    sig.every((b, i) => bytes[i] === b);

  if (startsWith(0x89, 0x50, 0x4e, 0x47)) return "image/png";
  if (startsWith(0xff, 0xd8, 0xff)) return "image/jpeg";
  if (startsWith(0x47, 0x49, 0x46, 0x38)) return "image/gif";
  if (startsWith(0x52, 0x49, 0x46, 0x46) && ascii(bytes, 8, 4) === "WEBP") {
    return "image/webp";
  }
  if (startsWith(0x42, 0x4d)) return "image/bmp";
  if (startsWith(0x49, 0x49, 0x2a, 0x00) || startsWith(0x4d, 0x4d, 0x00, 0x2a)) {
    return "image/tiff";
  }
  if (startsWith(0x71, 0x6f, 0x69, 0x66)) return "image/qoi";
  if (startsWith(0x23, 0x3f)) return "image/vnd.radiance";
  if (startsWith(0x00, 0x00, 0x01, 0x00)) return "image/x-icon";
  if (startsWith(0x50, 0x35) || startsWith(0x50, 0x36)) return "image/x-portable-pixmap";
  if (startsWith(0x00, 0x00, 0x00, 0x0c) && ascii(bytes, 4, 4) === "ftyp") {
    return "image/avif";
  }
  return "application/octet-stream";
}

function ascii(bytes: Uint8Array, offset: number, length: number): string {
  let s = "";
  for (let i = 0; i < length; i += 1) {
    s += String.fromCharCode(bytes[offset + i] ?? 0);
  }
  return s;
}

function u16be(view: DataView, offset: number): number {
  return view.getUint16(offset, false);
}

function u32be(view: DataView, offset: number): number {
  return view.getUint32(offset, false);
}

function u32le(view: DataView, offset: number): number {
  return view.getUint32(offset, true);
}

function i32le(view: DataView, offset: number): number {
  return view.getInt32(offset, true);
}

function sized(width: number, height: number): Size | null {
  // A zero dimension is a corrupt header, not a usable size.
  return width > 0 && height > 0 ? { width, height } : null;
}

/** PNG: signature, then an IHDR chunk at byte 16. */
function detectPng(view: DataView, bytes: Uint8Array): Size | null {
  if (bytes.length < 24) return null;
  if (ascii(bytes, 12, 4) !== "IHDR") return null;
  if (u32be(view, 0) !== 0x89504e47) return null;
  return sized(u32be(view, 16), u32be(view, 20));
}

/**
 * JPEG: walk the segment chain until a Start Of Frame marker.
 *
 * `SOF0`..`SOF15` carry the dimensions, except `0xC4` (Huffman tables), `0xC8`
 * (reserved) and `0xCC` (arithmetic coding tables), which share the range but
 * are not frames. Progressive JPEGs use `SOF2` and therefore take the same path.
 */
function detectJpeg(bytes: Uint8Array): Size | null {
  if (bytes.length < 4) return null;
  if (bytes[0] !== 0xff || bytes[1] !== 0xd8) return null;

  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let i = 2;
  while (i + 9 < bytes.length) {
    if (bytes[i] !== 0xff) {
      i += 1; // resynchronise: some encoders pad with junk
      continue;
    }
    const marker = bytes[i + 1] ?? 0;
    // Standalone markers carry no length field.
    if (marker === 0xd8 || marker === 0xd9 || (marker >= 0xd0 && marker <= 0xd7)) {
      i += 2;
      continue;
    }
    if (marker === 0xda) return null; // start of scan: no SOF seen, give up
    const length = u16be(view, i + 2);
    if (length < 2) return null;
    const isSof =
      marker >= 0xc0 && marker <= 0xcf &&
      marker !== 0xc4 && marker !== 0xc8 && marker !== 0xcc;
    if (isSof) {
      // SOF payload: precision (1), height (2), width (2)
      return sized(u16be(view, i + 7), u16be(view, i + 5));
    }
    i += 2 + length;
  }
  return null;
}

/**
 * WebP: three sub-formats, each holding the size in a different place.
 *
 * - `VP8 ` (lossy): 3-byte frame tag, 3-byte start code, then 14-bit dims.
 * - `VP8L` (lossless): 1 signature byte, then 14 bits of width-1 and 14 of
 *   height-1, packed little-endian.
 * - `VP8X` (extended/alpha/animation): 24-bit canvas size minus one, stored
 *   after a 4-byte flags field.
 */
function detectWebp(view: DataView, bytes: Uint8Array): Size | null {
  const chunk = ascii(bytes, 12, 4);
  if (chunk === "VP8 ") {
    // Frame tag (3) + start code 0x9d 0x01 0x2a (3) = 6 bytes, then dims.
    const base = 20 + 6;
    if (bytes.length < base + 4) return null;
    return sized(u16be(view, base) & 0x3fff, u16be(view, base + 2) & 0x3fff);
  }
  if (chunk === "VP8L") {
    const base = 20 + 1;
    if (bytes.length < base + 4) return null;
    const bits = u32le(view, base);
    return sized((bits & 0x3fff) + 1, ((bits >> 14) & 0x3fff) + 1);
  }
  if (chunk === "VP8X") {
    const base = 20 + 4;
    if (bytes.length < base + 6) return null;
    const w = bytes[base]! | (bytes[base + 1]! << 8) | (bytes[base + 2]! << 16);
    const h = bytes[base + 3]! | (bytes[base + 4]! << 8) | (bytes[base + 5]! << 16);
    return sized(w + 1, h + 1);
  }
  return null;
}

/** GIF: the logical screen descriptor, bytes 6..10 (little-endian). */
function detectGif(view: DataView, bytes: Uint8Array): Size | null {
  if (ascii(bytes, 0, 3) !== "GIF") return null;
  return sized(view.getUint16(6, true), view.getUint16(8, true));
}

/** BMP: `BITMAPINFOHEADER`; a negative height means a top-down bitmap. */
function detectBmp(view: DataView, bytes: Uint8Array): Size | null {
  if (ascii(bytes, 0, 2) !== "BM") return null;
  if (bytes.length < 26) return null;
  const headerSize = u32le(view, 14);
  // OS/2 v1 headers are 12 bytes and use 16-bit fields; everything modern is
  // at least 40. The 16-bit form is rare enough to reject rather than misread.
  if (headerSize < 40) return null;
  return sized(Math.abs(i32le(view, 18)), Math.abs(i32le(view, 22)));
}

/** PNM: `P5`/`P6` with `#` comments and arbitrary whitespace. */
function detectPnm(bytes: Uint8Array): Size | null {
  if (bytes[0] !== 0x50) return null;
  const kind = bytes[1];
  if (kind !== 0x35 && kind !== 0x36) return null; // only P5 (gray) / P6 (rgb)

  const fields: number[] = [];
  let i = 2;
  while (i < bytes.length && fields.length < 2) {
    const c = bytes[i]!;
    if (c === 0x23) {
      // Comment: skip to end of line.
      while (i < bytes.length && bytes[i] !== 0x0a) i += 1;
      continue;
    }
    if (c === 0x20 || c === 0x09 || c === 0x0a || c === 0x0d) {
      i += 1;
      continue;
    }
    let value = 0;
    let digits = 0;
    while (i < bytes.length && bytes[i]! >= 0x30 && bytes[i]! <= 0x39) {
      value = value * 10 + (bytes[i]! - 0x30);
      i += 1;
      digits += 1;
    }
    if (digits === 0) return null;
    fields.push(value);
  }
  if (fields.length < 2) return null;
  return sized(fields[0]!, fields[1]!);
}

/**
 * ICO: mirror `image`'s `best_entry`, which is what actually decides the
 * dimensions the core sees.
 *
 * ```rust
 * best_score = (bits_per_pixel, width * height)   // bits compared first
 * real_dim(n) = if n == 0 { 256 } else { n }
 * ```
 *
 * Not "the first", and not purely "the largest": a 32-bit 256x256 entry beats a
 * 16-bit 256x256 one, and among equal bit depths the bigger icon wins. `image`
 * compares the tuple lexicographically, so bit depth dominates area. This
 * function must reproduce that, not improve it.
 *
 * Every ICO field is a little-endian `WORD`, unlike PNG/JPEG.
 */
function detectIco(view: DataView, bytes: Uint8Array): Size | null {
  if (bytes.length < 6) return null;
  if (view.getUint16(0, true) !== 0 || view.getUint16(2, true) !== 1) return null;
  const count = view.getUint16(4, true);
  if (count === 0) return null;

  let best: Size | null = null;
  let bestScore: [number, number] = [-1, -1];

  for (let k = 0; k < count; k += 1) {
    const entry = 6 + k * 16;
    if (entry + 16 > bytes.length) break;
    const rawWidth = bytes[entry]! === 0 ? 256 : bytes[entry]!;
    const rawHeight = bytes[entry + 1]! === 0 ? 256 : bytes[entry + 1]!;
    const bitsPerPixel = view.getUint16(entry + 6, true);
    const score: [number, number] = [bitsPerPixel, rawWidth * rawHeight];
    if (score[0] > bestScore[0] || (score[0] === bestScore[0] && score[1] > bestScore[1])) {
      bestScore = score;
      best = { width: rawWidth, height: rawHeight };
    }
  }
  return best;
}

/**
 * TIFF: IFD0 of a little- or big-endian file.
 *
 * The core decodes the first page only, so page one's dimensions are the ones
 * that matter. Tags 256 (`ImageWidth`) and 257 (`ImageLength`) may be stored as
 * SHORT or LONG, both handled.
 */
function detectTiff(view: DataView, bytes: Uint8Array): Size | null {
  const order = ascii(bytes, 0, 2);
  const little = order === "II";
  if (!little && order !== "MM") return null;
  const get16 = (o: number): number => view.getUint16(o, little);
  const get32 = (o: number): number => view.getUint32(o, little);

  const ifdOffset = get32(4);
  if (ifdOffset + 2 > bytes.length) return null;
  const count = get16(ifdOffset);

  let width = 0;
  let height = 0;
  for (let k = 0; k < count; k += 1) {
    const entry = ifdOffset + 2 + k * 12;
    if (entry + 12 > bytes.length) break;
    const tag = get16(entry);
    if (tag !== 256 && tag !== 257) continue;
    const type = get16(entry + 2);
    // 3 = SHORT (inline in the first 2 bytes), 4 = LONG (inline in 4 bytes).
    const value = type === 3 ? get16(entry + 8) : get32(entry + 8);
    if (tag === 256) width = value;
    else height = value;
  }
  return sized(width, height);
}

/** QOI: `qoihdr` magic, then big-endian width/height. */
function detectQoi(view: DataView, bytes: Uint8Array): Size | null {
  if (ascii(bytes, 0, 4) !== "qoif") return null;
  return sized(u32be(view, 4), u32be(view, 8));
}

/**
 * Radiance HDR: a text header terminated by a blank line, with
 * `-Y height +X width` on one line.
 *
 * The resolution line can appear anywhere before the blank line, and some
 * encoders emit extra axes (`-Y h +X w +Z d`), so scan for the pair.
 */
function detectHdr(bytes: Uint8Array): Size | null {
  if (bytes[0] !== 0x23 || bytes[1] !== 0x3f) return null;
  const limit = Math.min(bytes.length, 4096);
  let text = "";
  for (let i = 0; i < limit; i += 1) {
    const c = bytes[i]!;
    if (c === 0x00) break;
    text += String.fromCharCode(c);
  }
  // The resolution line lives *after* the header's blank line, so the whole
  // prefix is scanned rather than stopping at that blank line.
  // Match "-Y <h> +X <w>" in either axis order; some encoders add a third axis.
  const yThenX = /-Y\s+(\d+)\s+\+X\s+(\d+)/.exec(text);
  if (yThenX) return sized(Number(yThenX[2]), Number(yThenX[1]));
  const xThenY = /\+X\s+(\d+)\s+-Y\s+(\d+)/.exec(text);
  if (xThenY) return sized(Number(xThenY[1]), Number(xThenY[2]));
  return null;
}
