/**
 * Base64 encoding without `btoa`/`Buffer`.
 *
 * `Buffer` is Node-only, `btoa` needs a binary string (which doubles memory for
 * a multi-megabyte image and throws above a few hundred kB in some engines).
 * This builds the alphabet once and encodes in chunks so a 4 MB image does not
 * produce a 4 MB string of individual characters to concatenate.
 */

const ALPHABET =
  "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

const LOOKUP = new Uint8Array(256);
for (let i = 0; i < ALPHABET.length; i += 1) {
  LOOKUP[ALPHABET.charCodeAt(i)] = i;
}

/** Encode bytes as standard base64 with `=` padding. */
export function base64Encode(bytes: Uint8Array): string {
  const parts: string[] = [];
  const chunk = 3 * 4096; // multiple of 3, so no chunk boundary produces padding
  for (let start = 0; start < bytes.length; start += chunk) {
    parts.push(encodeChunk(bytes, start, Math.min(start + chunk, bytes.length)));
  }
  return parts.join("");
}

function encodeChunk(bytes: Uint8Array, start: number, end: number): string {
  const out: string[] = [];
  let i = start;
  for (; i + 2 < end; i += 3) {
    const n = (bytes[i]! << 16) | (bytes[i + 1]! << 8) | bytes[i + 2]!;
    out.push(
      ALPHABET[(n >> 18) & 63]! +
        ALPHABET[(n >> 12) & 63]! +
        ALPHABET[(n >> 6) & 63]! +
        ALPHABET[n & 63]!,
    );
  }
  const remaining = end - i;
  if (remaining === 1) {
    const n = bytes[i]! << 16;
    out.push(ALPHABET[(n >> 18) & 63]! + ALPHABET[(n >> 12) & 63]! + "==");
  } else if (remaining === 2) {
    const n = (bytes[i]! << 16) | (bytes[i + 1]! << 8);
    out.push(
      ALPHABET[(n >> 18) & 63]! +
        ALPHABET[(n >> 12) & 63]! +
        ALPHABET[(n >> 6) & 63]! +
        "=",
    );
  }
  return out.join("");
}

/**
 * Decode standard base64, ignoring whitespace and a `data:` URL prefix.
 *
 * Only used for `--refresh-fixtures` and for accepting a data URL from a
 * caller, so a straightforward loop is enough.
 */
export function base64Decode(text: string): Uint8Array {
  let body = text.trim();
  const comma = body.indexOf(",");
  if (body.startsWith("data:") && comma >= 0) body = body.slice(comma + 1);

  const clean: number[] = [];
  for (let i = 0; i < body.length; i += 1) {
    const code = body.charCodeAt(i);
    if (code === 0x3d) break; // '=' — padding ends the data
    if (code === 0x20 || code === 0x0a || code === 0x0d || code === 0x09) continue;
    const value = LOOKUP[code];
    if (value === undefined || (value === 0 && code !== 0x41)) {
      throw new Error(`invalid base64 character ${JSON.stringify(body[i])} at ${i}`);
    }
    clean.push(value);
  }

  const byteLength = Math.floor((clean.length * 6) / 8);
  const out = new Uint8Array(byteLength);
  let bitBuffer = 0;
  let bitCount = 0;
  let o = 0;
  for (const value of clean) {
    bitBuffer = (bitBuffer << 6) | value;
    bitCount += 6;
    if (bitCount >= 8) {
      bitCount -= 8;
      out[o] = (bitBuffer >> bitCount) & 0xff;
      o += 1;
    }
  }
  return out;
}
