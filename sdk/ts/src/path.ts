/**
 * Sampling a contour into screen pixels.
 *
 * The path is evaluated once per `scene()`, never per animation frame: with 12
 * face parts at 64 terms, a frame only needs the *cursor* (768 sin/cos pairs),
 * while the path needs thousands of full sums. Recomputing it every frame is
 * the single most common way to make this slow.
 */

import type { Term } from "./types.ts";

/**
 * How many samples a contour gets, given its on-screen circumference.
 *
 * A flat count either wastes work on a tiny contour or shows visible corners on
 * a large one. One sample per 2 device pixels keeps both sane, clamped so a
 * dot still has a closed shape and a big face does not allocate absurdly.
 */
export function sampleCount(circumference: number, density = 1): number {
  const wanted = Math.ceil(circumference * 0.5 * density);
  return Math.max(48, Math.min(8000, wanted));
}

/**
 * Evaluate `z(t) = center + Σ amp · e^(i(2π·freq·t + phase))` at `count`
 * evenly spaced values of `t` in `[0, 1)`.
 *
 * Returns interleaved `[x0, y0, x1, y1, …]` in canonical space.
 */
export function sampleCanonical(
  terms: readonly Term[],
  center: { re: number; im: number },
  count: number,
): Float64Array {
  const out = new Float64Array(count * 2);
  const TAU = Math.PI * 2;

  for (let i = 0; i < count; i += 1) {
    const t = i / count;
    let x = center.re;
    let y = center.im;
    for (const term of terms) {
      const angle = TAU * term.freq * t + term.phase;
      x += term.amp * Math.cos(angle);
      y += term.amp * Math.sin(angle);
    }
    out[i * 2] = x;
    out[i * 2 + 1] = y;
  }
  return out;
}

/** Round a float array to `precision` decimals — purely to keep strings short. */
function round(value: number, precision: number): number {
  const factor = 10 ** precision;
  return Math.round(value * factor) / factor;
}

/**
 * Build an SVG path string (`M … L … Z`) from interleaved screen points.
 *
 * `Z` closes the contour, so callers never need to push a duplicate vertex.
 * Coordinates are rounded because six decimals is ~1e-6 px on any real display
 * and it cuts the string roughly in half.
 */
export function toSvgPath(points: Float64Array, precision = 3): string {
  if (points.length < 4) return "";
  const parts: string[] = [`M ${round(points[0]!, precision)} ${round(points[1]!, precision)}`];
  for (let i = 2; i < points.length; i += 2) {
    parts.push(`L ${round(points[i]!, precision)} ${round(points[i + 1]!, precision)}`);
  }
  parts.push("Z");
  return parts.join(" ");
}

/** Axis-aligned bounds of interleaved points, or a zero rect when empty. */
export function boundsOf(points: Float64Array): {
  x: number;
  y: number;
  width: number;
  height: number;
} {
  if (points.length < 2) return { x: 0, y: 0, width: 0, height: 0 };
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (let i = 0; i < points.length; i += 2) {
    const x = points[i]!;
    const y = points[i + 1]!;
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
  }
  return { x: minX, y: minY, width: maxX - minX, height: maxY - minY };
}

/**
 * Shoelace area of a closed polygon, absolute value.
 *
 * Used for `areaPx` so a caller can drop specks without knowing the labels.
 */
export function polygonArea(points: Float64Array): number {
  if (points.length < 6) return 0;
  let sum = 0;
  const n = points.length / 2;
  for (let i = 0; i < n; i += 1) {
    const j = (i + 1) % n;
    sum += points[i * 2]! * points[j * 2 + 1]! - points[j * 2]! * points[i * 2 + 1]!;
  }
  return Math.abs(sum) / 2;
}
