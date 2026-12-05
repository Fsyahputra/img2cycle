/**
 * The wire format, exactly as the Lambda emits it (version 2).
 *
 * These types describe what crosses the network, not what the caller should
 * touch: `Complex` is `{ re, im }`, frequencies are integers, and placement is
 * still in image-normalised space. `scene()` turns these into screen pixels.
 *
 * See `crates/img2cycle-core/src/model.rs` for the Rust originals.
 */

/** A complex number as serialised by `img2cycle-core`. */
export interface Complex {
  re: number;
  im: number;
}

/** One rotating vector of the chain. */
export interface Term {
  /** Integer angular frequency; negative spins the other way. */
  freq: number;
  /** Radius of this circle. */
  amp: number;
  /** Start angle at `t = 0`, radians. */
  phase: number;
}

/**
 * Where a contour sits in the image, in normalised image space.
 *
 * - `scale` is the canonical unit circle as a fraction of `min(width, height)`.
 * - `offset` is the centroid in `0..1` image coordinates, **divided per axis**
 *   (`offset.re * width`, `offset.im * height`), y growing downwards.
 */
export interface Transform {
  scale: number;
  offset: Complex;
}

/** A single closed contour as a chain of rotating circles. */
export interface Epicycle {
  /** `"eyes#0"`, `"nose"`, … `null` in single-object mode. */
  label?: string | null;
  transform: Transform;
  /** DC component; ~`{0,0}` because each contour is centred on its centroid. */
  center: Complex;
  /** Sorted by `amp` descending. Contains every term unless `top` truncated it. */
  terms: Term[];
  closed: boolean;
  point_count: number;
  path_length: number;
  reconstruction_error: number;
  /** Fraction of the image covered, `0..1`. */
  area: number;
}

/** Optional stage timings; absent when the core had no clock. */
export interface Stats {
  decode_ms?: number;
  segment_ms?: number;
  contour_ms?: number;
  fft_ms?: number;
  total_ms?: number;
}

/** The whole reply. */
export interface EpicycleSet {
  version: number;
  epicycles: Epicycle[];
  stats?: Stats | null;
}

/** Segmentation strategy, matching the handler's `Mode` enum. */
export type Mode = "otsu" | "segment" | "face";

/** Everything the Lambda accepts besides the image itself. */
export interface RequestOptions {
  /** Defaults to `"otsu"` on the server. */
  mode?: Mode;
  /** Keep only the K largest terms per part. Full output is ~830 KiB. */
  top?: number;
  /** Explicit Otsu threshold (0-255). Ignored by `segment` and `face`. */
  threshold?: number;
  /** FFT sample count, rounded up to a power of two, clamped to 16..=65536. */
  points?: number;
  /** Douglas–Peucker tolerance as a fraction of the bounding-box diagonal. */
  eps?: number;
  /** Face mode: keep only eyes, brows, nose, mouth, lips, face, hair. */
  partsMain?: boolean;
}

/** The request body the Lambda expects. */
export interface RequestPayload extends RequestOptions {
  image_base64: string;
}

/** A `{ width, height }` pair in pixels. */
export interface Size {
  width: number;
  height: number;
}
