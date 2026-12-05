/**
 * From the wire format to screen pixels.
 *
 * This is the module the caller actually wants: after `buildScene`, nothing in
 * the result mentions `freq`, `amp`, `phase`, `transform`, or `offset`. Every
 * number is a pixel (times `pixelRatio`) in the caller's viewport.
 *
 * The contract being inverted lives in `crates/img2cycle-core/src/line.rs`:
 *
 * ```text
 * scale     = radius_px     / min(imageW, imageH)
 * offset.re = centroid_x_px / imageW
 * offset.im = centroid_y_px / imageH
 * ```
 *
 * i.e. `offset` is per-axis, and `scale` is relative to the shorter side only.
 * Getting this wrong does not throw — it silently shifts every part a few per
 * cent and squashes circles into ellipses, which is why `scene.test.ts` checks
 * it against the longhand formula.
 */

import type { Epicycle, EpicycleSet, Size, Term } from "./types.ts";
import type { Align, FillMode } from "./fit.ts";
import { computeBox, makeProjection, type Box } from "./fit.ts";
import {
  boundsOf,
  polygonArea,
  sampleCanonical,
  sampleCount,
  toSvgPath,
} from "./path.ts";

/** A point in output pixels. */
export interface Vec2 {
  x: number;
  y: number;
}

/** An axis-aligned rectangle in output pixels. */
export interface Rect {
  x: number;
  y: number;
  width: number;
  height: number;
}

/** One drawable contour, already placed. */
export interface Sprite {
  readonly label: string | null;
  /** `"M x y L x y … Z"` — ready for `Path2D`, `<path d>`, or canvas. */
  readonly svgPath: string;
  /** `[x0, y0, x1, y1, …]`, closed implicitly. */
  readonly path: Float32Array;
  readonly bounds: Rect;
  readonly centroid: Vec2;
  /** Polygon area in device pixels², for dropping specks. */
  readonly areaPx: number;
  /** Fraction of the source image the contour covers, `0..1`. */
  readonly areaFraction: number;
  readonly ringCount: number;
}

/** One rotating circle in a frame, in output pixels. */
export interface Ring {
  readonly x: number;
  readonly y: number;
  readonly r: number;
}

/** The pen position and the chain of circles feeding it, at one phase. */
export interface PartFrame {
  readonly pen: Vec2;
  /** Largest circle first, matching the core's term order. */
  readonly rings: readonly Ring[];
}

/** One animation step. */
export interface Frame {
  readonly t: number;
  readonly parts: readonly PartFrame[];
}

/** The whole placed drawing. */
export interface Scene {
  readonly viewport: Size;
  readonly image: Size;
  /** The rectangle the source image occupies inside the viewport. */
  readonly box: Box;
  /** Sorted by `areaFraction` descending, like the server's order. */
  readonly parts: readonly Sprite[];
  /** Pen and circles at phase `t`; `t` is normalised time, not seconds. */
  frame(t: number): Frame;
  /** Polyline of the pen over `[0, t)`, in device pixels. */
  trail(t: number, options?: { steps?: number }): Float32Array;
  /** Union of every part's bounds. */
  bounds(): Rect;
}

/** Options for {@link buildScene}. */
export interface SceneOptions {
  viewport: Size;
  image: Size;
  /** Viewport mapping. Defaults: `contain`, centred, no margin. */
  fill?: FillMode;
  margin?: number;
  align?: Align;
  /** Default `false`. Set `true` for y-up renderers (WebGL, three.js). */
  flipY?: boolean;
  zoom?: number;
  pan?: Vec2;
  pixelRatio?: number;
  /** Points per 2 device pixels. Higher = smoother, more memory. */
  pathDensity?: number;
  /** `false` skips path precomputation: `svgPath`/`path` come back empty. */
  paths?: boolean;
  /**
   * Keep only the K largest terms per part, client-side.
   *
   * The server has the same option (`top`), but truncating here lets one reply
   * drive several levels of detail without another round trip.
   */
  terms?: number;
}

const TAU = Math.PI * 2;

/**
 * Place every epicycle from a server reply into the given viewport.
 *
 * `t` is shared across all parts, so a single clock animates the entire drawing
 * in sync — that property comes from the core's contract, not from this code.
 */
export function buildScene(reply: EpicycleSet, options: SceneOptions): Scene {
  const { viewport, image } = options;
  if (!(viewport.width > 0) || !(viewport.height > 0)) {
    throw new Error(`viewport must be positive, got ${viewport.width}x${viewport.height}`);
  }
  if (!(image.width > 0) || !(image.height > 0)) {
    throw new Error(`image must be positive, got ${image.width}x${image.height}`);
  }

  // Truncating here is the same contract as `--top`: terms arrive sorted by
  // amplitude, so slicing keeps the biggest circles.
  const epicycles =
    options.terms === undefined
      ? reply.epicycles
      : reply.epicycles.map((e) => ({ ...e, terms: e.terms.slice(0, Math.max(0, options.terms!)) }));

  const wantPaths = options.paths !== false;
  const box = computeBox(viewport, image, options);
  const parts: Sprite[] = [];

  for (const epicycle of epicycles) {
    const projection = makeProjection(viewport, image, epicycle.transform, options);
    const count = wantPaths ? sampleCount(estimateCircumference(epicycle, projection.radiusScale())) : 0;

    const canonical = wantPaths
      ? sampleCanonical(epicycle.terms, epicycle.center, count)
      : new Float64Array(0);

    const screen = new Float64Array(canonical.length);
    for (let i = 0; i < canonical.length; i += 2) {
      screen[i] = projection.projectX(canonical[i]!);
      screen[i + 1] = projection.projectY(canonical[i + 1]!);
    }

    const centroidScreen = {
      x: projection.projectX(epicycle.center.re),
      y: projection.projectY(epicycle.center.im),
    };

    parts.push({
      label: epicycle.label ?? null,
      svgPath: wantPaths ? toSvgPath(screen) : "",
      path: Float32Array.from(screen),
      bounds: boundsOf(screen),
      centroid: centroidScreen,
      areaPx: polygonArea(screen),
      areaFraction: epicycle.area,
      ringCount: epicycle.terms.length,
    });
  }

  const byArea = [...parts].sort((a, b) => b.areaFraction - a.areaFraction);

  return {
    viewport,
    image,
    box,
    parts: byArea,
    frame(t: number): Frame {
      return buildFrame(epicycles, viewport, image, options, t);
    },
    trail(t: number, trailOptions?: { steps?: number }): Float32Array {
      return buildTrail(epicycles, viewport, image, options, t, trailOptions?.steps);
    },
    bounds(): Rect {
      return unionBounds(parts);
    },
  };
}

function estimateCircumference(epicycle: Epicycle, radiusScale: number): number {
  // `path_length` is in canonical units, where the unit circle is 2π.
  // Multiplying by the pixel radius of the unit circle gives pixels.
  const canonicalLength = epicycle.path_length > 0 ? epicycle.path_length : TAU;
  return canonicalLength * radiusScale;
}

/** The pen and the chain of circles at phase `t`, in device pixels. */
function buildFrame(
  epicycles: readonly Epicycle[],
  viewport: Size,
  image: Size,
  options: SceneOptions,
  t: number,
): Frame {
  const parts: PartFrame[] = epicycles.map((epicycle) => {
    const projection = makeProjection(viewport, image, epicycle.transform, options);
    const radiusScale = projection.radiusScale();

    // Walk the chain: each circle is drawn centred on the running cursor, then
    // the cursor moves by that circle's contribution.
    let re = epicycle.center.re;
    let im = epicycle.center.im;
    const rings: Ring[] = [];

    for (const term of epicycle.terms as Term[]) {
      rings.push({
        x: projection.projectX(re),
        y: projection.projectY(im),
        r: term.amp * radiusScale,
      });
      const angle = TAU * term.freq * t + term.phase;
      re += term.amp * Math.cos(angle);
      im += term.amp * Math.sin(angle);
    }

    return {
      pen: { x: projection.projectX(re), y: projection.projectY(im) },
      rings,
    };
  });

  return { t, parts };
}

/**
 * The pen's polyline over `[0, t)`, across every part.
 *
 * Steps are distributed by each part's path length so a long contour is not
 * under-sampled next to a short one.
 */
function buildTrail(
  epicycles: readonly Epicycle[],
  viewport: Size,
  image: Size,
  options: SceneOptions,
  t: number,
  steps?: number,
): Float32Array {
  const total = Math.max(2, steps ?? 240);
  const lengths = epicycles.map((e) => (e.path_length > 0 ? e.path_length : TAU));
  const sum = lengths.reduce((a, b) => a + b, 0) || 1;

  const out: number[] = [];
  epicycles.forEach((epicycle, index) => {
    const projection = makeProjection(viewport, image, epicycle.transform, options);
    const count = Math.max(2, Math.round((lengths[index]! / sum) * total));
    for (let k = 0; k < count; k += 1) {
      const tau = (k / count) * t;
      let re = epicycle.center.re;
      let im = epicycle.center.im;
      for (const term of epicycle.terms) {
        const angle = TAU * term.freq * tau + term.phase;
        re += term.amp * Math.cos(angle);
        im += term.amp * Math.sin(angle);
      }
      out.push(projection.projectX(re), projection.projectY(im));
    }
  });
  return Float32Array.from(out);
}

function unionBounds(parts: readonly Sprite[]): Rect {
  if (parts.length === 0) return { x: 0, y: 0, width: 0, height: 0 };
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (const part of parts) {
    minX = Math.min(minX, part.bounds.x);
    minY = Math.min(minY, part.bounds.y);
    maxX = Math.max(maxX, part.bounds.x + part.bounds.width);
    maxY = Math.max(maxY, part.bounds.y + part.bounds.height);
  }
  return { x: minX, y: minY, width: maxX - minX, height: maxY - minY };
}
