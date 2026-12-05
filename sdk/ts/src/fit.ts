/**
 * Viewport fitting: image-normalised space → screen pixels.
 *
 * The mapping is forced by how the core normalised the contour:
 *
 * ```text
 * scale     = radius_px     / min(imageW, imageH)
 * offset.re = centroid_x_px / imageW
 * offset.im = centroid_y_px / imageH
 * ```
 *
 * Three different divisors. A canonical point `(re, im)` sits at
 * `radius_px * (re, im)` from the centroid, so its image-normalised position is
 *
 * ```text
 * nx = offset.re + re * scale * min(imageW, imageH) / imageW
 * ny = offset.im + im * scale * min(imageW, imageH) / imageH
 * ```
 *
 * The aspect correction `min(W,H)/W` is not optional: without it a circle in
 * canonical space becomes an ellipse on screen whenever the image is not
 * square. Then the image box maps to the viewport:
 *
 * ```text
 * x = box.x + nx * box.width
 * y = box.y + ny * box.height
 * ```
 *
 * `box` is where the image lands inside the viewport. For `contain` and `cover`
 * the box keeps the image's aspect ratio, so the two axes share one scale — a
 * circle stays a circle. For `stretch` the box fills the viewport and the axes
 * diverge, which turns every circle into an ellipse; it is offered because
 * sometimes that is what a caller wants, and the deformation is predictable.
 */

import type { Size } from "./types.ts";

/** How the image is mapped into the viewport. */
export type FillMode = "contain" | "cover" | "stretch";

/** Where the image box sits when it does not fill the viewport. */
export type Align =
  | "center"
  | "top-left"
  | "top"
  | "top-right"
  | "left"
  | "right"
  | "bottom-left"
  | "bottom"
  | "bottom-right";

/** The rectangle (in output pixels) that the source image occupies. */
export interface Box {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface FitOptions {
  fill?: FillMode;
  /** Fraction of the viewport's shorter side to keep clear, per edge. */
  margin?: number;
  align?: Align;
  /** Uniform zoom about the viewport centre. */
  zoom?: number;
  pan?: { x: number; y: number };
}

/** Compute the image box for a viewport, before zoom and pan. */
export function computeBox(
  viewport: Size,
  image: Size,
  options: FitOptions = {},
): Box {
  const fill = options.fill ?? "contain";
  const margin = options.margin ?? 0;
  const align = options.align ?? "center";

  const shorter = Math.min(viewport.width, viewport.height);
  const inset = Math.max(0, margin) * shorter;
  const availW = Math.max(1, viewport.width - 2 * inset);
  const availH = Math.max(1, viewport.height - 2 * inset);

  let width: number;
  let height: number;

  if (fill === "stretch") {
    width = availW;
    height = availH;
  } else {
    const scale =
      fill === "cover"
        ? Math.max(availW / image.width, availH / image.height)
        : Math.min(availW / image.width, availH / image.height);
    width = image.width * scale;
    height = image.height * scale;
  }

  const [ax, ay] = alignFractions(align);
  const leftoverX = viewport.width - width;
  const leftoverY = viewport.height - height;

  return {
    x: inset + ax * Math.max(0, leftoverX),
    y: inset + ay * Math.max(0, leftoverY),
    width,
    height,
  };
}

function alignFractions(align: Align): [number, number] {
  switch (align) {
    case "top-left":
      return [0, 0];
    case "top":
      return [0.5, 0];
    case "top-right":
      return [1, 0];
    case "left":
      return [0, 0.5];
    case "right":
      return [1, 0.5];
    case "bottom-left":
      return [0, 1];
    case "bottom":
      return [0.5, 1];
    case "bottom-right":
      return [1, 1];
    case "center":
    default:
      return [0.5, 0.5];
  }
}

/**
 * The complete image-space → screen-space transform.
 *
 * Kept as a small closure so every point goes through one code path; the tests
 * compare this against the core's formula written out longhand.
 */
export interface Projection {
  readonly box: Box;
  readonly viewport: Size;
  /** Device pixels per CSS pixel. */
  readonly pixelRatio: number;
  projectX(re: number): number;
  projectY(im: number): number;
  /** Uniform scale for radii, in device pixels per canonical unit. */
  radiusScale(): number;
}

export function makeProjection(
  viewport: Size,
  image: Size,
  transform: { scale: number; offset: { re: number; im: number } },
  options: FitOptions & { pixelRatio?: number; flipY?: boolean } = {},
): Projection {
  const box = computeBox(viewport, image, options);
  const pixelRatio = options.pixelRatio ?? 1;
  const zoom = options.zoom ?? 1;
  const panX = options.pan?.x ?? 0;
  const panY = options.pan?.y ?? 0;
  const flip = options.flipY ? -1 : 1;

  const cx = viewport.width / 2;
  const cy = viewport.height / 2;

  // `scale` is relative to the *shorter* side, but `offset` is per axis. These
  // factors reconcile the two so a canonical circle stays a circle.
  const shorter = Math.min(image.width, image.height);
  const normX = transform.scale * (shorter / image.width);
  const normY = transform.scale * (shorter / image.height);

  const projectX = (re: number): number => {
    const imageX = box.x + (re * normX + transform.offset.re) * box.width;
    const zoomed = cx + (imageX - cx) * zoom + panX;
    return zoomed * pixelRatio;
  };

  const projectY = (im: number): number => {
    const imageY = box.y + (im * normY + transform.offset.im) * box.height;
    const zoomed = cy + (imageY - cy) * zoom + panY;
    // `flipY` mirrors the whole scene about the viewport centre, for renderers
    // whose y axis points up. Mirroring only the shape would leave the layout
    // in the original orientation, which is not what a y-up caller wants.
    const oriented = cy + (zoomed - cy) * flip;
    return oriented * pixelRatio;
  };

  return {
    box,
    viewport,
    pixelRatio,
    projectX,
    projectY,
    // One canonical unit is `scale * min(W,H)` source pixels; a source pixel is
    // `box.width / image.width` screen pixels horizontally. Using `box.width`
    // (not `min(box.width, box.height)`) keeps this consistent with the aspect
    // correction above; the two agree whenever the aspect ratio is preserved.
    radiusScale: () => normX * box.width * zoom * pixelRatio,
  };
}
