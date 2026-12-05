/**
 * img2cycle SDK — image in, screen-space epicycle coordinates out.
 *
 * ```ts
 * import { Img2Cycle } from "img2cycle-sdk";
 *
 * const client = new Img2Cycle({ url, token });
 * const scene = await client.scene(bytes, {
 *   viewport: { width: 800, height: 600 },
 *   mode: "face",
 * });
 *
 * for (const part of scene.parts) ctx.fill(new Path2D(part.svgPath));
 * ```
 *
 * After `scene()` the caller only ever sees pixels: no `freq`, `amp`, `phase`,
 * `transform`, or `offset`. Styling is the caller's business; placement is not.
 */

export { Img2Cycle, MAX_IMAGE_BYTES, normalizeUrl } from "./client.ts";
export type {
  ClientOptions,
  SceneRequestOptions,
} from "./client.ts";

export { buildScene } from "./scene.ts";
export type {
  Frame,
  PartFrame,
  Rect,
  Ring,
  Scene,
  SceneOptions,
  Sprite,
  Vec2,
} from "./scene.ts";

export {
  computeBox,
  makeProjection,
} from "./fit.ts";
export type { Align, Box, FillMode, FitOptions, Projection } from "./fit.ts";
export type { LoadDotEnvOptions } from "./env.ts";

export {
  boundsOf,
  polygonArea,
  sampleCanonical,
  sampleCount,
  toSvgPath,
} from "./path.ts";

export {
  detectImageSize,
  mimeTypeOf,
} from "./image.ts";

export { base64Decode, base64Encode } from "./base64.ts";

export {
  ConfigError,
  ImageSizeUnknownError,
  ImageTooLargeError,
  Img2CycleError,
  InvalidInputError,
  NoForegroundError,
  PipelineError,
  RateLimitedError,
  ServiceUnavailableError,
  TransportError,
  UnauthorizedError,
  isRetryable,
} from "./errors.ts";

export type {
  Complex,
  Epicycle,
  EpicycleSet,
  Mode,
  RequestOptions,
  RequestPayload,
  Size,
  Stats,
  Term,
  Transform,
} from "./types.ts";
