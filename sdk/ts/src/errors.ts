/**
 * Error taxonomy.
 *
 * The Lambda handler maps its own failures onto a small set of `errorType`
 * strings with meaningful HTTP statuses, so a client can decide whether to
 * retry without parsing prose. These classes mirror that taxonomy one-to-one.
 *
 * Nothing here is thrown for a 4xx other than 429: repeating a malformed
 * request only burns the account's credits.
 */

/** Base class for everything this SDK throws on purpose. */
export class Img2CycleError extends Error {
  /** HTTP status, when the failure came from a response. */
  readonly status: number | undefined;
  /** Lambda's `errorType`, when the body carried one. */
  readonly errorType: string | undefined;

  constructor(
    message: string,
    options: { status?: number; errorType?: string; cause?: unknown } = {},
  ) {
    super(message, options.cause === undefined ? undefined : { cause: options.cause });
    this.name = new.target.name;
    this.status = options.status;
    this.errorType = options.errorType;
  }
}

/** The request or the image was malformed. Never retried (400). */
export class InvalidInputError extends Img2CycleError {}

/** The shared secret was missing or wrong. Never retried (401). */
export class UnauthorizedError extends Img2CycleError {}

/** Segmentation found no foreground object (422). */
export class NoForegroundError extends Img2CycleError {}

/** A model was missing or failed to load. Retryable (503). */
export class ServiceUnavailableError extends Img2CycleError {}

/** The pipeline itself failed. Retryable (500). */
export class PipelineError extends Img2CycleError {}

/** Throttled. Retryable (429). */
export class RateLimitedError extends Img2CycleError {}

/**
 * The network failed, the reply was not JSON, or the reply was JSON from
 * something in front of the handler (Function URL / API Gateway) rather than
 * from the handler itself.
 */
export class TransportError extends Img2CycleError {}

/**
 * The image is larger than the Lambda buffered-response path can carry.
 *
 * Base64 inflates by ~4/3 and the response is capped at 6 MB, so the practical
 * ceiling is about 4.4 MB. Checked before any bytes leave the process.
 */
export class ImageTooLargeError extends Img2CycleError {}

/**
 * The pixel dimensions could not be read from the image header.
 *
 * Placement needs the source image size: `offset` is normalised per axis and
 * `scale` is relative to the shorter side. Pass `imageSize` explicitly when the
 * bytes are something the sniffer does not recognise.
 */
export class ImageSizeUnknownError extends Img2CycleError {}

/** Configuration was missing or contradictory. Thrown before any request. */
export class ConfigError extends Img2CycleError {}

/** Map a handler `errorType` onto the matching class. */
export function fromResponse(
  status: number,
  errorType: string | undefined,
  message: string,
): Img2CycleError {
  const opts = { status, errorType };
  switch (errorType) {
    case "InvalidInput":
      return new InvalidInputError(message, opts);
    case "Unauthorized":
      return new UnauthorizedError(message, opts);
    case "NoForeground":
      return new NoForegroundError(message, opts);
    case "ModelUnavailable":
      return new ServiceUnavailableError(message, opts);
    case "PipelineError":
      return new PipelineError(message, opts);
    default:
      break;
  }
  // No errorType: decide from the status. 4xx is the caller's fault, 429 and
  // 5xx are worth retrying.
  if (status === 401 || status === 403) return new UnauthorizedError(message, opts);
  if (status === 429) return new RateLimitedError(message, opts);
  if (status >= 400 && status < 500) return new InvalidInputError(message, opts);
  if (status >= 500) return new ServiceUnavailableError(message, opts);
  return new PipelineError(message, opts);
}

/** True when retrying the identical request could plausibly succeed. */
export function isRetryable(err: unknown): boolean {
  return (
    err instanceof TransportError ||
    err instanceof ServiceUnavailableError ||
    err instanceof PipelineError ||
    err instanceof RateLimitedError
  );
}
