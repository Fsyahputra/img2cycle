/**
 * The HTTP client.
 *
 * Talks to a Lambda Function URL only. No AWS SDK, no SigV4: the deployment is
 * public behind a shared secret header, which is a filter against casual
 * discovery, not authentication. Whoever holds both the URL and the token can
 * spend the account's credits.
 *
 * Two behaviours are deliberate rather than incidental:
 *
 * - **A size gate before sending.** Base64 inflates by ~4/3 and the buffered
 *   response is capped at 6 MB, so anything above ~4.4 MB is rejected locally.
 *   Failing in microseconds beats a 502 after four seconds.
 * - **Retries only where they can help.** 4xx is never retried; repeating a
 *   malformed request just bills the account twice.
 */

import { base64Encode } from "./base64.ts";
import {
  ConfigError,
  ImageSizeUnknownError,
  ImageTooLargeError,
  InvalidInputError,
  TransportError,
  fromResponse,
  isRetryable,
} from "./errors.ts";
import { detectImageSize } from "./image.ts";
import { buildScene, type Scene, type SceneOptions } from "./scene.ts";
import type {
  EpicycleSet,
  RequestOptions,
  RequestPayload,
  Size,
} from "./types.ts";

/** Base64 inflates by 4/3; keep the encoded body under Lambda's 6 MB reply cap. */
export const MAX_IMAGE_BYTES = Math.floor((6 * 1024 * 1024 * 3) / 4) - 64 * 1024;

const TOKEN_HEADER = "x-img2cycle-token";

export interface ClientOptions {
  /** Function URL. Falls back to `IMG2CYCLE_URL`. */
  url?: string;
  /** Shared secret. Falls back to `IMG2CYCLE_TOKEN`. */
  token?: string;
  /** Per-attempt timeout. `face` is ~4 s cold, so 60 s is generous. */
  timeoutMs?: number;
  /** Extra attempts after a retryable failure. Default 1. */
  maxRetries?: number;
  /** Test seam; defaults to the global `fetch`. */
  fetch?: typeof fetch;
}

/** Everything a `scene()` call accepts on top of {@link SceneOptions}. */
export interface SceneRequestOptions extends Omit<SceneOptions, "image">, RequestOptions {
  /** Bypass the header sniffer when the caller already knows the size. */
  imageSize?: Size;
}

/** The main entry point. */
export class Img2Cycle {
  readonly url: string;
  readonly #token: string;
  readonly #timeoutMs: number;
  readonly #maxRetries: number;
  readonly #fetch: typeof fetch;

  constructor(options: ClientOptions = {}) {
    const url = options.url ?? envValue("IMG2CYCLE_URL");
    const token = options.token ?? envValue("IMG2CYCLE_TOKEN");

    if (!url) {
      throw new ConfigError("missing Function URL: pass { url } or set IMG2CYCLE_URL");
    }
    if (token === undefined || token === null) {
      throw new ConfigError("missing token: pass { token } or set IMG2CYCLE_TOKEN");
    }
    if (token === "") {
      throw new ConfigError(
        "the token is empty; the Lambda requires a non-empty x-img2cycle-token and would reply 401",
      );
    }

    this.url = normalizeUrl(url);
    this.#token = token;
    this.#timeoutMs = options.timeoutMs ?? 60_000;
    this.#maxRetries = Math.max(0, options.maxRetries ?? 1);
    this.#fetch = options.fetch ?? globalThis.fetch.bind(globalThis);
    if (typeof this.#fetch !== "function") {
      throw new ConfigError(
        "no fetch available: use Node 18+ or a browser, or pass { fetch }",
      );
    }
  }

  /** Never leak the secret through accidental logging. */
  toString(): string {
    return `Img2Cycle(url=${this.url}, token=***)`;
  }

  #toJSON(): { url: string; token: string } {
    return { url: this.url, token: "***" };
  }

  /** Raw, typed reply: still in canonical space. */
  async analyze(image: Uint8Array, options: RequestOptions = {}): Promise<EpicycleSet> {
    return this.#invoke(image, options);
  }

  /**
   * The API most callers want: image in, screen-space coordinates out.
   *
   * The image's pixel size is sniffed from its header, because placement depends
   * on it and the server does not send it. Pass `imageSize` to override.
   */
  async scene(
    image: Uint8Array,
    options: SceneRequestOptions,
  ): Promise<Scene> {
    const imageSize = options.imageSize ?? requireImageSize(image);
    const reply = await this.#invoke(image, options);
    return buildScene(reply, { ...options, image: imageSize });
  }

  /** Convenience: make a request and return the thing that is useful. */
  async #invoke(image: Uint8Array, options: RequestOptions): Promise<EpicycleSet> {
    if (image.length === 0) {
      throw new InvalidInputError("the image is empty", { errorType: "InvalidInput" });
    }
    if (image.length > MAX_IMAGE_BYTES) {
      const mib = (image.length / 1024 / 1024).toFixed(2);
      throw new ImageTooLargeError(
        `image is ${mib} MiB, over the ${(MAX_IMAGE_BYTES / 1024 / 1024).toFixed(1)} MiB limit`,
        { errorType: "ImageTooLarge" },
      );
    }

    const payload: RequestPayload = {
      image_base64: base64Encode(image),
      ...cleanOptions(options),
    };

    let lastError: unknown;
    for (let attempt = 0; attempt <= this.#maxRetries; attempt += 1) {
      if (attempt > 0) await sleep(400 * attempt);
      try {
        return await this.#send(payload);
      } catch (err) {
        lastError = err;
        if (!isRetryable(err) || attempt === this.#maxRetries) throw err;
      }
    }
    throw lastError;
  }

  async #send(payload: RequestPayload): Promise<EpicycleSet> {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), this.#timeoutMs);

    let response: Response;
    try {
      response = await this.#fetch(this.url, {
        method: "POST",
        headers: {
          "content-type": "application/json",
          [TOKEN_HEADER]: this.#token,
        },
        body: JSON.stringify(payload),
        signal: controller.signal,
      });
    } catch (err) {
      const name = (err as { name?: string })?.name;
      const message =
        name === "AbortError"
          ? `request timed out after ${this.#timeoutMs} ms`
          : `network error: ${(err as Error)?.message ?? err}`;
      throw new TransportError(message, { cause: err });
    } finally {
      clearTimeout(timer);
    }

    const text = await response.text();
    const parsed = tryJson(text);

    if (!response.ok) {
      if (parsed === undefined) {
        // Non-JSON on a failure status means something in front of the handler
        // answered (a Function URL 502, a proxy). That is transport, not a
        // handler verdict, so it must stay retryable and must not be reported
        // as an `InvalidInput`.
        throw new TransportError(
          `HTTP ${response.status} with a non-JSON body: ${text.slice(0, 200)}`,
          { status: response.status },
        );
      }
      // A Function URL that is missing its resource policy answers 403 with an
      // AWS JSON body that has no errorType. fromResponse maps that to
      // Unauthorized, which is close enough to be actionable.
      const errorType = typeof parsed.errorType === "string" ? parsed.errorType : undefined;
      const message =
        typeof parsed?.errorMessage === "string"
          ? parsed.errorMessage
          : text.slice(0, 300) || `HTTP ${response.status}`;
      throw fromResponse(response.status, errorType, message);
    }

    if (parsed === undefined) {
      throw new TransportError(
        `reply was not JSON (HTTP ${response.status}): ${text.slice(0, 200)}`,
        { status: response.status },
      );
    }
    if (parsed?.errorType) {
      // A 200 with an error object should not happen over a Function URL, but
      // do not silently hand the caller a malformed set if it does.
      throw fromResponse(
        response.status,
        String(parsed.errorType),
        String(parsed.errorMessage ?? "unknown error"),
      );
    }
    const maybeSet = parsed as unknown as Partial<EpicycleSet>;
    if (!Array.isArray(maybeSet.epicycles)) {
      throw new TransportError(
        `reply is not an EpicycleSet: ${text.slice(0, 200)}`,
        { status: response.status },
      );
    }
    return maybeSet as EpicycleSet;
  }
}

function tryJson(text: string): Record<string, unknown> | undefined {
  try {
    const value = JSON.parse(text);
    return typeof value === "object" && value !== null
      ? (value as Record<string, unknown>)
      : undefined;
  } catch {
    return undefined;
  }
}

/** Drop `undefined` so the payload stays small and predictable. */
function cleanOptions(options: RequestOptions): RequestOptions {
  const out: RequestOptions = {};
  if (options.mode !== undefined) out.mode = options.mode;
  if (options.top !== undefined) out.top = options.top;
  if (options.threshold !== undefined) out.threshold = options.threshold;
  if (options.points !== undefined) out.points = options.points;
  if (options.eps !== undefined) out.eps = options.eps;
  if (options.partsMain !== undefined) out.partsMain = options.partsMain;
  return out;
}

function requireImageSize(image: Uint8Array): Size {
  const size = detectImageSize(image);
  if (!size) {
    throw new ImageSizeUnknownError(
      "cannot read the image dimensions from this format's header; " +
        "pass { imageSize: { width, height } } explicitly",
      { errorType: "ImageSizeUnknown" },
    );
  }
  return size;
}

/** `https://host/path` → exactly one trailing slash. */
export function normalizeUrl(url: string): string {
  const trimmed = url.trim();
  if (!/^https?:\/\//i.test(trimmed)) {
    throw new ConfigError(
      `Function URL must start with http:// or https://, got ${JSON.stringify(trimmed)}`,
    );
  }
  return `${trimmed.replace(/\/+$/, "")}/`;
}

/**
 * `process.env` lookup that stays safe in a browser, where `process` does not
 * exist. Undefined means "not set", which the constructor distinguishes from
 * the empty string.
 */
function envValue(name: string): string | undefined {
  const proc = (globalThis as { process?: { env?: Record<string, string | undefined> } })
    .process;
  const value = proc?.env?.[name];
  return typeof value === "string" ? value : undefined;
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}
