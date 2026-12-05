/**
 * Node entry point. Everything in `./index.ts` is also re-exported here, plus
 * the two helpers that need `node:fs`.
 *
 * Kept in a separate module so a browser bundler never has to resolve
 * `node:fs` when importing the package root.
 */

export * from "./index.ts";

import { readFileSync } from "node:fs";
import { basename } from "node:path";

import { Img2Cycle, type ClientOptions, type SceneRequestOptions } from "./client.ts";
import { loadDotEnv } from "./env.ts";
import { ConfigError } from "./errors.ts";
import type { EpicycleSet, RequestOptions } from "./types.ts";
import type { Scene } from "./scene.ts";

export { loadDotEnv, parseDotEnv } from "./env.ts";
export type { LoadDotEnvOptions } from "./env.ts";

export interface FromEnvOptions extends Omit<ClientOptions, "url" | "token"> {
  /** Skip the `.env` file and use only `process.env`. */
  skipDotEnv?: boolean;
  /** Directory to start the `.env` search from. */
  cwd?: string;
}

/**
 * Build a client from `.env` + `process.env`.
 *
 * `process.env` wins over `.env`, so a CI secret or a shell export overrides a
 * developer's local file without editing it.
 */
export function fromEnv(options: FromEnvOptions = {}): Img2Cycle {
  const file = options.skipDotEnv ? {} : loadDotEnv({ startDir: options.cwd });

  const merged: Record<string, string> = { ...file, ...pickProcessEnv() };
  const url = merged.IMG2CYCLE_URL;
  const token = merged.IMG2CYCLE_TOKEN;

  const missing = [
    url === undefined ? "IMG2CYCLE_URL" : null,
    token === undefined ? "IMG2CYCLE_TOKEN" : null,
  ].filter((name): name is string => name !== null);

  if (missing.length > 0) {
    throw new ConfigError(
      `missing ${missing.join(" and ")}: set them in the environment or in a .env file ` +
        "(copy .env.example)",
    );
  }

  return new Img2Cycle({
    url,
    token,
    ...(options.timeoutMs !== undefined ? { timeoutMs: options.timeoutMs } : {}),
    ...(options.maxRetries !== undefined ? { maxRetries: options.maxRetries } : {}),
    ...(options.fetch !== undefined ? { fetch: options.fetch } : {}),
  });
}

/** Read a file and return a `Scene`, sniffing the image size from its header. */
export async function sceneFromPath(
  client: Img2Cycle,
  path: string,
  options: SceneRequestOptions,
): Promise<Scene> {
  return client.scene(readFileSync(path), options);
}

/** Read a file and return the raw typed reply. */
export async function analyzeFromPath(
  client: Img2Cycle,
  path: string,
  options: RequestOptions = {},
): Promise<EpicycleSet> {
  return client.analyze(readFileSync(path), options);
}

/** Human-readable file name, useful in log lines and error messages. */
export function displayName(path: string): string {
  return basename(path);
}

function pickProcessEnv(): Record<string, string> {
  const out: Record<string, string> = {};
  for (const name of ["IMG2CYCLE_URL", "IMG2CYCLE_TOKEN"] as const) {
    const value = process.env[name];
    if (typeof value === "string") out[name] = value;
  }
  return out;
}
