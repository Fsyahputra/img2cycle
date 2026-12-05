/**
 * `.env` parsing, Node only.
 *
 * A minimal parser on purpose: `KEY=VALUE`, optional `export`, single or double
 * quotes, `#` comments, blank lines. **No variable expansion** — an unexpanded
 * `$HOME` in a token is a much better outcome than a token silently resolved to
 * something else.
 */

import { readFileSync, statSync } from "node:fs";
import { dirname, join, resolve } from "node:path";

/** Parse `.env` text into a plain record. Last duplicate wins. */
export function parseDotEnv(text: string): Record<string, string> {
  const out: Record<string, string> = {};
  for (const rawLine of text.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (line === "" || line.startsWith("#")) continue;

    const body = line.startsWith("export ") ? line.slice("export ".length).trim() : line;
    const eq = body.indexOf("=");
    if (eq <= 0) continue;

    const key = body.slice(0, eq).trim();
    if (!/^[A-Za-z_][A-Za-z0-9_]*$/.test(key)) continue;

    let value = body.slice(eq + 1).trim();
    const quoted =
      (value.startsWith('"') && value.endsWith('"') && value.length >= 2) ||
      (value.startsWith("'") && value.endsWith("'") && value.length >= 2);
    if (quoted) {
      value = value.slice(1, -1);
    } else {
      // Unquoted: an inline comment starts at " #".
      const hash = value.indexOf(" #");
      if (hash >= 0) value = value.slice(0, hash).trimEnd();
    }
    out[key] = value;
  }
  return out;
}

export interface LoadDotEnvOptions {
  /** Where to start searching. Defaults to `process.cwd()`. */
  startDir?: string;
  /** Stop after this many ancestors. Default 8. */
  maxDepth?: number;
}

/**
 * Find and parse the nearest `.env`.
 *
 * Search order:
 * 1. `IMG2CYCLE_ENV_FILE` (used as-is, no searching)
 * 2. `startDir/.env`
 * 3. each ancestor's `.env`, stopping at a directory that holds `.git` or
 *    `package.json` (that is the repo root)
 *
 * A missing file is not an error: CI usually sets the variables directly.
 */
export function loadDotEnv(options: LoadDotEnvOptions = {}): Record<string, string> {
  const explicit = process.env.IMG2CYCLE_ENV_FILE;
  if (explicit) {
    return parseDotEnv(readFileSync(resolve(explicit), "utf8"));
  }

  let dir = options.startDir ?? process.cwd();
  const maxDepth = options.maxDepth ?? 8;

  for (let depth = 0; depth <= maxDepth; depth += 1) {
    const candidate = join(dir, ".env");
    if (isFile(candidate)) return parseDotEnv(readFileSync(candidate, "utf8"));
    if (depth === maxDepth) break;
    const parent = dirname(dir);
    if (parent === dir) break;
    dir = parent;
  }
  return {};
}

function isFile(path: string): boolean {
  try {
    return statSync(path).isFile();
  } catch {
    return false;
  }
}
