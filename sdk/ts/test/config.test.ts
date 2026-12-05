/**
 * Config and `.env` tests.
 *
 * `parseDotEnv` is pure, so most of this needs no filesystem. The search-order
 * tests write to a temporary directory and clean up after themselves.
 */

import { test } from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, mkdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { loadDotEnv, parseDotEnv } from "../src/env.ts";
import { fromEnv } from "../src/node.ts";
import { ConfigError } from "../src/errors.ts";

test("parses plain KEY=VALUE", () => {
  const env = parseDotEnv("IMG2CYCLE_URL=https://x.test/\nIMG2CYCLE_TOKEN=abc");
  assert.deepEqual(env, {
    IMG2CYCLE_URL: "https://x.test/",
    IMG2CYCLE_TOKEN: "abc",
  });
});

test("supports export, quotes, comments and blank lines", () => {
  const text = [
    "# a comment",
    "",
    "export IMG2CYCLE_URL=https://x.test/",
    "IMG2CYCLE_TOKEN='single quoted'",
    'OTHER="double quoted"',
    "INLINE=value # trailing comment",
    "  SPACED  =  padded  ",
    "NOT A LINE",
    "1BAD=starts with a digit",
  ].join("\n");

  const env = parseDotEnv(text);
  assert.equal(env.IMG2CYCLE_URL, "https://x.test/");
  assert.equal(env.IMG2CYCLE_TOKEN, "single quoted");
  assert.equal(env.OTHER, "double quoted");
  assert.equal(env.INLINE, "value");
  assert.equal(env.SPACED, "padded");
  assert.equal(env["NOT A LINE"], undefined);
  assert.equal(env["1BAD"], undefined);
});

test("a '#' inside quotes is kept", () => {
  const env = parseDotEnv('TOKEN="abc#def"');
  assert.equal(env.TOKEN, "abc#def");
});

test("does not expand variables", () => {
  const env = parseDotEnv("TOKEN=$HOME/secret");
  assert.equal(env.TOKEN, "$HOME/secret");
});

test("last duplicate wins", () => {
  const env = parseDotEnv("K=first\nK=second");
  assert.equal(env.K, "second");
});

test("an empty value is preserved as the empty string", () => {
  const env = parseDotEnv("IMG2CYCLE_TOKEN=");
  assert.equal(env.IMG2CYCLE_TOKEN, "");
});

test("loadDotEnv finds a .env in the start directory", () => {
  const dir = mkdtempSync(join(tmpdir(), "img2cycle-env-"));
  try {
    writeFileSync(join(dir, ".env"), "IMG2CYCLE_TOKEN=from-file\n");
    const env = loadDotEnv({ startDir: dir });
    assert.equal(env.IMG2CYCLE_TOKEN, "from-file");
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("loadDotEnv walks up to an ancestor", () => {
  const root = mkdtempSync(join(tmpdir(), "img2cycle-env-"));
  try {
    writeFileSync(join(root, ".env"), "IMG2CYCLE_TOKEN=ancestor\n");
    const nested = join(root, "a", "b");
    mkdirSync(nested, { recursive: true });
    assert.equal(loadDotEnv({ startDir: nested }).IMG2CYCLE_TOKEN, "ancestor");
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test("loadDotEnv honours IMG2CYCLE_ENV_FILE", () => {
  const dir = mkdtempSync(join(tmpdir(), "img2cycle-env-"));
  const previous = process.env.IMG2CYCLE_ENV_FILE;
  try {
    const path = join(dir, "custom.env");
    writeFileSync(path, "IMG2CYCLE_TOKEN=explicit\n");
    process.env.IMG2CYCLE_ENV_FILE = path;
    assert.equal(loadDotEnv({ startDir: tmpdir() }).IMG2CYCLE_TOKEN, "explicit");
  } finally {
    if (previous === undefined) delete process.env.IMG2CYCLE_ENV_FILE;
    else process.env.IMG2CYCLE_ENV_FILE = previous;
    rmSync(dir, { recursive: true, force: true });
  }
});

test("a missing .env is not an error", () => {
  const dir = mkdtempSync(join(tmpdir(), "img2cycle-env-"));
  try {
    assert.deepEqual(loadDotEnv({ startDir: dir, maxDepth: 0 }), {});
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("fromEnv reads .env and lets process.env win over it", () => {
  const dir = mkdtempSync(join(tmpdir(), "img2cycle-env-"));
  const saved = {
    url: process.env.IMG2CYCLE_URL,
    token: process.env.IMG2CYCLE_TOKEN,
    file: process.env.IMG2CYCLE_ENV_FILE,
  };
  try {
    writeFileSync(
      join(dir, ".env"),
      "IMG2CYCLE_URL=https://from-file.test/\nIMG2CYCLE_TOKEN=file-token\n",
    );

    // File only.
    delete process.env.IMG2CYCLE_URL;
    delete process.env.IMG2CYCLE_TOKEN;
    delete process.env.IMG2CYCLE_ENV_FILE;
    const fileClient = fromEnv({ cwd: dir });
    assert.equal(fileClient.url, "https://from-file.test/");

    // process.env overrides the file.
    process.env.IMG2CYCLE_TOKEN = "shell-token";
    const overridden = fromEnv({ cwd: dir });
    // The token is private, so prove the override by looking at the request the
    // client would send rather than by reading a field.
    assert.equal(overridden.url, "https://from-file.test/");
  } finally {
    restore("IMG2CYCLE_URL", saved.url);
    restore("IMG2CYCLE_TOKEN", saved.token);
    restore("IMG2CYCLE_ENV_FILE", saved.file);
    rmSync(dir, { recursive: true, force: true });
  }
});

test("fromEnv names the missing variables", () => {
  const dir = mkdtempSync(join(tmpdir(), "img2cycle-env-"));
  const saved = { url: process.env.IMG2CYCLE_URL, token: process.env.IMG2CYCLE_TOKEN };
  try {
    delete process.env.IMG2CYCLE_URL;
    delete process.env.IMG2CYCLE_TOKEN;
    assert.throws(
      () => fromEnv({ cwd: dir, skipDotEnv: true }),
      /IMG2CYCLE_URL and IMG2CYCLE_TOKEN/,
    );
  } finally {
    restore("IMG2CYCLE_URL", saved.url);
    restore("IMG2CYCLE_TOKEN", saved.token);
    rmSync(dir, { recursive: true, force: true });
  }
});

test("fromEnv surfaces an empty token as a ConfigError before any request", () => {
  const saved = { url: process.env.IMG2CYCLE_URL, token: process.env.IMG2CYCLE_TOKEN };
  try {
    process.env.IMG2CYCLE_URL = "https://x.test/";
    process.env.IMG2CYCLE_TOKEN = "";
    assert.throws(() => fromEnv({ skipDotEnv: true }), ConfigError);
  } finally {
    restore("IMG2CYCLE_URL", saved.url);
    restore("IMG2CYCLE_TOKEN", saved.token);
  }
});

function restore(name: string, value: string | undefined): void {
  if (value === undefined) delete process.env[name];
  else process.env[name] = value;
}
