/**
 * Refresh the committed JSON fixtures from the deployed function.
 *
 *     IMG2CYCLE_URL=… IMG2CYCLE_TOKEN=… node scripts/refresh_fixtures.ts
 *
 * The fixtures are real replies, not hand-written ones: they are what caught
 * the difference between a plausible epicycle set and an actual one. Refresh
 * them only when the wire format changes, and commit the result.
 */

import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

import { fromEnv } from "../src/node.ts";
import type { RequestOptions } from "../src/types.ts";

const ROOT = join(import.meta.dirname, "..");
const FIXTURES = join(ROOT, "test", "fixtures");
const PORTRAIT = join(ROOT, "..", "..", "examples", "out", "source", "portrait.jpg");

const jobs: Array<{ name: string; options: RequestOptions }> = [
  { name: "face.json", options: { mode: "face", top: 64 } },
  { name: "otsu.json", options: { mode: "otsu", top: 32 } },
];

async function main(): Promise<void> {
  const client = fromEnv();
  const bytes = new Uint8Array(readFileSync(PORTRAIT));

  for (const job of jobs) {
    process.stdout.write(`${job.name}: `);
    const reply = await client.analyze(bytes, job.options);
    writeFileSync(join(FIXTURES, job.name), `${JSON.stringify(reply, null, 2)}\n`);
    console.log(`${reply.epicycles.length} parts, ${reply.epicycles[0]?.terms.length ?? 0} terms`);
  }
  console.log(`\nwrote ${jobs.length} fixtures to test/fixtures/`);
}

main().catch((err: unknown) => {
  console.error(err instanceof Error ? err.message : err);
  process.exit(1);
});
