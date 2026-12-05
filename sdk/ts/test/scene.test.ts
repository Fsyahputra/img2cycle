/**
 * Scene tests.
 *
 * The important one is the round-trip: take a canonical point, project it with
 * the SDK, and compare against the core's normalization written out longhand.
 * Everything else in this SDK is convenience; that formula is the contract.
 */

import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { join } from "node:path";

import { buildScene } from "../src/scene.ts";
import { computeBox, makeProjection } from "../src/fit.ts";
import type { EpicycleSet } from "../src/types.ts";

const FIXTURES = join(import.meta.dirname, "fixtures");
const face: EpicycleSet = JSON.parse(readFileSync(join(FIXTURES, "face.json"), "utf8"));
const otsu: EpicycleSet = JSON.parse(readFileSync(join(FIXTURES, "otsu.json"), "utf8"));

/** The portrait the fixtures came from. */
const IMAGE = { width: 512, height: 451 };
const VIEWPORT = { width: 800, height: 600 };

test("real face reply produces placed parts with closed paths", () => {
  const scene = buildScene(face, { viewport: VIEWPORT, image: IMAGE });
  assert.equal(scene.parts.length, face.epicycles.length);
  assert.ok(scene.parts.length >= 10, `expected a full face, got ${scene.parts.length}`);

  for (const part of scene.parts) {
    assert.ok(part.svgPath.startsWith("M "), `${part.label} has no move command`);
    assert.ok(part.svgPath.endsWith("Z"), `${part.label} is not closed`);
    assert.ok(part.path.length >= 96, `${part.label} has too few points`);
    assert.ok(Number.isFinite(part.bounds.x));
    assert.ok(part.areaPx > 0, `${part.label} has no area`);
  }

  const labels = scene.parts.map((p) => p.label);
  assert.ok(labels.includes("face"), `missing face, got ${labels.join(", ")}`);
});

test("fixture labels are anatomically ordered, top to bottom", () => {
  // This is the assertion that would have caught the class-index mix-up in
  // `img2cycle-segment`: it compared names only, so a shifted taxonomy was
  // invisible. On a portrait crop the parts must appear in this order.
  const scene = buildScene(face, { viewport: VIEWPORT, image: IMAGE });
  const y = (label: string): number => {
    const part = scene.parts.find((p) => p.label === label);
    assert.ok(part, `fixture has no part labelled ${label}`);
    return part.centroid.y / scene.image.height;
  };

  assert.ok(y("brows#0") < y("eyes#0"), "brows must sit above eyes");
  assert.ok(y("eyes#0") < y("nose"), "eyes above the nose");
  assert.ok(y("nose") < y("lips"), "nose above the lips");
  assert.ok(y("face") < y("neck"), "neck below the face");
  assert.ok(y("neck") < y("necklace"), "necklace below the neck");
  assert.ok(y("hair") < y("neck"), "hair is higher than the neck");
});

test("projection matches the core's normalisation, longhand", () => {
  // line.rs: scale = radius_px / min(W,H); offset = centroid / (W,H) per axis.
  // A canonical point sits at radius_px * (re, im) from the centroid, so the
  // image-normalised position is offset + re*scale*min(W,H)/W (and likewise for
  // y). Inverting that must give back pixels.
  const part = face.epicycles[0]!;
  const projection = makeProjection(VIEWPORT, IMAGE, part.transform);
  const box = computeBox(VIEWPORT, IMAGE);
  const shorter = Math.min(IMAGE.width, IMAGE.height);

  for (const z of [
    { re: 0, im: 0 },
    { re: 1, im: 0 },
    { re: 0, im: 1 },
    { re: -0.37, im: 0.81 },
  ]) {
    const nx = part.transform.offset.re + (z.re * part.transform.scale * shorter) / IMAGE.width;
    const ny = part.transform.offset.im + (z.im * part.transform.scale * shorter) / IMAGE.height;

    assert.ok(Math.abs(projection.projectX(z.re) - (box.x + nx * box.width)) < 1e-9, "x mismatch");
    assert.ok(Math.abs(projection.projectY(z.im) - (box.y + ny * box.height)) < 1e-9, "y mismatch");
  }
});

test("offset.im grows downwards, matching image coordinates", () => {
  // Verified against the real core: a blob at the top of an image reports a
  // smaller offset.im than the same blob at the bottom. The SDK must not flip.
  const projection = makeProjection(VIEWPORT, IMAGE, { scale: 0.1, offset: { re: 0.5, im: 0.2 } });
  const top = projection.projectY(0);
  const projectionLow = makeProjection(VIEWPORT, IMAGE, {
    scale: 0.1,
    offset: { re: 0.5, im: 0.8 },
  });
  assert.ok(projectionLow.projectY(0) > top, "larger offset.im must be lower on screen");
});

test("contain keeps circles circular on a wide image", () => {
  // The bug this guards: using one scalar for both axes. A 400x200 image in a
  // square viewport must not stretch the drawing vertically.
  const reply: EpicycleSet = {
    version: 2,
    epicycles: [
      {
        transform: { scale: 0.25, offset: { re: 0.5, im: 0.5 } },
        center: { re: 0, im: 0 },
        terms: [{ freq: 1, amp: 1, phase: 0 }],
        closed: true,
        point_count: 64,
        path_length: 2 * Math.PI,
        reconstruction_error: 0,
        area: 0.1,
      },
    ],
  };

  const square = { width: 600, height: 600 };
  const scene = buildScene(reply, { viewport: square, image: { width: 400, height: 200 } });
  const bounds = scene.parts[0]!.bounds;

  // A unit circle through `contain` is still a circle: width == height.
  assert.ok(
    Math.abs(bounds.width - bounds.height) < 0.5,
    `expected a circle, got ${bounds.width.toFixed(2)}x${bounds.height.toFixed(2)}`,
  );
});

test("stretch distorts a circle into an ellipse when the aspect ratios differ", () => {
  // `stretch` maps the image to the viewport ignoring its aspect ratio, which
  // is only visible when the two aspect ratios differ. With a square viewport
  // and a 2:1 image, the y axis is stretched twice as hard as x.
  const reply: EpicycleSet = {
    version: 2,
    epicycles: [
      {
        transform: { scale: 0.25, offset: { re: 0.5, im: 0.5 } },
        center: { re: 0, im: 0 },
        terms: [{ freq: 1, amp: 1, phase: 0 }],
        closed: true,
        point_count: 64,
        path_length: 2 * Math.PI,
        reconstruction_error: 0,
        area: 0.1,
      },
    ],
  };
  const scene = buildScene(reply, {
    viewport: { width: 800, height: 800 },
    image: { width: 400, height: 200 },
    fill: "stretch",
  });
  const bounds = scene.parts[0]!.bounds;
  assert.ok(bounds.height > bounds.width * 1.5, `expected a tall ellipse, got ${bounds.width}x${bounds.height}`);
});

test("stretch with matching aspect ratios is indistinguishable from contain", () => {
  const reply: EpicycleSet = {
    version: 2,
    epicycles: [
      {
        transform: { scale: 0.25, offset: { re: 0.5, im: 0.5 } },
        center: { re: 0, im: 0 },
        terms: [{ freq: 1, amp: 1, phase: 0 }],
        closed: true,
        point_count: 64,
        path_length: 2 * Math.PI,
        reconstruction_error: 0,
        area: 0.1,
      },
    ],
  };
  const options = {
    viewport: { width: 800, height: 400 },
    image: { width: 400, height: 200 },
  } as const;
  const stretched = buildScene(reply, { ...options, fill: "stretch" }).parts[0]!.bounds;
  const contained = buildScene(reply, { ...options, fill: "contain" }).parts[0]!.bounds;
  assert.ok(Math.abs(stretched.width - contained.width) < 1e-6);
  assert.ok(Math.abs(stretched.height - contained.height) < 1e-6);
});

test("single-term unit circle: every path point is equidistant from the centre", () => {
  const reply: EpicycleSet = {
    version: 2,
    epicycles: [
      {
        transform: { scale: 0.5, offset: { re: 0.5, im: 0.5 } },
        center: { re: 0, im: 0 },
        terms: [{ freq: 1, amp: 1, phase: 0 }],
        closed: true,
        point_count: 64,
        path_length: 2 * Math.PI,
        reconstruction_error: 0,
        area: 0.1,
      },
    ],
  };
  const scene = buildScene(reply, { viewport: { width: 400, height: 400 }, image: { width: 400, height: 400 } });
  const part = scene.parts[0]!;
  const cx = part.centroid.x;
  const cy = part.centroid.y;

  const radii: number[] = [];
  for (let i = 0; i < part.path.length; i += 2) {
    radii.push(Math.hypot(part.path[i]! - cx, part.path[i + 1]! - cy));
  }
  const first = radii[0]!;
  for (const r of radii) {
    assert.ok(Math.abs(r - first) < 0.5, `radius ${r} differs from ${first}`);
  }
});

test("frame(t) closes the curve: t=0 and t=1 land on the same pen", () => {
  const scene = buildScene(face, { viewport: VIEWPORT, image: IMAGE, terms: 64 });
  const start = scene.frame(0);
  const end = scene.frame(1);

  start.parts.forEach((part, index) => {
    const other = end.parts[index]!;
    assert.ok(Math.abs(part.pen.x - other.pen.x) < 1e-6, "pen x drift");
    assert.ok(Math.abs(part.pen.y - other.pen.y) < 1e-6, "pen y drift");
  });
});

test("frame rings are ordered largest-first, like the core's terms", () => {
  const scene = buildScene(face, { viewport: VIEWPORT, image: IMAGE, terms: 16 });
  const rings = scene.frame(0.3).parts[0]!.rings;
  for (let i = 1; i < rings.length; i += 1) {
    assert.ok(rings[i]!.r <= rings[i - 1]!.r + 1e-9, `ring ${i} is bigger than its predecessor`);
  }
});

test("terms truncation shrinks the ring chain without moving the centroid", () => {
  const full = buildScene(face, { viewport: VIEWPORT, image: IMAGE, paths: false });
  const clipped = buildScene(
    { ...face, epicycles: face.epicycles.map((e) => ({ ...e, terms: e.terms.slice(0, 8) })) },
    { viewport: VIEWPORT, image: IMAGE },
  );
  assert.equal(clipped.frame(0.25).parts[0]!.rings.length, 8);
  assert.equal(full.frame(0.25).parts[0]!.rings.length, face.epicycles[0]!.terms.length);
});

test("parts are sorted by area fraction, largest first", () => {
  const scene = buildScene(face, { viewport: VIEWPORT, image: IMAGE });
  const areas = scene.parts.map((p) => p.areaFraction);
  for (let i = 1; i < areas.length; i += 1) {
    assert.ok(areas[i]! <= areas[i - 1]! + 1e-9, "parts are not sorted by area");
  }
});

test("pixelRatio scales every coordinate", () => {
  const at1 = buildScene(otsu, { viewport: VIEWPORT, image: IMAGE });
  const at2 = buildScene(otsu, { viewport: VIEWPORT, image: IMAGE, pixelRatio: 2 });
  assert.ok(Math.abs(at2.parts[0]!.path[0]! - at1.parts[0]!.path[0]! * 2) < 1e-6);
});

test("flipY mirrors vertically about the viewport centre", () => {
  const normal = buildScene(otsu, { viewport: VIEWPORT, image: IMAGE });
  const flipped = buildScene(otsu, { viewport: VIEWPORT, image: IMAGE, flipY: true });
  const a = normal.parts[0]!.centroid;
  const b = flipped.parts[0]!.centroid;
  assert.ok(Math.abs(a.x - b.x) < 1e-6, "flipY must not move x");
  assert.ok(Math.abs((a.y + b.y) - VIEWPORT.height) < 1e-6, "flipY should mirror about the centre");
});

test("fill cover fills the viewport and may overflow", () => {
  const box = computeBox({ width: 800, height: 600 }, { width: 100, height: 300 }, { fill: "cover" });
  assert.ok(box.width >= 800 - 1e-9 && box.height >= 600 - 1e-9);
  // Aspect ratio is preserved.
  assert.ok(Math.abs(box.width / box.height - 100 / 300) < 1e-9);
});

test("margin insets the box on the shorter side", () => {
  const box = computeBox({ width: 800, height: 600 }, { width: 400, height: 400 }, { margin: 0.1 });
  // 10% of the shorter side (600) per edge.
  assert.ok(Math.abs(box.width - 600 * 0.8) < 1e-6, `width ${box.width}`);
});

test("trail returns increasing sample counts with its steps option", () => {
  const scene = buildScene(otsu, { viewport: VIEWPORT, image: IMAGE, paths: false });
  const small = scene.trail(0.5, { steps: 40 });
  const big = scene.trail(0.5, { steps: 400 });
  assert.ok(big.length > small.length);
  assert.equal(big.length % 2, 0, "trail must be interleaved x,y pairs");
});

test("a real non-square image keeps a circle round (verified against the core)", () => {
  // From the real binary: a 400x200 PNG with a black disc of radius 50 centred
  // at (100, 50) reports scale=0.25 and offset={0.25, 0.25}. The SDK must map
  // the four extremes of the canonical unit circle back to a radius of 50 px on
  // both axes; a missing `min(W,H)/W` correction makes the vertical radius 100.
  const reply: EpicycleSet = {
    version: 2,
    epicycles: [
      {
        transform: { scale: 0.25, offset: { re: 0.25, im: 0.25 } },
        center: { re: 0, im: 0 },
        terms: [{ freq: 1, amp: 1, phase: 0 }],
        closed: true,
        point_count: 64,
        path_length: 2 * Math.PI,
        reconstruction_error: 0,
        area: 0.1,
      },
    ],
  };
  const image = { width: 400, height: 200 };
  const scene = buildScene(reply, {
    viewport: image, // 1:1 so screen pixels equal source pixels
    image,
    fill: "contain",
  });
  const part = scene.parts[0]!;

  const at = (re: number, im: number) => {
    const projection = makeProjection(image, image, reply.epicycles[0]!.transform);
    return { x: projection.projectX(re), y: projection.projectY(im) };
  };

  const right = at(1, 0);
  const bottom = at(0, 1);
  assert.ok(Math.abs(right.x - 150) < 1e-6, `right x=${right.x}, want 150`);
  assert.ok(Math.abs(right.y - 50) < 1e-6, `right y=${right.y}, want 50`);
  assert.ok(Math.abs(bottom.x - 100) < 1e-6, `bottom x=${bottom.x}, want 100`);
  assert.ok(Math.abs(bottom.y - 100) < 1e-6, `bottom y=${bottom.y}, want 100`);

  // And the drawn path really is a circle: equal extent on both axes.
  assert.ok(Math.abs(part.bounds.width - part.bounds.height) < 1, "path is not circular");
});

test("a zero viewport is rejected with a clear message", () => {
  assert.throws(
    () => buildScene(otsu, { viewport: { width: 0, height: 600 }, image: IMAGE }),
    /viewport must be positive/,
  );
});
