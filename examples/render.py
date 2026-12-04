#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=1.26", "opencv-python-headless>=4.9"]
# ///
"""
Generate visual examples of img2cycle.

For each sample shape this script:

  1. draws a source image,
  2. runs the Rust core (`img2cycle <img>`),
  3. renders the epicycle chain frame by frame,
  4. writes an animated GIF and a PNG contact sheet.

The maths lives entirely in the core. This script only draws what the core
reports: `center`, `freq`, `amp`, `phase`.

    uv run examples/render.py                       # all default shapes
    uv run examples/render.py --shapes star,heart
    uv run examples/render.py --shape spiral --frames 180 --size 720
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "examples" / "out"

BG = (18, 18, 22)
PANEL = (30, 30, 36)
GRID = (46, 46, 54)
LABEL = (150, 150, 160)
GHOST = (70, 74, 84)
TRAIL = (0, 220, 255)
PEN = (60, 90, 255)
CIRCLE = (90, 150, 120)


# --------------------------------------------------------------------------
# Sample shapes (all black-on-white, 1:1 square)
# --------------------------------------------------------------------------


def shape_star(size: int) -> np.ndarray:
    img = np.full((size, size, 3), 255, np.uint8)
    c, r_out, r_in = size / 2, size * 0.40, size * 0.16
    pts = []
    for i in range(10):
        ang = -math.pi / 2 + i * math.pi / 5
        r = r_out if i % 2 == 0 else r_in
        pts.append([int(c + r * math.cos(ang)), int(c + r * math.sin(ang))])
    cv2.fillPoly(img, [np.array(pts, np.int32)], (0, 0, 0), lineType=cv2.LINE_AA)
    return img


def shape_heart(size: int) -> np.ndarray:
    img = np.full((size, size, 3), 255, np.uint8)
    t = np.linspace(0, 2 * math.pi, 600, endpoint=False)
    x = 16 * np.sin(t) ** 3
    y = -(13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t))
    s = size * 0.028
    pts = np.stack([size / 2 + x * s, size / 2 + y * s], axis=1).astype(np.int32)
    cv2.fillPoly(img, [pts], (0, 0, 0), lineType=cv2.LINE_AA)
    return img


def shape_spiral(size: int) -> np.ndarray:
    img = np.full((size, size, 3), 255, np.uint8)
    t = np.linspace(0, 2.0 * math.pi, 900)
    r = np.linspace(size * 0.03, size * 0.42, t.size)
    x = size / 2 + r * np.cos(t)
    y = size / 2 + r * np.sin(t)
    pts = np.stack([x, y], axis=1).astype(np.int32)
    cv2.polylines(img, [pts], False, (0, 0, 0), max(3, size // 90), cv2.LINE_AA)
    return img


def shape_eight(size: int) -> np.ndarray:
    """Two stacked loops: the outer border still has to trace cleanly."""
    img = np.full((size, size, 3), 255, np.uint8)
    w = max(6, size // 22)
    cv2.ellipse(img, (size // 2, int(size * 0.32)), (int(size * 0.20), int(size * 0.21)),
                0, 0, 360, (0, 0, 0), w, cv2.LINE_AA)
    cv2.ellipse(img, (size // 2, int(size * 0.68)), (int(size * 0.24), int(size * 0.22)),
                0, 0, 360, (0, 0, 0), w, cv2.LINE_AA)
    return img


def shape_letter(size: int) -> np.ndarray:
    img = np.full((size, size, 3), 255, np.uint8)
    cv2.putText(img, "S", (int(size * 0.24), int(size * 0.80)), cv2.FONT_HERSHEY_DUPLEX,
                size / 190.0, (0, 0, 0), max(4, size // 60), cv2.LINE_AA)
    return img


SHAPES = {
    "star": shape_star,
    "heart": shape_heart,
    "spiral": shape_spiral,
    "eight": shape_eight,
    "letter": shape_letter,
}


# --------------------------------------------------------------------------
# Core invocation
# --------------------------------------------------------------------------


def find_cli() -> str:
    env = os.environ.get("IMG2CYCLE_BIN")
    if env:
        return env
    for rel in ("target/release/img2cycle", "target/debug/img2cycle"):
        p = ROOT / rel
        if p.exists():
            return str(p)
    found = shutil.which("img2cycle")
    if found:
        return found
    sys.exit("core binary not found — run: cargo build --release -p img2cycle-cli")


def analyze(image_path: Path, points: int, top: int) -> dict:
    cmd = [find_cli(), str(image_path), "--points", str(points), "--top", str(top)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        sys.exit(f"core failed: {(proc.stderr or proc.stdout).strip()}")
    return json.loads(proc.stdout)


# --------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------


class Geometry:
    """Screen-space mapping of one Epicycle, evaluated from the core's numbers."""

    def __init__(self, epi: dict, w: int, h: int, margin: float = 0.86) -> None:
        self.center = (epi["center"]["re"], epi["center"]["im"])
        self.terms = [(int(t["freq"]), float(t["amp"]), float(t["phase"])) for t in epi["terms"]]
        self.w, self.h = w, h
        self.ox, self.oy = w / 2, h / 2
        self.scale = min(w, h) * 0.5 * margin
        self.path_n = 2400
        pts = [self.screen(self.sample(i / self.path_n)) for i in range(self.path_n)]
        pts.append(pts[0])  # explicit closing vertex for drawing only
        self.path = np.array(pts, np.int32)

    def screen(self, z):
        # Canonical plane has y up; image rows grow down.
        return (int(round(self.ox + z[0] * self.scale)),
                int(round(self.oy - z[1] * self.scale)))

    def sample(self, t: float):
        x, y = self.center
        for freq, amp, phase in self.terms:
            a = 2 * math.pi * freq * t + phase
            x += amp * math.cos(a)
            y += amp * math.sin(a)
        return x, y

    def chain(self, t: float):
        """Circles as (cx, cy, r) in image pixels, in chain order."""
        cx, cy = self.center
        out = []
        for freq, amp, phase in self.terms:
            a = 2 * math.pi * freq * t + phase
            out.append((self.ox + cx * self.scale, self.oy - cy * self.scale, amp * self.scale))
            cx += amp * math.cos(a)
            cy += amp * math.sin(a)
        return out


def panel_title(canvas, text, x, y, color=LABEL, scale=0.62):
    cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def rounded_panel(canvas, x, y, w, h, fill=PANEL):
    cv2.rectangle(canvas, (x, y), (x + w, y + h), fill, -1)
    cv2.rectangle(canvas, (x, y), (x + w, y + h), GRID, 1)


def draw_source(img: np.ndarray, w: int, h: int) -> np.ndarray:
    """Grayscale source, scaled to fit the panel."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    scale = min(w / gray.shape[1], h / gray.shape[0])
    nw, nh = max(1, int(gray.shape[1] * scale)), max(1, int(gray.shape[0] * scale))
    small = cv2.resize(gray, (nw, nh), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
    plate = np.full((h, w, 3), PANEL, np.uint8)
    x = (w - nw) // 2
    y = (h - nh) // 2
    plate[y:y + nh, x:x + nw] = rgb
    return plate


def draw_epicycle(geo: Geometry, t: float, w: int, h: int, max_circles: int) -> np.ndarray:
    """Animated pane: full figure as a ghost, chain + growing trail on top."""
    plate = np.full((h, h, 3), PANEL, np.uint8)

    # Ghost of the complete figure. Already closed: the model is periodic, so
    # no extra closing segment is drawn.
    cv2.polylines(plate, [geo.path], False, (44, 46, 54), 1, cv2.LINE_AA)

    # Circles, thin and fading with depth in the chain.
    for i, (cx, cy, r) in enumerate(geo.chain(t)[:max_circles]):
        if r < 1.5:
            continue
        fade = 1.0 - 0.7 * (i / max(1, max_circles))
        col = tuple(int(c * fade) for c in CIRCLE)
        cv2.circle(plate, (int(round(cx)), int(round(cy))), int(round(r)), col, 1, cv2.LINE_AA)
        if i < 3:
            cv2.circle(plate, (int(round(cx)), int(round(cy))), 2, LABEL, -1, cv2.LINE_AA)

    # Trail drawn so far, bright.
    upto = int(geo.path_n * (t % 1.0))
    if upto > 1:
        cv2.polylines(plate, [geo.path[:upto]], False, TRAIL, 2, cv2.LINE_AA)

    # Pen.
    px, py = geo.screen(geo.sample(t % 1.0))
    cv2.circle(plate, (px, py), 7, PEN, -1, cv2.LINE_AA)
    cv2.circle(plate, (px, py), 11, PEN, 1, cv2.LINE_AA)
    return plate


def draw_reconstruction(geo: Geometry, w: int, h: int) -> np.ndarray:
    """Static pane: the complete path produced by the core's terms."""
    plate = np.full((h, h, 3), PANEL, np.uint8)
    cv2.polylines(plate, [geo.path], False, TRAIL, 2, cv2.LINE_AA)
    sx, sy = geo.path[0]
    cv2.circle(plate, (int(sx), int(sy)), 5, PEN, -1, cv2.LINE_AA)
    return plate


def compose(img, geo: Geometry, epi: dict, t: float, opts) -> np.ndarray:
    panel = opts.size
    gap = 14
    head = 78
    foot = 34
    width = panel * 3 + gap * 4
    height = panel + head + foot

    canvas = np.full((height, width, 3), BG, np.uint8)

    x0 = gap
    x1 = gap * 2 + panel
    x2 = gap * 3 + panel * 2
    y0 = head

    rounded_panel(canvas, x0 - 1, y0 - 1, panel + 2, panel + 2)
    rounded_panel(canvas, x1 - 1, y0 - 1, panel + 2, panel + 2)
    rounded_panel(canvas, x2 - 1, y0 - 1, panel + 2, panel + 2)

    canvas[y0:y0 + panel, x0:x0 + panel] = draw_source(img, panel, panel)
    canvas[y0:y0 + panel, x1:x1 + panel] = draw_epicycle(geo, t, panel, panel, opts.circles)
    canvas[y0:y0 + panel, x2:x2 + panel] = draw_reconstruction(geo, panel, panel)

    panel_title(canvas, "1  SOURCE", x0 + 10, y0 - 14)
    panel_title(canvas, "2  EPICYCLE CHAIN", x1 + 10, y0 - 14)
    panel_title(canvas, "3  RECONSTRUCTION", x2 + 10, y0 - 14)

    # Headline.
    dom = epi["terms"][0] if epi["terms"] else {"freq": 0, "amp": 0.0}
    cv2.putText(canvas, "img2cycle", (gap + 4, 38), cv2.FONT_HERSHEY_DUPLEX, 0.85,
                (235, 235, 240), 1, cv2.LINE_AA)
    meta = (f"terms={len(epi['terms'])}   dominant f{dom['freq']:+d} amp={dom['amp']:.3f}   "
            f"len={epi['path_length']:.3f}   err={epi['reconstruction_error']:.1e}")
    cv2.putText(canvas, meta, (gap + 168, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                LABEL, 1, cv2.LINE_AA)

    # Footer: phase bar + t.
    bar_x, bar_y, bar_w = gap + 4, height - 22, width - gap * 2 - 120
    cv2.line(canvas, (bar_x, bar_y), (bar_x + bar_w, bar_y), GRID, 1, cv2.LINE_AA)
    cv2.line(canvas, (bar_x, bar_y), (bar_x + int(bar_w * (t % 1.0)), bar_y), TRAIL, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"t={t % 1.0:.3f}", (bar_x + bar_w + 14, bar_y + 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, LABEL, 1, cv2.LINE_AA)
    return canvas


# --------------------------------------------------------------------------
# Output: GIF + contact sheet
# --------------------------------------------------------------------------


def write_gif(frames: list[np.ndarray], path: Path, fps: int) -> None:
    tmp = Path(tempfile.mkdtemp(prefix="img2cycle-"))
    for i, frame in enumerate(frames):
        cv2.imwrite(str(tmp / f"f{i:04d}.png"), frame)
    vf = (
        "split[a][b];[a]palettegen=max_colors=200[p];[b][p]paletteuse=dither=sierra2_4a"
    )
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-framerate", str(fps), "-i", str(tmp / "f%04d.png"),
        "-filter_complex", vf, "-loop", "0", str(path),
    ]
    subprocess.run(cmd, check=True)
    shutil.rmtree(tmp, ignore_errors=True)


def write_contact_sheet(frames: list[np.ndarray], path: Path) -> None:
    picks = [frames[int(len(frames) * p)] for p in (0.0, 0.25, 0.5, 0.75)]
    grid = np.vstack([np.hstack(picks[:2]), np.hstack(picks[2:])])
    grid = cv2.resize(grid, (grid.shape[1] // 2, grid.shape[0] // 2),
                      interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(path), grid)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


def main() -> int:
    p = argparse.ArgumentParser(description="render img2cycle visual examples")
    p.add_argument("--shapes", default="star,heart,spiral,eight,letter")
    p.add_argument("--shape", help="alias for a single shape")
    p.add_argument("--size", type=int, default=520, help="panel size in pixels")
    p.add_argument("--frames", type=int, default=96, help="frames per cycle")
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--points", type=int, default=1024, help="FFT samples")
    p.add_argument("--top", type=int, default=48, help="terms kept from the core")
    p.add_argument("--circles", type=int, default=8, help="circles drawn per frame")
    p.add_argument("--out", default=str(OUT))
    opts = p.parse_args()

    names = [opts.shape] if opts.shape else [s.strip() for s in opts.shapes.split(",") if s.strip()]
    unknown = [n for n in names if n not in SHAPES]
    if unknown:
        sys.exit(f"unknown shape(s): {', '.join(unknown)} — pick from {', '.join(SHAPES)}")

    out_dir = Path(opts.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    src_dir = out_dir / "source"
    src_dir.mkdir(exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="img2cycle-"))

    for name in names:
        img = SHAPES[name](720)
        src_path = src_dir / f"{name}.png"
        cv2.imwrite(str(src_path), img)

        data = analyze(src_path, opts.points, opts.top)
        epi = data["epicycles"][0]
        geo = Geometry(epi, opts.size, opts.size)

        frames = []
        for i in range(opts.frames):
            t = i / opts.frames
            frames.append(compose(img, geo, epi, t, opts))

        gif = out_dir / f"{name}_epicycles.gif"
        write_gif(frames, gif, opts.fps)
        sheet = out_dir / f"{name}_phases.png"
        write_contact_sheet(frames, sheet)
        cv2.imwrite(str(out_dir / f"{name}_frame.png"), frames[int(opts.frames * 0.55)])

        dom = epi["terms"][0]
        print(f"{name:8s} terms={len(epi['terms']):3d}  "
              f"dominant f{dom['freq']:+d} amp={dom['amp']:.3f}  "
              f"err={epi['reconstruction_error']:.1e}  -> {gif.name}")

    shutil.rmtree(tmp, ignore_errors=True)
    print(f"\nwrote to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
