#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=1.26", "opencv-python>=4.9", "rich>=13"]
# ///
"""
img2cycle TUI — a two-pane terminal test bench.

    ┌────────────────────────┬─────────────────────────────┐
    │        CAMERA          │        EPICYCLES            │
    │   (live preview)       │  (animated reconstruction)  │
    └────────────────────────┴─────────────────────────────┘

The left pane shows the raw camera frame, the right pane renders the
*styling layer*: it consumes the numeric output of the Rust core
(`img2cycle <frame>.png`) and animates the epicycle chain in the terminal.

This file deliberately contains no image-processing maths — every
`freq/amp/phase` comes from the core. Only presentation lives here.

Usage:
    uv run tools/tui.py                      # camera 0
    uv run tools/tui.py --camera 1           # second camera
    uv run tools/tui.py --source image.png   # still image
    uv run tools/tui.py --once               # render one frame and exit

Keys:
    q / Esc   quit              space  pause animation
    c         toggle circles    r      restart cycle
    + / -     speed             a      re-analyse now
"""

from __future__ import annotations

import argparse
import json
import os
import select
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    sys.exit("opencv-python is required: uv run --with opencv-python tools/tui.py")

try:
    from rich import box
    from rich.console import Console, Group
    from rich.live import Live
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text
except ImportError:  # pragma: no cover
    sys.exit("rich is required: uv run --with rich tools/tui.py")


# --------------------------------------------------------------------------
# Braille canvas: 2x4 sub-pixels per character cell, ~square pixels
# --------------------------------------------------------------------------

# Bit for (row_in_cell, col_in_cell)
DOTS = ((0x01, 0x08), (0x02, 0x10), (0x04, 0x20), (0x40, 0x80))

BAYER8 = (
    np.array(
        [
            [0, 32, 8, 40, 2, 34, 10, 42],
            [48, 16, 56, 24, 50, 18, 58, 26],
            [12, 44, 4, 36, 14, 46, 6, 38],
            [60, 28, 52, 20, 62, 30, 54, 22],
            [3, 35, 11, 43, 1, 33, 9, 41],
            [51, 19, 59, 27, 49, 17, 57, 25],
            [15, 47, 7, 39, 13, 45, 5, 37],
            [63, 31, 55, 23, 61, 29, 53, 21],
        ],
        dtype=np.float32,
    )
    / 64.0
)


class Braille:
    """A 1-bit drawing surface rendered as Unicode braille characters."""

    __slots__ = ("cols", "rows", "px_w", "px_h", "bits")

    def __init__(self, cols: int, rows: int) -> None:
        self.cols = max(1, cols)
        self.rows = max(1, rows)
        self.px_w = self.cols * 2
        self.px_h = self.rows * 4
        self.bits = np.zeros((self.rows, self.cols), dtype=np.uint8)

    def pixel(self, x: int, y: int) -> None:
        if 0 <= x < self.px_w and 0 <= y < self.px_h:
            self.bits[y >> 2, x >> 1] |= DOTS[y & 3][x & 1]

    def line(self, x0: int, y0: int, x1: int, y1: int) -> None:
        dx, dy = abs(x1 - x0), abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx - dy
        while True:
            self.pixel(x0, y0)
            if x0 == x1 and y0 == y1:
                break
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x0 += sx
            if e2 < dx:
                err += dx
                y0 += sy

    def ring(self, cx: float, cy: float, r: float, samples: int = 80, stride: int = 1) -> None:
        if r < 0.3:
            return
        for i in range(0, samples, stride):
            a = (i / samples) * 2.0 * np.pi
            self.pixel(int(round(cx + r * np.cos(a))), int(round(cy + r * np.sin(a))))

    def fill_mask(self, mask: np.ndarray) -> None:
        m = np.zeros((self.px_h, self.px_w), dtype=bool)
        h = min(self.px_h, mask.shape[0])
        w = min(self.px_w, mask.shape[1])
        m[:h, :w] = mask[:h, :w]
        for oy in range(4):
            for ox in range(2):
                layer = m[oy::4, ox::2][: self.rows, : self.cols]
                self.bits |= (layer.astype(np.uint8) * DOTS[oy][ox])

    def text(self) -> list[str]:
        blank = 0x2800
        return [
            "".join(chr(blank + int(v)) if v else " " for v in row)
            for row in self.bits
        ]


def bayer_pattern(px_h: int, px_w: int) -> np.ndarray:
    reps_y = (px_h + 7) // 8
    reps_x = (px_w + 7) // 8
    tiled = np.tile(BAYER8, (reps_y, reps_x))
    return tiled[:px_h, :px_w]


# --------------------------------------------------------------------------
# Camera pane — detail preserving
#
# A terminal cell is 2x4 braille dots, so a preview is at best ~1/40th of a
# 640px frame. To keep as much detail as possible we:
#   * sharpen before downscaling (recovers edge contrast the AREA filter eats)
#   * apply per-image local contrast stretching
#   * dither with a 8x8 Bayer matrix, which keeps thin structures as texture
#     instead of collapsing them to a solid blob
# --------------------------------------------------------------------------


@lru_cache(maxsize=8)
def bayer_pattern(px_h: int, px_w: int) -> np.ndarray:
    reps_y = (px_h + 7) // 8
    reps_x = (px_w + 7) // 8
    tiled = np.tile(BAYER8, (reps_y, reps_x))[:px_h, :px_w]
    tiled.setflags(write=False)
    return tiled


def center_square(frame: np.ndarray, zoom: float = 1.0) -> np.ndarray:
    """Centre-crop to a square, optionally zoomed in (zoom > 1 = closer)."""
    h, w = frame.shape[:2]
    side = min(h, w)
    if zoom > 1.0:
        side = max(8, int(side / zoom))
    y0 = (h - side) // 2
    x0 = (w - side) // 2
    return frame[y0 : y0 + side, x0 : x0 + side]


def render_camera(frame: np.ndarray, cols: int, rows: int, zoom: float = 1.0) -> list[str]:
    c = Braille(cols, rows)
    if frame is None:
        return ["waiting for camera…"] + [""] * (rows - 1)

    crop = center_square(frame, zoom)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (c.px_w, c.px_h), interpolation=cv2.INTER_AREA)

    # Unsharp mask: put back the micro-contrast the resize removed.
    blur = cv2.GaussianBlur(gray, (0, 0), 1.0)
    sharp = cv2.addWeighted(gray, 1.8, blur, -0.8, 0)

    # Local contrast stretch, then a gentle global one.
    sharp = cv2.normalize(sharp, None, 0, 255, cv2.NORM_MINMAX)
    eq = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    sharp = eq.apply(sharp)

    ink = 1.0 - sharp.astype(np.float32) / 255.0
    c.fill_mask(ink > bayer_pattern(c.px_h, c.px_w))
    return c.text()


# --------------------------------------------------------------------------
# Epicycle pane — pure presentation of the core's numeric output
# --------------------------------------------------------------------------


class EpicycleView:
    """Screen-space geometry for one epicycle payload.

    Honours the core's `transform` so multi-part results (face parts) land in
    the right place instead of stacking in the middle of the viewport.
    """

    def __init__(self, epi: dict, cols: int, rows: int) -> None:
        self.epi = epi
        self.label = epi.get("label") or "body"
        self.center = (float(epi["center"]["re"]), float(epi["center"]["im"]))
        self.terms = [
            (int(t["freq"]), float(t["amp"]), float(t["phase"])) for t in epi["terms"]
        ]
        self.cols = cols
        self.rows = rows
        self.px_w = cols * 2
        self.px_h = rows * 4
        self.unit = min(self.px_w, self.px_h) * 0.92
        self.origin = (self.px_w / 2.0, self.px_h / 2.0)

        tf = epi.get("transform") or {}
        self.scale = float(tf.get("scale", 0.5))
        off = tf.get("offset") or {}
        self.offset = (float(off.get("re", 0.5)), float(off.get("im", 0.5)))

        # Sample densely enough that neighbouring samples are sub-dot.
        circumference = 2.0 * np.pi * self.scale * self.unit
        self.path_n = int(max(360, min(6000, circumference * 1.6)))
        self.path = np.array(
            [self.to_screen(self.sample(i / self.path_n)) for i in range(self.path_n)],
            dtype=np.int32,
        )

    def to_screen(self, z: tuple[float, float]) -> tuple[int, int]:
        """screen = origin + (z * scale + offset - 0.5) * unit, per the contract."""
        ox, oy = self.origin
        nx = z[0] * self.scale + self.offset[0]
        ny = z[1] * self.scale + self.offset[1]
        # Image space grows downward, which braille rows also do.
        return (
            int(round(ox + (nx - 0.5) * self.unit)),
            int(round(oy + (ny - 0.5) * self.unit)),
        )

    def sample(self, t: float) -> tuple[float, float]:
        x, y = self.center
        tau = 2.0 * np.pi
        for freq, amp, phase in self.terms:
            a = tau * freq * t + phase
            x += amp * np.cos(a)
            y += amp * np.sin(a)
        return (x, y)

    def chain(self, t: float) -> list[tuple[float, float, float]]:
        """(screen_x, screen_y, screen_radius) for every circle, in chain order."""
        tau = 2.0 * np.pi
        cx, cy = self.center
        out = []
        for freq, amp, phase in self.terms:
            a = tau * freq * t + phase
            sx, sy = self.to_screen((cx, cy))
            out.append((sx, sy, amp * self.scale * self.unit))
            cx += amp * np.cos(a)
            cy += amp * np.sin(a)
        return out

    def render(self, t: float, show_circles: bool, max_circles: int = 10) -> list[str]:
        c = Braille(self.cols, self.rows)
        for i in range(0, self.path_n, 3):
            x, y = self.path[i]
            c.pixel(int(x), int(y))
        if show_circles:
            for sx, sy, r in self.chain(t)[:max_circles]:
                c.ring(sx, sy, r, samples=128, stride=2)
        upto = int(self.path_n * (t % 1.0))
        for i in range(max(1, upto)):
            x, y = self.path[i]
            c.pixel(int(x), int(y))
        px, py = self.to_screen(self.sample(t % 1.0))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                c.pixel(px + dx, py + dy)
        return c.text()


def render_multi(epicycles: list[dict], cols: int, rows: int, t: float, show_circles: bool) -> list[str]:
    """Draw every epicycle on one shared canvas, using the core's transform."""
    c = Braille(cols, rows)
    if not epicycles:
        return [""] * rows

    views = [EpicycleView(e, cols, rows) for e in epicycles]

    # Every part is outlined in full: with several small parts a sparse outline
    # reads as noise, and the whole point is to see where each part sits.
    for v in views:
        for i in range(v.path_n):
            x, y = v.path[i]
            c.pixel(int(x), int(y))

    # The circle chain belongs to the main shape, not to whichever part happens
    # to be biggest (that is often the neck).
    main = next((v for v in views if v.label.split("#")[0] in ("face", "body")), views[0])
    if show_circles:
        for sx, sy, r in main.chain(t)[:10]:
            c.ring(sx, sy, r, samples=128, stride=2)

    # Trail: animate the pen around the main shape so the motion is legible.
    upto = int(main.path_n * (t % 1.0))
    for v in views:
        if v is main:
            limit = max(1, upto)
        else:
            limit = v.path_n
        for i in range(limit):
            x, y = v.path[i]
            c.pixel(int(x), int(y))

    v = main
    px, py = v.to_screen(v.sample(t % 1.0))
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            c.pixel(px + dx, py + dy)

    return c.text()


# --------------------------------------------------------------------------
# Shared state
# --------------------------------------------------------------------------


class State:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.frame: np.ndarray | None = None
        self.data: dict | None = None
        self.mask: np.ndarray | None = None
        self.captured_small: np.ndarray | None = None
        self.captured_full: np.ndarray | None = None
        self.error: str | None = None
        self.analyze_ms: float = 0.0
        self.camera_fps: float = 0.0
        self.frame_id: int = 0
        self.analyzed_id: int = -1
        self.stop = False
        self.busy = False
        self.captures: int = 0
        # presentation controls (main thread only, but keep them together)
        self.t = 0.0
        self.paused = False
        self.show_circles = True
        self.speed = 1.0 / 6.0  # cycles per second
        self.zoom = 1.0
        self.view: EpicycleView | None = None
        self.view_key: tuple[int, int, int] | None = None

    def set_frame(self, frame: np.ndarray) -> None:
        with self.lock:
            self.frame = frame
            self.frame_id += 1

    def snapshot(self) -> tuple[np.ndarray | None, int]:
        with self.lock:
            return self.frame, self.frame_id

    def set_data(self, data: dict, elapsed_ms: float) -> None:
        with self.lock:
            self.data = data
            self.error = None
            self.analyze_ms = elapsed_ms
            self.analyzed_id = self.frame_id

    def set_error(self, message: str, elapsed_ms: float) -> None:
        with self.lock:
            self.error = message
            self.analyze_ms = elapsed_ms

    def run_capture(self, opts, cli: str, workdir: Path) -> None:
        """Kick off a capture+pipeline run on a worker thread."""
        if self.busy:
            return
        threading.Thread(
            target=capture_and_analyze,
            args=(self, opts, cli, workdir),
            daemon=True,
        ).start()


# --------------------------------------------------------------------------
# CLI location & analysis worker
# --------------------------------------------------------------------------


def find_cli() -> str:
    env = os.environ.get("IMG2CYCLE_BIN")
    if env:
        return env
    root = Path(__file__).resolve().parents[1]
    for candidate in (
        root / "target" / "release" / "img2cycle",
        root / "target" / "debug" / "img2cycle",
    ):
        if candidate.exists():
            return str(candidate)
    found = shutil.which("img2cycle")
    if found:
        return found
    return "img2cycle"


def prepare_for_core(frame: np.ndarray, size: int) -> np.ndarray:
    """Centre-crop to a square and downscale before handing to the core.

    `size` is the analysis resolution: bigger keeps more detail in the contour
    but costs more in the core. 512 keeps small camera features intact.
    """
    crop = center_square(frame, 1.0)
    if crop.shape[0] == size:
        return crop
    interp = cv2.INTER_AREA if crop.shape[0] > size else cv2.INTER_CUBIC
    return cv2.resize(crop, (size, size), interpolation=interp)


def run_core(image_path: Path, opts: argparse.Namespace, cli: str) -> tuple[dict | None, str | None, float]:
    """Run the pipeline once and parse its JSON."""
    start = time.perf_counter()
    cmd = [cli, str(image_path), "--points", str(opts.points)]
    if opts.top:
        cmd += ["--top", str(opts.top)]
    if opts.threshold is not None:
        cmd += ["--threshold", str(opts.threshold)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    except FileNotFoundError:
        return None, f"core binary not found: {cli}", (time.perf_counter() - start) * 1000
    except subprocess.TimeoutExpired:
        return None, "core timed out", (time.perf_counter() - start) * 1000

    elapsed = (time.perf_counter() - start) * 1000
    if proc.returncode != 0:
        lines = (proc.stderr or proc.stdout).strip().splitlines()
        return None, lines[-1] if lines else f"core exited with {proc.returncode}", elapsed
    try:
        return json.loads(proc.stdout), None, elapsed
    except json.JSONDecodeError as exc:
        return None, f"invalid core output: {exc}", elapsed


def capture_and_analyze(
    state: "State", opts: argparse.Namespace, cli: str, workdir: Path
) -> None:
    """One full capture -> pipeline -> results cycle (not a continuous loop)."""
    if state.busy:
        return
    state.busy = True
    try:
        frame, _ = state.snapshot()
        if frame is None:
            state.set_error("no camera frame yet", 0.0)
            return

        workdir.mkdir(parents=True, exist_ok=True)
        input_png = workdir / "capture_input.png"
        mask_png = workdir / "capture_mask.png"
        small = prepare_for_core(frame, opts.analysis_size)
        if not cv2.imwrite(str(input_png), small):
            state.set_error("failed to write capture", 0.0)
            return

        # Store the exact image that was sent to the pipeline, so the camera
        # pane can show "what was analysed" instead of a moving live feed.
        with state.lock:
            state.captured_small = small
            state.captured_full = frame.copy()

        cmd = [cli, str(input_png), "--points", str(opts.points), "--mask", str(mask_png)]
        if opts.top:
            cmd += ["--top", str(opts.top)]
        if opts.threshold is not None:
            cmd += ["--threshold", str(opts.threshold)]
        if opts.segment_model:
            cmd += [
                "--segment-model",
                str(opts.segment_model),
                "--segment-threshold",
                str(opts.segment_threshold),
            ]
        if opts.face_model:
            cmd += ["--face-model", str(opts.face_model)]
            if opts.parts_main:
                cmd += ["--parts-main"]

        start = time.perf_counter()
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        except FileNotFoundError:
            state.set_error(f"core binary not found: {cli}", 0.0)
            return
        except subprocess.TimeoutExpired:
            state.set_error("core timed out", 0.0)
            return
        elapsed = (time.perf_counter() - start) * 1000

        if proc.returncode != 0:
            lines = (proc.stderr or proc.stdout).strip().splitlines()
            state.set_error(lines[-1] if lines else f"core exited with {proc.returncode}", elapsed)
            return

        mask = cv2.imread(str(mask_png), cv2.IMREAD_GRAYSCALE)
        data = json.loads(proc.stdout)
        with state.lock:
            state.data = data
            state.mask = mask
            state.error = None
            state.analyze_ms = elapsed
            state.frame_id += 1
            state.analyzed_id = state.frame_id
        state.t = 0.0
        state.paused = False
    finally:
        state.busy = False


def camera_loop(state: State, source: str) -> None:
    if source != "camera":
        img = cv2.imread(source)
        if img is None:
            state.set_error(f"cannot read image: {source}", 0.0)
            return
        state.set_frame(img)
        return

    cap = cv2.VideoCapture(0, cv2.CAP_V4L2 if sys.platform.startswith("linux") else cv2.CAP_ANY)
    if not cap.isOpened():
        state.set_error("cannot open camera 0 — try --source image.png", 0.0)
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    last = time.perf_counter()
    while not state.stop:
        ok, frame = cap.read()
        if not ok:
            time.sleep(0.05)
            continue
        state.set_frame(frame)
        now = time.perf_counter()
        dt = now - last
        if dt > 0:
            state.camera_fps = 0.9 * state.camera_fps + 0.1 * (1.0 / dt)
        last = now
    cap.release()


# --------------------------------------------------------------------------
# Keyboard
# --------------------------------------------------------------------------


class KeyReader:
    """Minimal non-blocking single-key reader for POSIX terminals."""

    def __init__(self) -> None:
        self.enabled = sys.stdin.isatty()
        self._fd = sys.stdin.fileno() if self.enabled else None
        self._saved = None

    def __enter__(self) -> "KeyReader":
        if self.enabled:
            import termios
            import tty

            self._saved = termios.tcgetattr(self._fd)
            tty.setcbreak(self._fd)
        return self

    def __exit__(self, *exc) -> None:
        if self.enabled and self._saved is not None:
            import termios

            termios.tcsetattr(self._fd, termios.TCSADRAIN, self._saved)

    def poll(self) -> str | None:
        if not self.enabled:
            return None
        ready, _, _ = select.select([self._fd], [], [], 0)
        if not ready:
            return None
        try:
            return os.read(self._fd, 1).decode("utf-8", "ignore")
        except OSError:
            return None


# --------------------------------------------------------------------------
# Rendering the screen
# --------------------------------------------------------------------------


def render_mask(mask: np.ndarray | None, cols: int, rows: int) -> list[str]:
    c = Braille(cols, rows)
    if mask is None:
        return [" no mask yet"] + [""] * (rows - 1)
    h, w = mask.shape[:2]
    side = min(h, w)
    y0 = (h - side) // 2
    x0 = (w - side) // 2
    crop = mask[y0 : y0 + side, x0 : x0 + side]
    small = cv2.resize(crop, (c.px_w, c.px_h), interpolation=cv2.INTER_AREA)
    # A binary mask peaks at 255; a class/label map peaks far lower (e.g. 18).
    # Scale labels up so every part stays visible instead of turning black.
    if small.max() <= 32:
        small = np.where(small > 0, 255, 0).astype(np.uint8)
    c.fill_mask(small > 127)
    return c.text()


def build_screen(
    state: State,
    console_w: int,
    console_h: int,
    camera_lines: list[str],
    mask_lines: list[str],
    result_lines: list[str],
) -> Group:
    status_h = 3
    pane_h = max(4, console_h - status_h)
    third = max(16, console_w // 3)
    widths = (third, third, max(10, console_w - third * 2))

    with state.lock:
        data = state.data
        err = state.error
        analyze_ms = state.analyze_ms
        captures = state.captures

    epi = data["epicycles"][0] if data and data.get("epicycles") else None
    if epi:
        count = len(data["epicycles"])
        labels = ", ".join(
            (e.get("label") or "body").split("#")[0] for e in data["epicycles"][:4]
        )
        if count > 4:
            labels += ", …"
        right_title = f"EPICYCLES  n={count}  {labels}"
    else:
        right_title = "EPICYCLES"

    table = Table.grid(expand=False, padding=0)
    for w in widths:
        table.add_column(width=w)

    def pane(lines: list[str], title: str, width: int) -> Panel:
        body = Text("\n".join(lines), no_wrap=True, overflow="crop")
        return Panel(
            body,
            title=title,
            title_align="left",
            box=box.SQUARE,
            width=width,
            height=pane_h,
            padding=(0, 1),
            border_style="grey37",
        )

    table.add_row(
        pane(camera_lines, "1  CAPTURED", widths[0]),
        pane(mask_lines, "2  FOREGROUND", widths[1]),
        pane(result_lines, right_title, widths[2]),
    )

    if err:
        status = Text(f" ⚠ {err}   [space] capture  [q]uit", style="red",
                      no_wrap=True, overflow="crop")
    elif epi:
        dom = epi["terms"][0] if epi["terms"] else {"freq": 0, "amp": 0.0}
        paused = "PAUSED " if state.paused else ""
        circles = "on" if state.show_circles else "off"
        left = (
            f" {paused}t={state.t % 1.0:.3f}  {state.speed * 6:.1f}x  "
            f"f{dom['freq']:+d} a={dom['amp']:.2f}  "
            f"pipe={analyze_ms:4.0f}ms  circ={circles}  z{state.zoom:.2f}x"
        )
        keys = "  [space]capture [q]uit [c]ircles [r]restart [+/-]speed [[/]]zoom"
        status = Text(left, style="grey70", no_wrap=True, overflow="crop")
        if console_w > len(left) + len(keys) + 6:
            status.append(keys, style="grey37")
    else:
        status = Text(" press [space] to capture a frame and run the pipeline", style="grey70",
                      no_wrap=True, overflow="crop")

    hint = Text(
        " img2cycle · capture -> pipeline -> epicycles · core: Rust",
        style="grey37",
        no_wrap=True,
        overflow="crop",
    )
    return Group(table, status, hint)


def render_once(state: State, console: Console, opts: argparse.Namespace) -> Group:
    width = console.width
    height = console.height
    pane_h = max(4, height - 3)
    third = max(16, width // 3)
    widths = (third, third, max(10, width - third * 2))
    pane_rows = max(1, pane_h - 2)

    with state.lock:
        data = state.data
        mask = state.mask
        captured = state.captured_small
        analyzed_id = state.analyzed_id
        busy = state.busy

    # The left pane always shows the exact frame the pipeline consumed.
    source = captured if captured is not None else state.snapshot()[0]
    cam = render_camera(source, max(1, widths[0] - 4), pane_rows, zoom=state.zoom)
    msk = render_mask(mask, max(1, widths[1] - 4), pane_rows)

    if data and data.get("epicycles"):
        cols = max(1, widths[2] - 4)
        res = render_multi(data["epicycles"], cols, pane_rows, state.t, state.show_circles)
    else:
        msg = " running pipeline…" if busy else " no result yet"
        res = [msg] + [""] * (pane_rows - 1)
    return build_screen(state, width, height, cam, msk, res)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="img2cycle terminal test bench")
    p.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    p.add_argument("--source", help="image/video file instead of a camera")
    p.add_argument("--points", type=int, default=512, help="FFT samples for the core")
    p.add_argument("--top", type=int, default=64, help="keep only K terms (core --top)")
    p.add_argument("--threshold", type=int, default=None, help="explicit threshold 0-255")
    p.add_argument("--analysis-size", type=int, default=512,
                   help="square resolution handed to the core (more = more detail)")
    p.add_argument("--capture-timeout", type=float, default=15.0,
                   help="seconds to wait for a fresh camera frame before capture")
    p.add_argument("--segment-model", default=None,
                   help="ONNX saliency model (e.g. u2netp.onnx); Otsu when omitted")
    p.add_argument("--segment-threshold", type=float, default=0.5,
                   help="saliency threshold for --segment-model (0..1)")
    p.add_argument("--face-model", default=None,
                   help="BiSeNet ONNX face parser: one epicycle per face part")
    p.add_argument("--parts-main", action="store_true",
                   help="only the main face parts (eyes, brows, nose, mouth, lips)")
    p.add_argument("--auto-every", type=float, default=0.0,
                   help="re-run the pipeline every N seconds automatically (0 = off)")
    p.add_argument("--fps", type=float, default=20.0, help="screen refresh rate")
    p.add_argument("--once", action="store_true", help="render a single frame and exit")
    p.add_argument("--width", type=int, default=None, help="force console width")
    p.add_argument("--height", type=int, default=None, help="force console height")
    return p.parse_args()


def main() -> int:
    opts = parse_args()
    cli = find_cli()
    workdir = Path(tempfile.gettempdir()) / "opencode" / "img2cycle"

    console = Console(width=opts.width, height=opts.height, force_terminal=not opts.once)
    state = State()

    source = opts.source or "camera"
    threading.Thread(target=camera_loop, args=(state, source), daemon=True).start()

    # Wait for a first frame, then run the pipeline once explicitly. This is a
    # capture-based flow, not a continuous stream.
    deadline = time.time() + opts.capture_timeout
    while time.time() < deadline:
        if state.snapshot()[0] is not None:
            break
        time.sleep(0.05)

    capture_and_analyze(state, opts, cli, workdir)

    if opts.once:
        state.stop = True
        console.print(render_once(state, console, opts))
        return 0

    frame_dt = 1.0 / max(1.0, opts.fps)
    last_auto = time.perf_counter()
    with KeyReader() as keys:
        with Live(
            render_once(state, console, opts),
            console=console,
            screen=True,
            auto_refresh=False,
            transient=False,
        ) as live:
            last = time.perf_counter()
            while True:
                key = keys.poll()
                if key in ("q", "\x1b", "\x03"):
                    break
                if key == " ":
                    # Capture a new frame and re-run the whole pipeline.
                    state.run_capture(opts, cli, workdir)
                elif key == "c":
                    state.show_circles = not state.show_circles
                elif key == "r":
                    state.t = 0.0
                elif key == "p":
                    state.paused = not state.paused
                elif key in ("+", "="):
                    state.speed = min(1.5, state.speed * 1.5)
                elif key in ("-", "_"):
                    state.speed = max(1.0 / 60.0, state.speed / 1.5)
                elif key in ("]", "z"):
                    state.zoom = min(4.0, state.zoom * 1.25)
                elif key in ("[", "Z"):
                    state.zoom = max(1.0, state.zoom / 1.25)

                now = time.perf_counter()
                if opts.auto_every > 0 and now - last_auto >= opts.auto_every:
                    last_auto = now
                    state.run_capture(opts, cli, workdir)

                dt = now - last
                last = now
                if not state.paused:
                    state.t = (state.t + dt * state.speed) % 1.0

                if dt < frame_dt:
                    time.sleep(frame_dt - dt)

                live.update(render_once(state, console, opts), refresh=True)

    state.stop = True
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(0)
