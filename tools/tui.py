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
    """Pre-computed screen-space geometry for one `Epicycle` payload."""

    def __init__(self, epi: dict, cols: int, rows: int) -> None:
        self.epi = epi
        self.center = (float(epi["center"]["re"]), float(epi["center"]["im"]))
        self.terms = [
            (int(t["freq"]), float(t["amp"]), float(t["phase"])) for t in epi["terms"]
        ]
        self.cols = cols
        self.rows = rows
        self.px_w = cols * 2
        self.px_h = rows * 4
        self.ox = self.px_w / 2.0
        self.oy = self.px_h / 2.0
        self.scale = min(self.px_w, self.px_h) * 0.46

        # Sample the path densely enough that neighbouring samples are sub-dot:
        # a dot is ~1px, so one sample per dot of circumference preserves every
        # wiggle the canvas can physically show.
        circumference = 2.0 * np.pi * min(self.px_w, self.px_h) * 0.46
        self.path_n = int(max(720, min(6000, circumference * 1.6)))
        self.path = np.array(
            [self.to_screen(self.sample(i / self.path_n)) for i in range(self.path_n)],
            dtype=np.int32,
        )

    def to_screen(self, z: tuple[float, float]) -> tuple[int, int]:
        # Screen y grows downward, the canonical plane's imaginary axis grows up.
        return (
            int(round(self.ox + z[0] * self.scale)),
            int(round(self.oy - z[1] * self.scale)),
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
            sx = self.ox + cx * self.scale
            sy = self.oy - cy * self.scale
            out.append((sx, sy, amp * self.scale))
            cx += amp * np.cos(a)
            cy += amp * np.sin(a)
        return out

    def render(self, t: float, show_circles: bool, max_circles: int = 10) -> list[str]:
        c = Braille(self.cols, self.rows)

        # Full reconstructed figure, drawn as a sparse ghost.
        for i in range(0, self.path_n, 3):
            x, y = self.path[i]
            c.pixel(int(x), int(y))

        if show_circles:
            for sx, sy, r in self.chain(t)[:max_circles]:
                c.ring(sx, sy, r, samples=128, stride=2)

        # Trail drawn so far, dense (every sample).
        upto = int(self.path_n * (t % 1.0))
        for i in range(max(1, upto)):
            x, y = self.path[i]
            c.pixel(int(x), int(y))

        # Pen: the tip of the last circle.
        px, py = self.to_screen(self.sample(t % 1.0))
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
        self.view: EpicycleView | None = None
        self.error: str | None = None
        self.analyze_ms: float = 0.0
        self.camera_fps: float = 0.0
        self.frame_id: int = 0
        self.analyzed_id: int = -1
        self.stop = False
        self.reanalyze = False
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
    but costs more in the core. 320–512 is a good trade-off for live camera.
    """
    crop = center_square(frame, 1.0)
    if crop.shape[0] == size:
        return crop
    interp = cv2.INTER_AREA if crop.shape[0] > size else cv2.INTER_CUBIC
    return cv2.resize(crop, (size, size), interpolation=interp)


def analyze(frame: np.ndarray, opts: argparse.Namespace, cli: str, tmp: Path) -> tuple[dict | None, str | None, float]:
    start = time.perf_counter()
    small = prepare_for_core(frame, opts.analysis_size)
    tmp.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(tmp), small):
        return None, "failed to write temporary frame", 0.0

    cmd = [cli, str(tmp), "--points", str(opts.points)]
    if opts.top:
        cmd += ["--top", str(opts.top)]
    if opts.threshold is not None:
        cmd += ["--threshold", str(opts.threshold)]

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    except FileNotFoundError:
        return None, f"core binary not found: {cli}", (time.perf_counter() - start) * 1000
    except subprocess.TimeoutExpired:
        return None, "core timed out", (time.perf_counter() - start) * 1000

    elapsed = (time.perf_counter() - start) * 1000
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout).strip().splitlines()
        return None, msg[-1] if msg else f"core exited with {proc.returncode}", elapsed
    try:
        return json.loads(proc.stdout), None, elapsed
    except json.JSONDecodeError as exc:
        return None, f"invalid core output: {exc}", elapsed


def analysis_loop(state: State, opts: argparse.Namespace, cli: str, tmp: Path) -> None:
    interval = 1.0 / max(0.2, opts.analysis_fps)
    while not state.stop:
        frame, fid = state.snapshot()
        if frame is None:
            time.sleep(0.05)
            continue
        if fid == state.analyzed_id and not state.reanalyze:
            time.sleep(0.02)
            continue
        state.reanalyze = False
        data, err, ms = analyze(frame, opts, cli, tmp)
        if data is not None:
            state.set_data(data, ms)
        else:
            state.set_error(err or "unknown error", ms)
        sleep = interval - ms / 1000.0
        if sleep > 0:
            time.sleep(sleep)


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


def build_screen(
    state: State,
    console_w: int,
    console_h: int,
    camera_lines: list[str],
    result_lines: list[str],
) -> Group:
    status_h = 3
    pane_h = max(4, console_h - status_h)
    left_w = max(20, console_w // 2)
    right_w = max(20, console_w - left_w)

    with state.lock:
        data = state.data
        err = state.error
        analyze_ms = state.analyze_ms
        fps = state.camera_fps

    epi = data["epicycles"][0] if data and data.get("epicycles") else None
    if epi:
        dom = epi["terms"][0] if epi["terms"] else {"freq": 0, "amp": 0.0}
        right_title = (
            f"EPICYCLES  terms={len(epi['terms'])}  err={epi['reconstruction_error']:.1e}  "
            f"len={epi['path_length']:.2f}"
        )
    else:
        right_title = "EPICYCLES"

    table = Table.grid(expand=False, padding=0)
    table.add_column(width=left_w)
    table.add_column(width=right_w)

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
        pane(camera_lines, f"CAMERA  {fps:4.1f} fps", left_w),
        pane(result_lines, right_title, right_w),
    )

    if err:
        status = Text(f" ⚠ {err}", style="red", no_wrap=True, overflow="crop")
    elif epi:
        dom = epi["terms"][0] if epi["terms"] else {"freq": 0, "amp": 0.0}
        paused = "PAUSED " if state.paused else ""
        circles = "on" if state.show_circles else "off"
        left = (
            f" {paused}t={state.t % 1.0:.3f}  {state.speed * 6:.1f}x  "
            f"f{dom['freq']:+d} a={dom['amp']:.2f}  "
            f"{analyze_ms:4.0f}ms  circ={circles}  z{state.zoom:.2f}x"
        )
        keys = " [q]uit [c]ircles [sp]pause [+/-]speed [[/]]zoom [r]estart"
        status = Text(left, style="grey70", no_wrap=True, overflow="crop")
        if console_w > len(left) + len(keys) + 6:
            status.append(keys, style="grey37")
    else:
        status = Text(" waiting for the core…  [q]uit", style="grey70", no_wrap=True, overflow="crop")

    hint = Text(
        " img2cycle · core: Rust · view: Python",
        style="grey37",
        no_wrap=True,
        overflow="crop",
    )
    return Group(table, status, hint)


def render_once(state: State, console: Console, opts: argparse.Namespace) -> Group:
    width = console.width
    height = console.height
    pane_h = max(4, height - 3)
    left_w = max(20, width // 2)
    # panel padding is (0,1) => 2 columns of horizontal padding + 2 border cols
    camera_cols = max(1, left_w - 4)
    right_cols = max(1, width - left_w - 4)
    pane_rows = max(1, pane_h - 2)

    frame, _ = state.snapshot()
    with state.lock:
        data = state.data
        analyzed_id = state.analyzed_id

    cam = render_camera(frame, camera_cols, pane_rows, zoom=state.zoom)
    if data and data.get("epicycles"):
        key = (analyzed_id, right_cols, pane_rows)
        if state.view_key != key or state.view is None:
            state.view = EpicycleView(data["epicycles"][0], right_cols, pane_rows)
            state.view_key = key
        res = state.view.render(state.t, state.show_circles)
    else:
        res = [" no epicycle data"] + [""] * (pane_rows - 1)
    return build_screen(state, width, height, cam, res)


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
    p.add_argument(
        "--analysis-size",
        type=int,
        default=512,
        help="square resolution sent to the core (more = more detail)",
    )
    p.add_argument("--analysis-fps", type=float, default=2.0, help="core runs per second")
    p.add_argument("--fps", type=float, default=20.0, help="screen refresh rate")
    p.add_argument("--once", action="store_true", help="render a single frame and exit")
    p.add_argument("--width", type=int, default=None, help="force console width")
    p.add_argument("--height", type=int, default=None, help="force console height")
    return p.parse_args()


def main() -> int:
    opts = parse_args()
    cli = find_cli()
    tmp = Path(tempfile.gettempdir()) / "opencode" / "img2cycle" / "tui_frame.png"

    console = Console(width=opts.width, height=opts.height, force_terminal=not opts.once)
    state = State()

    source = opts.source or "camera"
    threading.Thread(target=camera_loop, args=(state, source), daemon=True).start()
    threading.Thread(target=analysis_loop, args=(state, opts, cli, tmp), daemon=True).start()

    # Give the first analysis a chance to land before drawing.
    deadline = time.time() + 15
    while time.time() < deadline:
        with state.lock:
            if state.data is not None or state.error is not None:
                break
        time.sleep(0.05)

    if opts.once:
        state.stop = True
        screen = render_once(state, console, opts)
        console.print(screen)
        return 0
    frame_dt = 1.0 / max(1.0, opts.fps)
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
                    state.paused = not state.paused
                elif key == "c":
                    state.show_circles = not state.show_circles
                elif key == "r":
                    state.t = 0.0
                elif key == "a":
                    state.reanalyze = True
                elif key in ("+", "="):
                    state.speed = min(1.5, state.speed * 1.5)
                elif key in ("-", "_"):
                    state.speed = max(1.0 / 60.0, state.speed / 1.5)
                elif key in ("]", "z"):
                    state.zoom = min(4.0, state.zoom * 1.25)
                elif key in ("[", "Z"):
                    state.zoom = max(1.0, state.zoom / 1.25)

                now = time.perf_counter()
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
