"""Fast screen capture for SkyDiver.

Captures the primary monitor with ``mss``, resizes it to 1280x720 for low
latency, draws a bright crosshair + coordinate label at the live cursor
position (so the vision model can see exactly where the pointer is), and
encodes the result to a base64 JPEG.

Coordinate contract: the model only ever sees/returns 1280x720 coordinates.
Use ``model_to_native`` / ``scale_box_to_native`` to convert its answers back
to native pixels for the executor and the highlight overlay.
"""

from __future__ import annotations

import base64
import ctypes
import io
import logging
import sys
from dataclasses import dataclass

import mss
from PIL import Image, ImageDraw

from prompts import MODEL_HEIGHT, MODEL_WIDTH

log = logging.getLogger(__name__)


def _ensure_dpi_aware() -> None:
    """Ask Windows for per-monitor DPI awareness (idempotent, best-effort).

    ``main.py`` does this first; doing it here too makes ``vision`` correct
    when imported standalone (scripts/tests), where otherwise Windows would
    virtualize coordinates and mss/pyautogui would disagree. Beyond this
    point (after display init) the call simply fails and is ignored.
    """
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


_ensure_dpi_aware()


@dataclass(frozen=True)
class ScreenFrame:
    """One captured frame plus everything the agent needs to interpret it."""

    jpeg_bytes: bytes
    image_b64: str
    native_width: int
    native_height: int
    cursor_native_x: int
    cursor_native_y: int
    cursor_model_x: int
    cursor_model_y: int
    monitor: dict  # raw mss monitor dict (left/top/width/height)

    @property
    def screen_info(self) -> dict:
        return {
            "native_width": self.native_width,
            "native_height": self.native_height,
            "cursor_native_x": self.cursor_native_x,
            "cursor_native_y": self.cursor_native_y,
            "cursor_model_x": self.cursor_model_x,
            "cursor_model_y": self.cursor_model_y,
        }


def get_cursor_pos() -> tuple[int, int]:
    """Current cursor position in native screen pixels."""
    try:
        import pyautogui

        pos = pyautogui.position()
        return int(pos.x), int(pos.y)
    except Exception:  # pragma: no cover - fallback if pyautogui unavailable
        if not hasattr(ctypes, "windll"):
            raise RuntimeError("pyautogui unavailable and no Win32 cursor API on this platform")

        class _Point(ctypes.Structure):
            _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

        pt = _Point()
        ctypes.windll.user32.GetCursorPos(ctypes.byref(pt))  # type: ignore[attr-defined]
        return int(pt.x), int(pt.y)


def model_to_native(x: float, y: float, native_width: int, native_height: int) -> tuple[int, int]:
    """Convert a 1280x720 model coordinate to native screen pixels (clamped)."""
    nx = int(round(x * native_width / MODEL_WIDTH))
    ny = int(round(y * native_height / MODEL_HEIGHT))
    nx = max(0, min(native_width - 1, nx))
    ny = max(0, min(native_height - 1, ny))
    return nx, ny


def native_to_model(x: float, y: float, native_width: int, native_height: int) -> tuple[int, int]:
    mx = int(round(x * MODEL_WIDTH / max(1, native_width)))
    my = int(round(y * MODEL_HEIGHT / max(1, native_height)))
    return max(0, min(MODEL_WIDTH - 1, mx)), max(0, min(MODEL_HEIGHT - 1, my))


def scale_box_to_native(box, native_width: int, native_height: int) -> list[int] | None:
    """Convert a model-space [x1, y1, x2, y2] box to native pixels, or None if invalid."""
    if not box or len(box) != 4:
        return None
    try:
        x1, y1, x2, y2 = (float(v) for v in box)
    except (TypeError, ValueError):
        return None
    if x2 <= x1 or y2 <= y1:
        return None
    left, top = model_to_native(x1, y1, native_width, native_height)
    right, bottom = model_to_native(x2, y2, native_width, native_height)
    if right <= left or bottom <= top:
        return None
    return [left, top, right, bottom]


def _draw_cursor_marker(img: Image.Image, mx: int, my: int) -> None:
    """Draw a high-visibility crosshair + label at model-space (mx, my)."""
    draw = ImageDraw.Draw(img)
    ring = (0, 229, 255)    # bright cyan ring
    core = (255, 45, 149)   # magenta core — visible on almost any background
    r = 11
    draw.ellipse([mx - r, my - r, mx + r, my + r], outline=ring, width=3)
    draw.ellipse([mx - 3, my - 3, mx + 3, my + 3], fill=core)
    draw.line([mx - r - 7, my, mx - r + 2, my], fill=ring, width=3)
    draw.line([mx + r - 2, my, mx + r + 7, my], fill=ring, width=3)
    draw.line([mx, my - r - 7, mx, my - r + 2], fill=ring, width=3)
    draw.line([mx, my + r - 2, mx, my + r + 7], fill=ring, width=3)

    label = f"cursor ({mx},{my})"
    tx, ty = mx + 14, my + 12
    if tx + 105 > MODEL_WIDTH:  # keep the label on-screen near the right edge
        tx = max(2, mx - 112)
    if ty + 16 > MODEL_HEIGHT:
        ty = max(2, my - 26)
    bbox = draw.textbbox((tx, ty), label)
    draw.rectangle([bbox[0] - 3, bbox[1] - 2, bbox[2] + 3, bbox[3] + 2], fill=(0, 0, 0))
    draw.text((tx, ty), label, fill=(0, 229, 255))


def capture_screen(jpeg_quality: int = 75) -> ScreenFrame:
    """Capture the primary monitor, annotate the cursor, resize, and encode.

    The monitor's ``left``/``top`` offset is honoured so coordinates stay
    correct on multi-monitor setups where the primary is not at (0, 0).
    """
    # Re-use mss context locally.
    with mss.mss() as sct:
        monitor = sct.monitors[1]  # 0 = all monitors, 1 = primary
        shot = sct.grab(monitor)

    native_w, native_h = int(monitor["width"]), int(monitor["height"])
    img = Image.frombytes("RGB", (shot.width, shot.height), shot.rgb)

    cursor_x, cursor_y = get_cursor_pos()
    # mss/pyautogui both report absolute desktop coordinates; subtract the
    # monitor origin so scaling math is relative to this monitor.
    rel_x, rel_y = cursor_x - int(monitor["left"]), cursor_y - int(monitor["top"])
    rel_x = max(0, min(native_w - 1, rel_x))
    rel_y = max(0, min(native_h - 1, rel_y))
    model_x, model_y = native_to_model(rel_x, rel_y, native_w, native_h)

    resized = img.resize((MODEL_WIDTH, MODEL_HEIGHT), Image.LANCZOS)
    _draw_cursor_marker(resized, model_x, model_y)

    buf = io.BytesIO()
    resized.save(buf, format="JPEG", quality=jpeg_quality)
    jpeg = buf.getvalue()
    return ScreenFrame(
        jpeg_bytes=jpeg,
        image_b64=base64.b64encode(jpeg).decode("ascii"),
        native_width=native_w,
        native_height=native_h,
        cursor_native_x=int(cursor_x),
        cursor_native_y=int(cursor_y),
        cursor_model_x=model_x,
        cursor_model_y=model_y,
        monitor=dict(monitor),
    )
