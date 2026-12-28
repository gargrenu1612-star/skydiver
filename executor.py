"""Safe OS execution for SkyDiver.

Wraps ``pyautogui`` (mouse/keyboard) and ``pynput`` (unicode typing +
hardware-yield listeners). All model coordinates arrive in 1280x720 space
and are scaled back to native resolution here. Movement is smooth (animated),
and ``pyautogui.FAILSAFE`` is enabled: slamming the mouse into the top-left
corner aborts the current action with ``pyautogui.FailSafeException``.

YieldMonitor implements the "instant hardware yield" failsafe:
- user physically moves the mouse >30px while the agent is not moving it, or
- user presses Esc twice within 1 second
both invoke the callback (wired to stop the agent loop immediately).
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque

import pyautogui
from pynput import keyboard, mouse

from vision import model_to_native

log = logging.getLogger(__name__)

pyautogui.FAILSAFE = True   # mouse to top-left corner = emergency stop
pyautogui.PAUSE = 0         # we manage pacing ourselves (interruptible sleep)

# Keys the model may emit that pyautogui names differently.
_KEY_ALIASES = {
    "win": "winleft",
    "windows": "winleft",
    "super": "winleft",
    "cmd": "winleft",
    "command": "winleft",
    "option": "alt",
    "esc": "esc",
    "escape": "esc",
    "return": "enter",
}

VALID_ACTION_TYPES = {
    "click", "double_click", "right_click", "move",
    "type", "hotkey", "scroll", "wait", "none",
}


def _normalize_keys(keys) -> list[str]:
    out: list[str] = []
    for k in keys or []:
        key = str(k).strip().lower()
        if not key:
            continue
        out.append(_KEY_ALIASES.get(key, key))
    return out


class Executor:
    """Executes one validated action dict at native resolution."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        # Set while the agent itself is moving the cursor, so YieldMonitor
        # can distinguish its own motion from the user's hand.
        self.agent_moving = threading.Event()
        self._kb = keyboard.Controller()

    # -- position helpers -------------------------------------------------
    def position(self) -> tuple[int, int]:
        p = pyautogui.position()
        return int(p.x), int(p.y)

    def to_native(self, x, y, native_w: int, native_h: int) -> tuple[int, int]:
        return model_to_native(float(x or 0), float(y or 0), native_w, native_h)

    # -- movement ---------------------------------------------------------
    def _move_smooth(self, nx: int, ny: int, duration: float) -> None:
        self.agent_moving.set()
        try:
            pyautogui.moveTo(nx, ny, duration=max(0.05, duration))
        finally:
            self.agent_moving.clear()

    # -- main entry point ---------------------------------------------------
    def execute(self, action: dict, native_w: int, native_h: int, speed: str = "fast",
                origin_x: int = 0, origin_y: int = 0, cancel_check=None) -> None:
        """Run a single action. Raises pyautogui.FailSafeException on failsafe trip.

        ``origin_x``/``origin_y`` is the captured monitor's top-left in
        absolute desktop coordinates (non-zero when the primary monitor is
        not at (0,0), e.g. a secondary screen sits to its left). Model
        coordinates scale to monitor-relative pixels, then the origin is
        added because pyautogui expects absolute coordinates.
        """
        atype = str(action.get("type", "none")).lower()
        if atype not in VALID_ACTION_TYPES:
            log.warning("Unknown action type %r — treating as none", atype)
            return
        duration = 0.35 if speed == "deliberate" else 0.08

        with self._lock:
            if atype in ("click", "double_click", "right_click", "move"):
                if not action.get("x") and not action.get("y"):
                    # A (0,0) click is never intentional (and (0,0) is the
                    # failsafe corner) — usually the model omitted coords.
                    log.warning("Skipping %s with no coordinates", atype)
                    return
                nx, ny = self.to_native(action.get("x", 0), action.get("y", 0), native_w, native_h)
                nx, ny = nx + origin_x, ny + origin_y
                self._move_smooth(nx, ny, duration)
                if atype == "click":
                    pyautogui.click(nx, ny)
                elif atype == "double_click":
                    pyautogui.doubleClick(nx, ny)
                elif atype == "right_click":
                    pyautogui.rightClick(nx, ny)

            elif atype == "type":
                text = str(action.get("text", ""))
                if text:
                    self.agent_moving.set()
                    try:
                        if text.isascii():
                            # Fast path for plain ASCII.
                            pyautogui.write(text, interval=0.008)
                        else:
                            # pynput handles unicode; pyautogui.write is ASCII-only.
                            self._kb.type(text)
                    except Exception:
                        log.warning("Type action failed, retrying via pynput", exc_info=True)
                        self._kb.type(text)
                    finally:
                        self.agent_moving.clear()

            elif atype == "hotkey":
                keys = _normalize_keys(action.get("keys", []))
                if keys:
                    self.agent_moving.set()
                    try:
                        if len(keys) == 1:
                            pyautogui.press(keys[0])
                        else:
                            pyautogui.hotkey(*keys)
                    except Exception:
                        # Unknown key name from the model shouldn't kill the task.
                        log.warning("Hotkey failed for keys=%s", keys, exc_info=True)
                    finally:
                        self.agent_moving.clear()

            elif atype == "scroll":
                amount = int(action.get("scroll_amount", 0) or 0)
                if amount == 0:
                    amount = -3  # sensible default: scroll down a little
                if action.get("x") or action.get("y"):
                    nx, ny = self.to_native(action.get("x", 0), action.get("y", 0), native_w, native_h)
                    self._move_smooth(nx + origin_x, ny + origin_y, duration)
                self.agent_moving.set()
                try:
                    pyautogui.scroll(amount)
                finally:
                    self.agent_moving.clear()

            elif atype == "wait":
                secs = 1.0
                text = str(action.get("text", "")).strip()
                if text:
                    try:
                        secs = max(0.1, min(3.0, float(text)))
                    except ValueError:
                        pass
                # Interruptible wait: poll the cancel check so Stop/redirect
                # don't have to wait out the full duration.
                waited = 0.0
                while waited < secs:
                    if cancel_check is not None and cancel_check():
                        break
                    chunk = min(0.05, secs - waited)
                    time.sleep(chunk)
                    waited += chunk

            # "none": deliberately do nothing.


class YieldMonitor:
    """Background pynput listeners that detect the user taking over.

    Fires ``on_yield(reason)`` when:
    - the mouse moves more than ``threshold_px`` while the agent is not
      actively moving it, or
    - Esc is pressed twice within 1 second.
    """

    def __init__(self, executor: Executor, on_yield, threshold_px: int = 30) -> None:
        self._executor = executor
        self._on_yield = on_yield
        self._threshold = threshold_px
        self._baseline: tuple[int, int] | None = None
        self._esc_times: deque[float] = deque(maxlen=4)
        self._mouse_listener = None
        self._kb_listener = None
        self._tripped = False  # debounce: one trip per agent run

    # -- baseline management (called by the agent around its own actions) --
    def reset_baseline(self, pos: tuple[int, int] | None = None) -> None:
        self._baseline = pos if pos is not None else self._executor.position()
        self._tripped = False
        self._esc_times.clear()

    def sync_baseline(self) -> None:
        self._baseline = self._executor.position()

    # -- listeners ----------------------------------------------------------
    def start(self) -> None:
        self.reset_baseline()
        self._mouse_listener = mouse.Listener(on_move=self._on_mouse_move)
        self._kb_listener = keyboard.Listener(on_press=self._on_key_press)
        self._mouse_listener.start()
        self._kb_listener.start()
        log.info("YieldMonitor started (mouse threshold %dpx, Esc x2 = yield)", self._threshold)

    def stop(self) -> None:
        for listener in (self._mouse_listener, self._kb_listener):
            if listener is not None:
                try:
                    listener.stop()
                except Exception:
                    log.debug("Listener stop failed", exc_info=True)
        self._mouse_listener = self._kb_listener = None

    # -- callbacks ------------------------------------------------------------
    def _trip(self, reason: str) -> None:
        if self._tripped:
            return
        self._tripped = True
        log.warning("Hardware yield: %s", reason)
        try:
            self._on_yield(reason)
        except Exception:
            log.exception("Yield callback failed")

    def _on_mouse_move(self, x: float, y: float) -> None:
        pos = (int(x), int(y))
        if self._executor.agent_moving.is_set():
            self._baseline = pos  # our own motion: just track it
            return
        if self._baseline is None:
            self._baseline = pos
            return
        dx, dy = pos[0] - self._baseline[0], pos[1] - self._baseline[1]
        if (dx * dx + dy * dy) ** 0.5 > self._threshold:
            self._baseline = pos
            self._trip("user moved the mouse")

    def _on_key_press(self, key) -> None:
        if key == keyboard.Key.esc:
            now = time.monotonic()
            self._esc_times.append(now)
            while self._esc_times and now - self._esc_times[0] > 1.0:
                self._esc_times.popleft()
            if len(self._esc_times) >= 2:
                self._esc_times.clear()
                self._trip("Esc pressed twice")
