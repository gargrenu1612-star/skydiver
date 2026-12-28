"""SkyDiver entry point: launches the HUD, agent, and global hotkeys.

Run:  python main.py
Diag: python main.py --check          (env/provider/capture check, no GUI)
      python main.py --probe-model    (--check + one read-only vision call)
Quit: Ctrl+Alt+Q, the HUD ✕ button, or Esc twice (pauses the agent; the
second Esc in a row while idle just shows "Paused — user took control").
"""

from __future__ import annotations

import argparse
import ctypes
import logging
import os
import sys
from pathlib import Path

# --- Windows DPI awareness FIRST -------------------------------------------
# Without this, Windows virtualizes coordinates for non-DPI-aware apps and
# mss captures / pyautogui actions disagree with the model's 1280x720 space.
# SetProcessDpiAwareness(2) = PER_MONITOR_AWARE. Must run before PyQt/mss
# initialise any display handling.
if sys.platform == "win32":
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:  # older Windows fallback
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass

# Make sibling imports (prompts, vision, ...) work from any CWD.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dotenv import load_dotenv

_project_env = Path(__file__).resolve().parent / ".env"
if _project_env.exists():
    load_dotenv(_project_env)
else:
    load_dotenv()  # fall back to a .env in the current directory

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("skydiver")


class _NullHUD:
    """No-op HUD stand-in so --probe-model can drive the agent without Qt."""

    def set_status(self, *a, **k): pass
    def show_confirm(self, *a, **k): pass
    def hide_confirm(self, *a, **k): pass
    def show_highlight(self, *a, **k): pass
    def hide_highlight(self, *a, **k): pass


def _run_check(probe_model: bool = False) -> int:
    """Diagnostics: imports, provider config, one real screen capture.

    With probe_model=True, also makes ONE read-only vision-model call
    (screenshot out, JSON back — no mouse/keyboard action is ever taken).
    Exit codes: 0 = all good, 1 = capture/import/model failure, 2 = no provider.
    """
    print(f"SkyDiver check — Python {sys.version.split()[0]} on {sys.platform}")
    try:
        from agent import SkyDiverAgent
        from executor import Executor
        from prompts import build_user_prompt
        from vision import capture_screen
    except Exception as exc:
        print(f"FAIL import: {exc}")
        return 1

    provider, model = SkyDiverAgent._select_provider()
    if provider == "none":
        print("provider: NONE — set GEMINI_API_KEY (or OPENAI_API_KEY / OLLAMA_BASE_URL) in .env")
    else:
        print(f"provider: {provider} (model={model})")

    try:
        Executor()  # constructs the pynput keyboard controller; no input sent
        frame = capture_screen()
    except Exception as exc:
        print(f"FAIL capture/executor: {exc}")
        return 1
    print(
        f"capture: native {frame.native_width}x{frame.native_height} -> 1280x720, "
        f"cursor native ({frame.cursor_native_x},{frame.cursor_native_y}) "
        f"model ({frame.cursor_model_x},{frame.cursor_model_y}), "
        f"jpeg {len(frame.jpeg_bytes) // 1024} KiB"
    )

    if provider == "none":
        return 2
    if not probe_model:
        print("OK (run with --probe-model for a live vision call)")
        return 0

    agent = SkyDiverAgent(_NullHUD(), Executor())
    prompt = build_user_prompt(
        "Describe what is on screen in one sentence. Do not request any action.",
        [],
        native_width=frame.native_width,
        native_height=frame.native_height,
        cursor_native_x=frame.cursor_native_x,
        cursor_native_y=frame.cursor_native_y,
        cursor_model_x=frame.cursor_model_x,
        cursor_model_y=frame.cursor_model_y,
        speed="fast",
    )
    try:
        result = agent._call_model(frame, prompt)
    except Exception as exc:
        print(f"FAIL model call: {exc}")
        return 1
    print(f"model reply: mode={result.get('mode')!r} thought={str(result.get('thought'))[:160]!r}")
    print("OK probe complete — no action was executed")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="SkyDiver desktop agent")
    parser.add_argument("--check", action="store_true",
                        help="diagnose imports/provider/capture, then exit (no GUI)")
    parser.add_argument("--probe-model", action="store_true",
                        help="--check plus one read-only live vision-model call")
    cli = parser.parse_args()
    if cli.check or cli.probe_model:
        return _run_check(probe_model=cli.probe_model)
    # Imports that touch the display happen after DPI awareness + logging.
    from PyQt6.QtCore import QMetaObject, Qt
    from PyQt6.QtWidgets import QApplication

    from agent import SkyDiverAgent
    from executor import Executor, YieldMonitor
    from hud import SkyDiverHUD

    app = QApplication(sys.argv)
    app.setApplicationName("SkyDiver")
    app.setStyle("Fusion")

    hud = SkyDiverHUD()
    executor = Executor()
    agent = SkyDiverAgent(hud, executor)
    agent.warmup()  # pre-connect provider in background so the first step is fast

    def _on_yield(reason: str) -> None:
        log.info("User takeover (%s) — halting agent", reason)
        agent.request_stop("Paused — user took control")

    yield_monitor = YieldMonitor(executor, _on_yield, threshold_px=30)
    agent.set_yield_monitor(yield_monitor)

    # --- HUD <-> agent wiring -------------------------------------------------
    hud.command_submitted.connect(agent.submit_goal)
    hud.stop_requested.connect(lambda: agent.request_stop("Stopped"))
    hud.speed_changed.connect(agent.set_speed)
    hud.confirm_decided.connect(agent.resolve_confirm)

    # --- global hotkeys ---------------------------------------------------------
    # Esc x2 + mouse takeover live in YieldMonitor (executor.py); here we add
    # quit (Ctrl+Alt+Q) and focus-HUD (Ctrl+Alt+H) hotkeys. The focus call is
    # marshalled to the GUI thread — pynput fires callbacks off-thread.
    hotkey_listener = None
    try:
        from pynput import keyboard

        def _focus_hud() -> None:
            QMetaObject.invokeMethod(
                hud, "focus_input", Qt.ConnectionType.QueuedConnection
            )

        hotkey_listener = keyboard.GlobalHotKeys(
            {
                "<ctrl>+<alt>+q": lambda: app.quit(),
                "<ctrl>+<alt>+h": _focus_hud,
            }
        )
        hotkey_listener.start()
    except Exception:
        log.warning("GlobalHotKeys unavailable; use the HUD ✕ to quit", exc_info=True)

    def _cleanup() -> None:
        agent.request_stop("Stopped")
        yield_monitor.stop()
        if hotkey_listener is not None:
            try:
                hotkey_listener.stop()
            except Exception:
                log.debug("GlobalHotKeys stop failed", exc_info=True)

    app.aboutToQuit.connect(_cleanup)

    yield_monitor.start()
    hud.show()
    hud.focus_input()

    if not (os.getenv("GEMINI_API_KEY") or os.getenv("OPENAI_API_KEY") or os.getenv("OLLAMA_BASE_URL")):
        hud.set_status("No API key — copy .env.example to .env, then restart", "idle")
        log.warning(
            "No vision provider configured. Copy .env.example to .env and set GEMINI_API_KEY."
        )
    else:
        hud.set_status("Ready — type a command or tap the mic", "idle")

    log.info("SkyDiver HUD running. Ctrl+Alt+Q quits, Ctrl+Alt+H focuses HUD; Esc x2 yields control.")
    return app.exec()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
