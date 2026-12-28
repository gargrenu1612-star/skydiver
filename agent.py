"""SkyDiver's threaded vision-think-act loop.

Each step: capture screen -> ask the vision model for one structured JSON
action -> dispatch by mode:
- execute : run the action, pause briefly, loop to verify the UI changed
- guide   : highlight the target element on screen, never touch the mouse
- confirm : show Approve/Cancel on the HUD and block until the user decides
- done    : task finished

Mid-task redirection: submitting a new goal while a task is running sets a
pending goal + redirect flag. The loop checks it after every blocking call
(LLM request, confirmation wait, pause) and pivots without ever executing a
stale action from the old goal. The previous goal and recent history are
carried into the new task's prompt so context is not lost.

Provider selection (first configured wins): Gemini -> OpenAI -> Ollama.
"""

from __future__ import annotations

import io
import json
import logging
import os
import threading

import pyautogui
from PIL import Image

from executor import Executor
from prompts import MODEL_HEIGHT, MODEL_WIDTH, SYSTEM_PROMPT, build_user_prompt
from vision import capture_screen, scale_box_to_native

log = logging.getLogger(__name__)

VALID_MODES = {"execute", "guide", "confirm", "done"}


def _extract_json(text: str) -> dict:
    """Parse a JSON object from model output, tolerating fences/prose."""
    text = (text or "").strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise
        return json.loads(text[start : end + 1])


def _clamp_action(raw) -> dict:
    """Coerce an untrusted model action dict into a safe, complete one."""
    action = raw if isinstance(raw, dict) else {}
    try:
        x = max(0, min(MODEL_WIDTH, int(float(action.get("x", 0) or 0))))
    except (TypeError, ValueError):
        x = 0
    try:
        y = max(0, min(MODEL_HEIGHT, int(float(action.get("y", 0) or 0))))
    except (TypeError, ValueError):
        y = 0
    try:
        scroll = int(action.get("scroll_amount", 0) or 0)
    except (TypeError, ValueError):
        scroll = 0
    keys = action.get("keys") or []
    if not isinstance(keys, list):
        keys = [str(keys)]
    return {
        "type": str(action.get("type") or "none").lower(),
        "x": x,
        "y": y,
        "text": str(action.get("text") or ""),
        "keys": [str(k) for k in keys],
        "scroll_amount": max(-50, min(50, scroll)),
    }


def _describe(action: dict) -> str:
    bits = [action["type"]]
    if action["type"] in ("click", "double_click", "right_click", "move", "scroll"):
        bits.append(f"@({action['x']},{action['y']})")
    if action["type"] == "type" and action["text"]:
        bits.append(f"text={action['text'][:40]!r}")
    if action["type"] == "hotkey" and action["keys"]:
        bits.append("+".join(action["keys"]))
    if action["type"] == "scroll":
        bits.append(f"amount={action['scroll_amount']}")
    return " ".join(bits)


def _frame_signature(frame) -> bytes:
    """Tiny grayscale fingerprint of a frame for change detection."""
    try:
        img = Image.open(io.BytesIO(frame.jpeg_bytes)).convert("L").resize((32, 18))
        return img.tobytes()
    except Exception:
        return b""


def _is_transient_model_error(exc: BaseException) -> bool:
    """True for API failures worth retrying (503 high-demand, 429, 5xx, timeouts)."""
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if isinstance(code, int) and code in (429, 500, 502, 503, 504):
        return True
    text = str(exc)
    return any(
        marker in text
        for marker in ("503", "429", "UNAVAILABLE", "high demand", "502", "504", "timed out", "timeout", "temporarily")
    )


def _mean_abs_diff(a: bytes, b: bytes) -> float:
    """Mean per-pixel difference of two signatures (0 = identical)."""
    if not a or len(a) != len(b):
        return 999.0
    return sum(abs(x - y) for x, y in zip(a, b)) / len(a)


class SkyDiverAgent:
    """Runs the loop on a background thread; talks to the HUD via callbacks.

    ``hud`` must provide thread-safe ``set_status``, ``show_confirm``,
    ``hide_confirm``, ``show_highlight`` and ``hide_highlight`` methods
    (SkyDiverHUD in hud.py satisfies this via Qt signals).
    """

    def __init__(self, hud, executor: Executor, yield_monitor=None) -> None:
        self._hud = hud
        self._executor = executor
        self._yield_monitor = yield_monitor

        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._running = False
        self._pending_goal: str | None = None
        self._speed = "fast"
        self._abort_status = "Stopped"

        self._stop_event = threading.Event()
        self._redirect_event = threading.Event()
        self._confirm_event = threading.Event()
        self._confirm_result = False
        self._waiting_confirm = False

        # Cached provider clients: building a fresh HTTP client (new TLS
        # connection) on every step was adding hundreds of ms per action.
        self._gemini_client = None
        self._openai_clients: dict[str, object] = {}
        self._max_steps = int(os.getenv("SKYDIVER_MAX_STEPS", "40"))
        self._provider, self._model = self._select_provider()
        log.info("Agent provider=%s model=%s max_steps=%d", self._provider, self._model, self._max_steps)

    # -- provider selection -----------------------------------------------------
    @staticmethod
    def _select_provider() -> tuple[str, str]:
        if os.getenv("GEMINI_API_KEY"):
            return "gemini", os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")
        if os.getenv("OPENAI_API_KEY"):
            return "openai", os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        if os.getenv("OLLAMA_BASE_URL"):
            return "ollama", os.getenv("OLLAMA_MODEL", "qwen2.5vl:7b")
        return "none", ""

    # -- public controls (called from GUI thread / yield monitor) ----------------
    def set_yield_monitor(self, monitor) -> None:
        self._yield_monitor = monitor

    def warmup(self) -> None:
        """Pre-connect to the provider in the background.

        The first generate_content call of a process pays DNS + TLS + HTTP/2
        setup on top of model time (observed 4-9s vs ~1.5s steady state).
        Warming the connection right after launch means the user's first
        command starts fast. Failures here are non-fatal.
        """
        if self._provider != "gemini" or not os.getenv("GEMINI_API_KEY"):
            return

        def _ping() -> None:
            try:
                from google import genai
                from google.genai import types

                if self._gemini_client is None:
                    self._gemini_client = genai.Client(
                        api_key=os.environ["GEMINI_API_KEY"],
                        http_options=types.HttpOptions(timeout=60_000),
                    )
                self._gemini_client.models.generate_content(
                    model=self._model, contents="Reply with OK."
                )
                log.info("Gemini connection warmed")
            except Exception:
                log.debug("Provider warmup failed (non-fatal)", exc_info=True)

        threading.Thread(target=_ping, name="skydiver-warmup", daemon=True).start()

    def set_speed(self, speed: str) -> None:
        with self._lock:
            self._speed = "deliberate" if speed == "deliberate" else "fast"

    def get_speed(self) -> str:
        with self._lock:
            return self._speed

    def submit_goal(self, goal: str) -> None:
        goal = (goal or "").strip()
        if not goal:
            return
        # Queue-or-start is decided under ONE lock acquisition: the finishing
        # task thread flips _running under this same lock, so a command
        # arriving mid-exit can never be silently dropped.
        with self._lock:
            if self._running:
                self._pending_goal = goal
                # A fresh command overrides a prior Stop.
                self._stop_event.clear()
                queued = True
            else:
                self._running = True
                self._pending_goal = None
                self._stop_event.clear()
                self._redirect_event.clear()
                queued = False
        # New command = fresh baseline so the user's hand position (e.g. over
        # the HUD) does not instantly re-trip the yield detector.
        if self._yield_monitor is not None:
            try:
                self._yield_monitor.reset_baseline()
            except Exception:
                log.debug("YieldMonitor baseline reset failed", exc_info=True)
        self._hud.hide_highlight()
        if self._waiting_confirm:
            self._resolve_confirm(False)  # wake the confirm wait; pending goal wins
        if queued:
            self._redirect_event.set()
            log.info("Redirect queued: %r", goal)
            return
        self._thread = threading.Thread(
            target=self._run, args=(goal,), name="skydiver-agent", daemon=True
        )
        self._thread.start()
        log.info("Task started: %r", goal)

    def request_stop(self, status_text: str = "Stopped") -> None:
        """Abort the current task (Stop button, Esc x2, mouse takeover)."""
        with self._lock:
            self._abort_status = status_text
        self._stop_event.set()
        if self._waiting_confirm:
            self._resolve_confirm(False)
        self._hud.hide_confirm()
        self._hud.set_status(status_text, "idle")

    def stop(self) -> None:
        self.request_stop("Stopped")

    def resolve_confirm(self, approved: bool) -> None:
        self._resolve_confirm(approved)

    def _resolve_confirm(self, approved: bool) -> None:
        self._confirm_result = bool(approved)
        self._confirm_event.set()

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running

    # -- model calls ---------------------------------------------------------------
    def _call_model(self, frame, user_prompt: str) -> dict:
        if self._provider == "gemini":
            return self._call_gemini(frame, user_prompt)
        if self._provider == "openai":
            return self._call_openai(frame, user_prompt, base_url=None, api_key=os.environ["OPENAI_API_KEY"])
        if self._provider == "ollama":
            return self._call_openai(
                frame,
                user_prompt,
                base_url=os.environ["OLLAMA_BASE_URL"].rstrip("/"),
                api_key=os.getenv("OLLAMA_API_KEY", "ollama"),
            )
        raise RuntimeError(
            "No vision provider configured. Copy .env.example to .env and set "
            "GEMINI_API_KEY (or OPENAI_API_KEY / OLLAMA_BASE_URL)."
        )

    def _call_gemini(self, frame, user_prompt: str) -> dict:
        from google import genai
        from google.genai import types

        if self._gemini_client is None:
            self._gemini_client = genai.Client(
                api_key=os.environ["GEMINI_API_KEY"],
                http_options=types.HttpOptions(timeout=60_000),  # ms; don't hang a step forever
            )
        client = self._gemini_client
        contents = [
            user_prompt,
            types.Part.from_bytes(data=frame.jpeg_bytes, mime_type="image/jpeg"),
        ]
        config_kwargs = dict(
            system_instruction=SYSTEM_PROMPT,
            response_mime_type="application/json",
            temperature=0.1,
        )
        try:
            # Zero thinking budget: single-step grounding is mostly
            # perception, not long reasoning. Benchmark on this machine:
            # 1.5s with budget=0 vs 2.8-3.5s default on gemini-3.1-flash-lite.
            # Models that reject a budget (400) fall through to the retry below.
            response = client.models.generate_content(
                model=self._model,
                contents=contents,
                config=types.GenerateContentConfig(
                    **config_kwargs,
                    thinking_config=types.ThinkingConfig(thinking_budget=0),
                ),
            )
        except Exception as exc:
            if "400" not in str(exc) and "INVALID_ARGUMENT" not in str(exc):
                raise
            log.warning("Gemini rejected thinking_budget, retrying without: %s", exc)
            response = client.models.generate_content(
                model=self._model,
                contents=contents,
                config=types.GenerateContentConfig(**config_kwargs),
            )
        return _extract_json(response.text or "")

    def _call_openai(self, frame, user_prompt: str, *, base_url, api_key) -> dict:
        from openai import OpenAI

        cache_key = base_url or "openai"
        client = self._openai_clients.get(cache_key)
        if client is None:
            kwargs = {"api_key": api_key, "timeout": 60.0}
            if base_url:
                kwargs["base_url"] = base_url
            client = OpenAI(**kwargs)
            self._openai_clients[cache_key] = client
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{frame.image_b64}",
                            "detail": "low",
                        },
                    },
                ],
            },
        ]
        common = {"model": self._model, "messages": messages, "temperature": 0.1}
        try:  # hosted OpenAI supports structured JSON mode
            response = client.chat.completions.create(
                **common, response_format={"type": "json_object"}
            )
        except Exception:
            response = client.chat.completions.create(**common)  # Ollama fallback
        return _extract_json(response.choices[0].message.content or "")

    # -- loop helpers ----------------------------------------------------------------
    def _pause(self, seconds: float) -> bool:
        """Interruptible sleep. Returns False if stop/redirect interrupted it."""
        end_elapsed = 0.0
        while end_elapsed < seconds:
            if self._stop_event.is_set() or self._redirect_event.is_set():
                return False
            step = min(0.05, seconds - end_elapsed)
            self._stop_event.wait(step)
            end_elapsed += step
        return True

    def _redirect_pending(self) -> bool:
        with self._lock:
            return self._pending_goal is not None

    def _wait_confirm(self) -> str:
        """Block until Approve/Cancel, redirect, or abort. Returns outcome word."""
        # Clear BEFORE publishing the waiting flag, so a fast Approve click
        # can't be wiped by the clear.
        self._confirm_event.clear()
        self._confirm_result = False
        self._waiting_confirm = True
        try:
            while not self._confirm_event.wait(0.1):
                if self._redirect_pending():
                    return "redirect"
                if self._stop_event.is_set():
                    return "aborted"
            if self._redirect_pending():
                return "redirect"
            if self._stop_event.is_set():
                return "aborted"
            return "approved" if self._confirm_result else "cancelled"
        finally:
            self._waiting_confirm = False
            self._confirm_event.clear()

    def _execute(self, action: dict, frame, speed: str) -> bool:
        """Run one action; returns False if the loop should stop (failsafe/abort)."""
        if self._yield_monitor is not None:
            self._yield_monitor.sync_baseline()
        monitor = getattr(frame, "monitor", None) or {}
        try:
            self._executor.execute(
                action,
                frame.native_width,
                frame.native_height,
                speed,
                origin_x=int(monitor.get("left", 0)),
                origin_y=int(monitor.get("top", 0)),
                cancel_check=lambda: self._stop_event.is_set() or self._redirect_event.is_set(),
            )
        except pyautogui.FailSafeException:
            self._hud.set_status("Failsafe tripped — mouse in corner", "idle")
            self.request_stop("Failsafe tripped — mouse in corner")
            return False
        except Exception:
            log.exception("Executor failed on action %s", action)
            self._hud.set_status("Action failed — see log", "idle")
            return False
        if self._yield_monitor is not None:
            self._yield_monitor.sync_baseline()
        return True

    # -- main loop ---------------------------------------------------------------------
    def _run(self, initial_goal: str) -> None:
        goal = initial_goal
        history: list[str] = []
        try:
            while True:
                outcome, history = self._run_task(goal, history)
                with self._lock:
                    next_goal = self._pending_goal
                    stopped = self._stop_event.is_set()
                    if next_goal is not None:
                        self._pending_goal = None
                if next_goal is not None:
                    if stopped:
                        # Stop arrived after this goal was queued: drop it.
                        break
                    history.append(
                        f"Note: user changed the goal mid-task to {next_goal!r}; "
                        "previous steps were for the earlier goal."
                    )
                    history = history[-5:]
                    goal = next_goal
                    self._stop_event.clear()
                    self._redirect_event.clear()
                    self._hud.hide_confirm()
                    continue
                # No queued goal. Re-check atomically in case a command
                # slipped in between _run_task returning and here, then exit.
                with self._lock:
                    late = self._pending_goal
                    late_stopped = self._stop_event.is_set()
                    if late is None:
                        self._running = False
                        self._stop_event.clear()
                        self._redirect_event.clear()
                        break
                    self._pending_goal = None
                if late_stopped:
                    break
                history.append(
                    f"Note: user changed the goal mid-task to {late!r}; "
                    "previous steps were for the earlier goal."
                )
                goal = late
                self._stop_event.clear()
                self._redirect_event.clear()
                self._hud.hide_confirm()
        except Exception:
            log.exception("Agent loop crashed")
            self._hud.set_status("Error — see console log", "idle")
        finally:
            with self._lock:
                self._running = False
                stranded = self._pending_goal
                self._pending_goal = None
                self._stop_event.clear()
                self._redirect_event.clear()
            if stranded:
                # A command arrived while we were exiting — don't drop it.
                self.submit_goal(stranded)

    def _run_task(self, goal: str, history: list[str]) -> tuple[str, list[str]]:
        """Run one goal to completion. Returns (outcome, updated_history)."""
        step = 0
        prev_sig = b""
        prev_action_type = ""
        prev_desc = ""
        repeat_sig = ""
        repeat_count = 0

        def _note_repeat(desc: str) -> None:
            nonlocal repeat_sig, repeat_count
            if desc == repeat_sig:
                repeat_count += 1
            else:
                repeat_sig, repeat_count = desc, 1
            if repeat_count >= 3:
                history.append(
                    f"Note: action '{desc}' has repeated 3 times with no completion — "
                    "change approach or finish with done explaining the blocker."
                )
                repeat_count = 0
        try:
            while True:
                if self._redirect_pending():
                    return "redirect", history
                if self._stop_event.is_set():
                    return "aborted", history
                if step >= self._max_steps:
                    self._hud.set_status("Stopped — step limit reached", "idle")
                    return "done", history

                frame = capture_screen()
                sig = _frame_signature(frame)
                # Verify the previous action actually changed the screen;
                # tell the model explicitly when it (apparently) did not.
                if (
                    prev_sig
                    and prev_action_type not in ("", "none", "wait", "move")
                    and _mean_abs_diff(prev_sig, sig) < 1.0
                ):
                    history.append(
                        f"Note: the screen appeared unchanged after '{prev_desc}' — "
                        "verify the result or try a different approach."
                    )
                speed = self.get_speed()
                prompt = build_user_prompt(
                    goal,
                    history[-5:],
                    native_width=frame.native_width,
                    native_height=frame.native_height,
                    cursor_native_x=frame.cursor_native_x,
                    cursor_native_y=frame.cursor_native_y,
                    cursor_model_x=frame.cursor_model_x,
                    cursor_model_y=frame.cursor_model_y,
                    speed=speed,
                    step=step + 1,
                    total_steps=self._max_steps,
                )

                self._hud.set_status("Thinking…", "thinking")
                try:
                    result = None
                    prompt_now = prompt
                    for attempt in range(4):
                        try:
                            result = self._call_model(frame, prompt_now)
                            break
                        except json.JSONDecodeError:
                            if attempt == 3:
                                raise
                            # Bad-JSON reply: retry on the same frame demanding bare JSON.
                            log.warning("Malformed JSON from model — retrying")
                            prompt_now = (
                                prompt
                                + "\nYour previous reply was not valid JSON. Return ONLY the JSON object — no fences, no prose."
                            )
                        except Exception as exc:
                            # Transient API trouble (e.g. Gemini 503 "high
                            # demand" seen live) must not kill the task:
                            # back off interruptibly and retry the same step.
                            if attempt < 3 and _is_transient_model_error(exc):
                                delay = 2.0 * (attempt + 1)
                                log.warning(
                                    "Transient model error (%s) — retry in %.0fs (attempt %d/3)",
                                    exc.__class__.__name__,
                                    delay,
                                    attempt + 1,
                                )
                                self._hud.set_status("Model busy — retrying…", "thinking")
                                if not self._pause(delay):
                                    if self._redirect_pending():
                                        return "redirect", history
                                    return "aborted", history
                                continue
                            raise
                except Exception as exc:
                    log.exception("Model call failed")
                    short = str(exc).splitlines()[0][:110] if str(exc) else exc.__class__.__name__
                    self._hud.set_status(f"Model error: {short}", "idle")
                    return "done", history

                # Never execute a stale action if the user redirected/stopped
                # while the (uninterruptible) model call was in flight.
                if self._redirect_pending():
                    return "redirect", history
                if self._stop_event.is_set():
                    return "aborted", history

                mode = str(result.get("mode") or "execute").lower()
                if mode not in VALID_MODES:
                    mode = "execute"
                thought = str(result.get("thought") or "").strip()
                hud_text = str(result.get("hud_text") or thought or "Working…").strip()
                action = _clamp_action(result.get("action"))
                desc = _describe(action)
                history_entry = f"Step {step + 1} [{mode}] {thought} -> {desc}"

                if mode == "done":
                    self._hud.set_status(hud_text, "idle")
                    return "done", history

                if mode == "guide":
                    native_box = scale_box_to_native(
                        result.get("highlight_box"), frame.native_width, frame.native_height
                    )
                    if native_box:
                        self._hud.show_highlight(native_box)
                    self._hud.set_status(hud_text or thought, "idle")
                    history.append(history_entry)
                    return "done", history

                if mode == "confirm":
                    detail = (
                        f"{thought} Action: {_describe(action)}"
                        if thought
                        else f"Action: {_describe(action)}"
                    )
                    try:
                        self._hud.show_confirm(f"{hud_text} — Approve to continue?", detail)
                    except TypeError:  # minimal/legacy HUD without detail support
                        self._hud.show_confirm(f"{hud_text} — Approve to continue?")
                    outcome = self._wait_confirm()
                    self._hud.hide_confirm()
                    if outcome == "redirect":
                        return "redirect", history
                    if outcome == "aborted":
                        return "aborted", history
                    if outcome == "cancelled":
                        self._hud.set_status("Cancelled by you", "idle")
                        return "done", history
                    # approved -> execute, but on a FRESH frame: the user may
                    # have taken minutes to decide, and screen dims/origin
                    # should come from now, not from the pre-confirm capture.
                    self._hud.set_status(hud_text, "thinking")
                    try:
                        exec_frame = capture_screen()
                    except Exception:
                        exec_frame = frame
                    # "Screen before the action" = the fresh frame, so the
                    # next step's change-detection compares correctly even
                    # though minutes may have passed during the confirm wait.
                    prev_sig = _frame_signature(exec_frame)
                    prev_action_type, prev_desc = action["type"], desc
                    if not self._execute(action, exec_frame, speed):
                        return "aborted", history
                    history.append(history_entry + " (approved by user)")
                    _note_repeat(desc)
                    step += 1
                    if not self._pause(0.15 if speed == "fast" else 1.0):
                        if self._redirect_pending():
                            return "redirect", history
                        return "aborted", history
                    continue

                # mode == "execute"
                self._hud.set_status(hud_text, "thinking")
                prev_sig, prev_action_type, prev_desc = sig, action["type"], desc
                if not self._execute(action, frame, speed):
                    return "aborted", history
                history.append(history_entry)
                _note_repeat(desc)
                step += 1
                if not self._pause(0.15 if speed == "fast" else 1.0):
                    if self._redirect_pending():
                        return "redirect", history
                    return "aborted", history
        except Exception:
            log.exception("Agent loop crashed")
            self._hud.set_status("Error — see console log", "idle")
            return "done", history
