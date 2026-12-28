"""SkyDiver floating HUD (PyQt6) + guide highlight overlay + voice input.

The HUD is a frameless, translucent, always-on-top rounded "pill" pinned to
the bottom-center of the primary screen. It is draggable by any empty area.

Threading contract: the agent thread calls the public ``set_status`` /
``show_confirm`` / ``hide_confirm`` / ``show_highlight`` / ``hide_highlight``
methods. Each of those merely emits a Qt signal (thread-safe), and the real
widget updates happen in slots on the GUI thread.
"""

from __future__ import annotations

import logging

from PyQt6.QtCore import QObject, QPoint, QRect, Qt, QThread, pyqtSignal
from PyQt6.QtGui import QColor, QPainter, QPen
from PyQt6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

log = logging.getLogger(__name__)

MAX_STATUS_WORDS = 15


def _truncate(text: str, max_words: int = MAX_STATUS_WORDS) -> str:
    words = (text or "").strip().split()
    if len(words) <= max_words:
        return " ".join(words)
    return " ".join(words[:max_words]) + "…"


# ---------------------------------------------------------------------------
# Guide-mode highlight overlay
# ---------------------------------------------------------------------------
class HighlightOverlay(QWidget):
    """Fullscreen transparent window that draws a glowing box (guide mode)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        screen = QApplication.primaryScreen()
        if screen is not None:
            self.setGeometry(screen.geometry())
        self._box: QRect | None = None
        self.hide()

    def show_box(self, native_box: list[int]) -> None:
        """native_box = [x1, y1, x2, y2] in native screen pixels."""
        if len(native_box) != 4:
            return
        x1, y1, x2, y2 = (int(v) for v in native_box)
        pad = 6
        self._box = QRect(x1 - pad, y1 - pad, (x2 - x1) + 2 * pad, (y2 - y1) + 2 * pad)
        screen = QApplication.primaryScreen()
        if screen is not None:
            self.setGeometry(screen.geometry())
        self.show()
        self.raise_()
        self.update()

    def hide_box(self) -> None:
        self._box = None
        self.hide()

    def paintEvent(self, event) -> None:
        if self._box is None:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        # _box is stored in absolute desktop coordinates; translate to this
        # widget's local space (matters when the screen origin isn't (0,0)).
        painter.translate(-self.x(), -self.y())
        # Layered strokes fake a neon glow.
        for width, alpha in ((10, 28), (6, 55), (3, 230)):
            pen = QPen(QColor(0, 229, 255, alpha))
            pen.setWidth(width)
            painter.setPen(pen)
            painter.setBrush(QColor(0, 229, 255, 26) if width == 3 else Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(self._box, 10, 10)
        painter.end()


# ---------------------------------------------------------------------------
# Voice input worker
# ---------------------------------------------------------------------------
class VoiceWorker(QThread):
    """Blocking SpeechRecognition listen on a QThread; emits text or error."""

    succeeded = pyqtSignal(str)
    failed = pyqtSignal(str)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def _record_with_sounddevice(self):
        """Fallback recorder (no PyAudio needed): energy-based stop.

        Records 16kHz mono float32 chunks until ~0.8s of silence follows
        speech (or 12s max), then returns an sr.AudioData for recognition.
        """
        import numpy as np
        import sounddevice as sd
        import speech_recognition as sr

        samplerate = 16000
        chunk_s = 0.25
        frames: list = []
        speech = False
        silence_s = 0.0
        with sd.InputStream(samplerate=samplerate, channels=1, dtype="float32") as stream:
            for _ in range(int(12 / chunk_s)):
                if self._cancelled:
                    return None
                data, _overflowed = stream.read(int(samplerate * chunk_s))
                if data.size == 0:
                    continue
                frames.append(data.copy())
                rms = float(np.sqrt(np.mean(np.square(data[:, 0]))))
                if rms > 0.02:
                    speech = True
                    silence_s = 0.0
                elif speech:
                    silence_s += chunk_s
                    if silence_s >= 0.8:
                        break
        if not frames or not speech:
            raise RuntimeError("no speech detected")
        audio = np.concatenate(frames)[:, 0]
        pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16).tobytes()
        return sr.AudioData(pcm, samplerate, 2)

    def run(self) -> None:
        try:
            import speech_recognition as sr
        except ImportError as exc:  # pragma: no cover
            self.failed.emit(f"speech_recognition not installed: {exc}")
            return
        recognizer = sr.Recognizer()
        try:
            with sr.Microphone() as source:
                recognizer.adjust_for_ambient_noise(source, duration=0.4)
                audio = recognizer.listen(source, timeout=8, phrase_time_limit=15)
        except Exception as primary_exc:
            # PyAudio missing/broken (common on Python 3.15) — try sounddevice.
            try:
                audio = self._record_with_sounddevice()
            except Exception as fallback_exc:
                if not self._cancelled:
                    self.failed.emit(
                        f"Mic unavailable. PyAudio: {primary_exc}; sounddevice: {fallback_exc}"[:180]
                    )
                return
            if audio is None or self._cancelled:
                return
        if self._cancelled:
            return
        try:
            text = recognizer.recognize_google(audio).strip()
            if text:
                self.succeeded.emit(text)
            else:
                self.failed.emit("Heard nothing — try again")
        except Exception as exc:  # unknown speech, offline…
            if not self._cancelled:
                self.failed.emit(str(exc)[:120] or "Voice input failed")


# ---------------------------------------------------------------------------
# Main HUD pill
# ---------------------------------------------------------------------------
class SkyDiverHUD(QWidget):
    """Floating pill HUD. Public outcome signals described below."""

    # Outward signals (consumed by main/agent)
    command_submitted = pyqtSignal(str)
    stop_requested = pyqtSignal()
    speed_changed = pyqtSignal(str)       # "fast" | "deliberate"
    confirm_decided = pyqtSignal(bool)    # True = Approve, False = Cancel

    # Internal thread-safe update signals (agent thread -> GUI thread)
    _status_signal = pyqtSignal(str, str)
    _confirm_signal = pyqtSignal(str, str)
    _hide_confirm_signal = pyqtSignal()
    _highlight_signal = pyqtSignal(list)
    _hide_highlight_signal = pyqtSignal()
    _input_signal = pyqtSignal(str)
    _speed_signal = pyqtSignal(str)

    def __init__(self) -> None:
        super().__init__()
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setFixedSize(660, 118)
        self._state = "idle"  # idle | thinking | confirm
        self._speed = "fast"
        self._voice_worker: VoiceWorker | None = None
        self._drag_offset: QPoint | None = None
        self._pulse_on = False

        self._highlight = HighlightOverlay()

        self._build_ui()
        self._wire_internal_signals()
        self._place_bottom_center()
        self.set_status("Ready — type a command or tap the mic", "idle")

    # -- UI construction ------------------------------------------------------
    def _build_ui(self) -> None:
        self.setStyleSheet(
            """
            SkyDiverHUD {
                background-color: rgba(16, 19, 27, 232);
                border: 1px solid rgba(255, 255, 255, 34);
                border-radius: 26px;
            }
            QLabel#statusLabel { color: #E8ECF3; font-size: 13px; }
            QLabel#confirmDetail { color: #FFD180; font-size: 11px; }
            QLineEdit#commandInput {
                background-color: rgba(255, 255, 255, 14);
                border: 1px solid rgba(255, 255, 255, 28);
                border-radius: 12px;
                padding: 7px 12px;
                color: #FFFFFF;
                font-size: 14px;
                selection-background-color: rgba(0, 229, 255, 90);
            }
            QLineEdit#commandInput:focus { border: 1px solid rgba(0, 229, 255, 160); }
            QPushButton {
                border: 1px solid rgba(255, 255, 255, 30);
                border-radius: 12px;
                padding: 6px 12px;
                color: #E8ECF3;
                background-color: rgba(255, 255, 255, 12);
                font-size: 12px; font-weight: 600;
            }
            QPushButton:hover { background-color: rgba(255, 255, 255, 26); }
            QPushButton#stopButton {
                background-color: #C62828; border: 1px solid #E53935; color: white;
            }
            QPushButton#stopButton:hover { background-color: #E53935; }
            QPushButton#approveButton {
                background-color: #1565C0; border: 1px solid #1E88E5; color: white;
            }
            QPushButton#cancelButton {
                background-color: rgba(255,255,255,14); color: #FFAB91;
                border: 1px solid rgba(255, 138, 101, 140);
            }
            QPushButton#micButton.listening {
                background-color: #00695C; border: 1px solid #00E5FF; color: white;
            }
            QPushButton#closeButton {
                border: none; background: transparent; color: #8A93A5;
                font-size: 14px; padding: 2px 6px;
            }
            QPushButton#closeButton:hover { color: #FFFFFF; }
            """
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 12, 18, 12)
        root.setSpacing(8)

        # Row 1: status dot + label ... speed / mic / stop / close
        row1 = QHBoxLayout()
        row1.setSpacing(8)
        self._dot = QLabel()
        self._dot.setFixedSize(12, 12)
        self._dot.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        row1.addWidget(self._dot)

        self._status_label = QLabel("Ready")
        self._status_label.setObjectName("statusLabel")
        self._status_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        row1.addWidget(self._status_label, stretch=1)

        self._speed_button = QPushButton("Fast")
        self._speed_button.setToolTip("Toggle Fast / Deliberate pace")
        self._speed_button.clicked.connect(self._toggle_speed)
        row1.addWidget(self._speed_button)

        self._mic_button = QPushButton("🎤 Mic")
        self._mic_button.setObjectName("micButton")
        self._mic_button.setToolTip("Voice command (PyAudio, or sounddevice fallback)")
        self._mic_button.clicked.connect(self._toggle_mic)
        row1.addWidget(self._mic_button)

        self._stop_button = QPushButton("Stop")
        self._stop_button.setObjectName("stopButton")
        self._stop_button.clicked.connect(self.stop_requested.emit)
        row1.addWidget(self._stop_button)

        self._close_button = QPushButton("✕")
        self._close_button.setObjectName("closeButton")
        self._close_button.setToolTip("Quit SkyDiver")
        # Quit the app explicitly: close() alone may not exit (hidden Tool
        # windows like the highlight overlay can keep the process alive).
        self._close_button.clicked.connect(self._quit_app)
        row1.addWidget(self._close_button)
        root.addLayout(row1)

        # Row 2: command input
        self._input = QLineEdit()
        self._input.setObjectName("commandInput")
        self._input.setPlaceholderText("Tell SkyDiver what to do…  (Enter to send / redirect)")
        self._input.returnPressed.connect(self._submit_input)
        root.addWidget(self._input)

        # Confirmation detail (what the agent wants to do, hidden until confirm)
        self._confirm_detail_label = QLabel()
        self._confirm_detail_label.setObjectName("confirmDetail")
        self._confirm_detail_label.setWordWrap(True)
        self._confirm_detail_label.setAttribute(
            Qt.WidgetAttribute.WA_TransparentForMouseEvents, True
        )
        self._confirm_detail_label.setVisible(False)
        root.addWidget(self._confirm_detail_label)

        # Row 3: confirmation buttons (hidden until mode == "confirm")
        self._confirm_row_widget = QWidget()
        confirm_row = QHBoxLayout(self._confirm_row_widget)
        confirm_row.setContentsMargins(0, 0, 0, 0)
        confirm_row.addStretch(1)
        self._approve_button = QPushButton("✓ Approve")
        self._approve_button.setObjectName("approveButton")
        self._approve_button.clicked.connect(lambda: self.confirm_decided.emit(True))
        confirm_row.addWidget(self._approve_button)
        self._cancel_button = QPushButton("✕ Cancel")
        self._cancel_button.setObjectName("cancelButton")
        self._cancel_button.clicked.connect(lambda: self.confirm_decided.emit(False))
        confirm_row.addWidget(self._cancel_button)
        self._confirm_row_widget.setVisible(False)
        root.addWidget(self._confirm_row_widget)

        # Pulse timer for the "thinking" status dot.
        from PyQt6.QtCore import QTimer

        self._pulse_timer = QTimer(self)
        self._pulse_timer.setInterval(450)
        self._pulse_timer.timeout.connect(self._pulse_tick)

    def _wire_internal_signals(self) -> None:
        self._status_signal.connect(self._apply_status)
        self._confirm_signal.connect(self._apply_confirm)
        self._hide_confirm_signal.connect(self._apply_hide_confirm)
        self._highlight_signal.connect(self._highlight.show_box)
        self._hide_highlight_signal.connect(self._highlight.hide_box)
        self._input_signal.connect(self._input.setText)
        self._speed_signal.connect(self._apply_speed)

    def _place_bottom_center(self) -> None:
        screen = QApplication.primaryScreen()
        if screen is None:
            return
        geo = screen.availableGeometry()
        x = geo.left() + (geo.width() - self.width()) // 2
        y = geo.bottom() - self.height() - 20
        self.move(x, y)

    # -- thread-safe public API (callable from the agent thread) -------------
    def set_status(self, text: str, state: str = "idle") -> None:
        self._status_signal.emit(_truncate(text), state)

    def show_confirm(self, message: str, detail: str = "") -> None:
        self._confirm_signal.emit(_truncate(message), (detail or "")[:200])

    def hide_confirm(self) -> None:
        self._hide_confirm_signal.emit()

    def show_highlight(self, native_box: list[int]) -> None:
        self._highlight_signal.emit(list(native_box))

    def hide_highlight(self) -> None:
        self._hide_highlight_signal.emit()

    def set_input_text(self, text: str) -> None:
        self._input_signal.emit(text)

    def set_speed(self, speed: str) -> None:
        self._speed_signal.emit(speed)

    # -- slots (GUI thread) -----------------------------------------------------
    def _apply_status(self, text: str, state: str) -> None:
        self._state = state
        self._status_label.setText(text)
        if state == "thinking":
            self._pulse_timer.start()
            self._pulse_on = True
            self._paint_dot("#00E5FF")
        elif state == "confirm":
            self._pulse_timer.stop()
            self._paint_dot("#FFB300")
        else:
            self._pulse_timer.stop()
            self._paint_dot("#7A8494")

    def _pulse_tick(self) -> None:
        self._pulse_on = not self._pulse_on
        self._paint_dot("#00E5FF" if self._pulse_on else "#007D8A")

    def _paint_dot(self, color: str) -> None:
        self._dot.setStyleSheet(
            f"background-color: {color}; border-radius: 6px; border: none;"
        )

    def _apply_confirm(self, message: str, detail: str = "") -> None:
        self._apply_status(message, "confirm")
        self._confirm_detail_label.setText(detail)
        self._confirm_detail_label.setVisible(bool(detail))
        self._confirm_row_widget.setVisible(True)
        self.setFixedHeight(190 if detail else 152)

    def _apply_hide_confirm(self) -> None:
        self._confirm_detail_label.setVisible(False)
        self._confirm_row_widget.setVisible(False)
        self.setFixedHeight(118)
        if self._state == "confirm":
            self._apply_status(self._status_label.text(), "idle")

    def _apply_speed(self, speed: str) -> None:
        self._speed = speed
        self._speed_button.setText("Fast" if speed == "fast" else "Deliberate")

    # -- controls ---------------------------------------------------------------
    def _toggle_speed(self) -> None:
        new_speed = "deliberate" if self._speed == "fast" else "fast"
        self._apply_speed(new_speed)
        self.speed_changed.emit(new_speed)

    def _submit_input(self) -> None:
        text = self._input.text().strip()
        if not text:
            return
        self._input.clear()
        self.command_submitted.emit(text)

    def _toggle_mic(self) -> None:
        if self._voice_worker is not None and self._voice_worker.isRunning():
            self._voice_worker.cancel()
            self._mic_button.setText("🎤 Mic")
            self._mic_button.setProperty("class", "")
            self._mic_button.style().unpolish(self._mic_button)
            self._mic_button.style().polish(self._mic_button)
            self.set_status("Voice cancelled", "idle")
            return
        self._voice_worker = VoiceWorker(self)
        self._voice_worker.succeeded.connect(self._on_voice_text)
        self._voice_worker.failed.connect(self._on_voice_error)
        self._voice_worker.finished.connect(self._on_voice_finished)
        self._voice_worker.start()
        self._mic_button.setText("🔴 Listening…")
        self._mic_button.setProperty("class", "listening")
        self._mic_button.style().unpolish(self._mic_button)
        self._mic_button.style().polish(self._mic_button)
        self.set_status("Listening… speak now", "thinking")

    def _on_voice_finished(self) -> None:
        self._mic_button.setText("🎤 Mic")
        self._mic_button.setProperty("class", "")
        self._mic_button.style().unpolish(self._mic_button)
        self._mic_button.style().polish(self._mic_button)

    def _on_voice_text(self, text: str) -> None:
        self._input.setText(text)
        self._submit_input()

    def _on_voice_error(self, message: str) -> None:
        self.set_status(f"Voice: {message}", "idle")

    def paintEvent(self, event) -> None:
        # NOTE: a stylesheet background does NOT paint on a
        # WA_TranslucentBackground top-level window, so draw the pill here.
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = self.rect().adjusted(1, 1, -1, -1)
        painter.setPen(QPen(QColor(255, 255, 255, 34), 1))
        painter.setBrush(QColor(16, 19, 27, 232))
        painter.drawRoundedRect(rect, 26, 26)
        painter.end()

    # -- dragging -----------------------------------------------------------------
    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()

    def mouseMoveEvent(self, event) -> None:
        if self._drag_offset is not None and event.buttons() & Qt.MouseButton.LeftButton:
            self.move(event.globalPosition().toPoint() - self._drag_offset)
            event.accept()

    def mouseReleaseEvent(self, event) -> None:
        self._drag_offset = None
        event.accept()

    def _quit_app(self) -> None:
        app = QApplication.instance()
        if app is not None:
            app.quit()

    def focus_input(self) -> None:
        self.activateWindow()
        self._input.setFocus()
