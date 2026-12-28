# SkyDiver 🪂

A local-first desktop AI computer-use agent: it **sees** your screen, takes
text or voice commands, drives the mouse and keyboard, and shows a floating
HUD — pausing for your approval before anything high-stakes.

Inspired by OpenAI's Skydive. Built with Python, `mss`, `pyautogui`, `pynput`,
PyQt6, and a multimodal vision model (Gemini by default).

## How it works

```
capture (mss, 1280×720, cursor crosshair drawn in)
   → vision LLM returns ONE structured JSON step
      { thought, mode, hud_text, action, highlight_box }
   → mode dispatch:
      execute  run action → 0.3s/1.0s pause → re-capture & verify
      guide    draw a glowing box around the target, never move the mouse
      confirm  HUD shows Approve/Cancel and waits for you
      done     task complete
```

- **Guide mode** — ask *"where is the export button?"* and SkyDiver highlights
  it instead of touching anything.
- **Mid-task redirection** — type/speak a new command while a task runs and
  SkyDiver pivots immediately, keeping the last 5 steps as context.
- **Instant hardware yield** — move the mouse >30px yourself, or press `Esc`
  twice within 1s, and SkyDiver stops with *"Paused — user took control"*.
  Slamming the mouse into the top-left corner also aborts (`pyautogui` failsafe).

## Setup

Requires Python 3.10+ (3.12 recommended for prebuilt wheels, especially PyAudio).

### Windows

```powershell
cd skydiver
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

### macOS / Linux

```bash
cd skydiver
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

> macOS: grant Accessibility + Screen Recording permissions to your terminal /
> Python in *System Settings → Privacy & Security*, or capture/control will
> silently fail. Linux X11 works best; Wayland restricts synthetic input.

### API key (`.env`)

Open `.env` and set **one** provider (checked in this order):

| Provider | Key | Model var | Default model |
|---|---|---|---|
| Gemini (default) | `GEMINI_API_KEY` — from [aistudio.google.com/apikey](https://aistudio.google.com/apikey) | `GEMINI_MODEL` | `gemini-3.1-flash-lite` |
| OpenAI | `OPENAI_API_KEY` | `OPENAI_MODEL` | `gpt-4o-mini` |
| Local Ollama | `OLLAMA_BASE_URL=http://localhost:11434/v1` | `OLLAMA_MODEL` | `qwen2.5vl:7b` (run `ollama pull qwen2.5vl:7b`) |

Optional: `SKYDIVER_MAX_STEPS=40` caps steps per task.

## Run

Windows shortcut: double-click **`run.bat`** (creates `.venv` and installs
dependencies on first run, then launches).

```bash
python main.py
```

Diagnostics (no GUI, no actions taken):

```bash
python main.py --check         # provider config + one real 1280x720 capture
python main.py --probe-model   # --check plus one read-only live vision call
```

`--check` exits `0` healthy, `2` when no provider key is set, `1` on
capture/import failure.

A dark glass pill appears at the bottom-center of your screen. Drag it anywhere.

| Control | What it does |
|---|---|
| Command box + `Enter` | Start a task, or redirect the running one |
| 🎤 Mic | Voice command via SpeechRecognition (PyAudio, else sounddevice); transcribed text auto-submits |
| Fast / Deliberate | 0.3s vs 1.0s pause after each action (and slower cursor moves) |
| Stop | Halts the current task immediately |
| ✕ | Quit SkyDiver (or press `Ctrl+Alt+Q` anywhere) |
| `Ctrl+Alt+H` | Bring the HUD back / focus its command box from any app |
| ✓ Approve / ✕ Cancel | Shown only for high-stakes steps (send, submit, delete, upload, settings…) |

Status dot: gray = idle · pulsing cyan = thinking/acting · amber = needs your approval.

Try: *"Open Chrome and search for flights to Lisbon"*, *"Where is the share button?"*,
*"Summarize what's on screen"* (guide/observe), *"Send this email"* (watch it pause at Send).

## Safety guardrails

- **Confirmation gate** — before sending/posting/submitting/paying/deleting/
  uploading/changing settings, the model must return `mode: "confirm"`; the
  action does not run until you click **Approve**.
- **Hardware yield** — your mouse/keyboard always win (>30px move or `Esc`×2).
- **Failsafe corner** — mouse to the top-left corner aborts the current action.
- **Step cap** — tasks stop themselves after `SKYDIVER_MAX_STEPS` steps.
- SkyDiver never types passwords/API keys/payment details itself.

## Troubleshooting

- **Coordinates look offset (Windows)** — DPI scaling. SkyDiver sets
  `SetProcessDpiAwareness(2)` (per-monitor aware) before any display code;
  if you launch it through a wrapper, make sure that wrapper doesn't set
  awareness first. Also check display scaling is consistent across monitors.
- **`pyaudio` install fails** — on Windows use Python 3.12 (prebuilt wheels),
  or install VS Build Tools. Without PyAudio the mic automatically falls back
  to `sounddevice` recording (also in `requirements.txt`), so voice still works
  on Python 3.15. On Linux: `sudo apt install portaudio19-dev` to build PyAudio.
- **"No API key" on the HUD** — `.env` must sit next to `main.py` (or in the
  folder you launch from); restart after editing it.
- **Model returns prose / bad JSON** — switch to a larger Gemini model (e.g. `gemini-3.5-flash`) or a stronger
  OpenAI model; SkyDiver already requests strict JSON mode and tolerates fences.
- **Capture is black** — grant Screen Recording permission (macOS) or run
  without RDP/VM display overlays.

## Project layout

| File | Role |
|---|---|
| `main.py` | Entry point: DPI awareness, `.env`, HUD + agent + hotkeys wiring |
| `prompts.py` | System prompt, JSON action schema, per-step prompt builder |
| `vision.py` | `mss` capture → 1280×720 + cursor crosshair → base64 JPEG; coordinate scaling |
| `executor.py` | `pyautogui`/`pynput` actions (smooth moves, hotkeys, typing, scroll) + `YieldMonitor` |
| `hud.py` | PyQt6 floating pill, guide highlight overlay, voice worker |
| `agent.py` | Threaded vision-think-act loop, redirection, confirmation gating, providers |
