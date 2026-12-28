@echo off
rem SkyDiver launcher (Windows): create the venv if needed, then run.
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment...
    py -3.12 -m venv .venv 2>nul || python -m venv .venv
    if errorlevel 1 (
        echo Failed to create .venv - install Python 3.10+ and try again.
        pause
        exit /b 1
    )
)

call ".venv\Scripts\activate.bat"

rem Install dependencies only if the core imports are missing.
python -c "import mss, pyautogui, pynput, PyQt6, google.genai, openai, speech_recognition, dotenv, sounddevice, numpy" >nul 2>&1
if errorlevel 1 (
    echo Installing dependencies...
    python -m pip install -r requirements.txt || ^
    python -m pip install mss pillow pyautogui pynput PyQt6 google-genai openai SpeechRecognition sounddevice numpy python-dotenv
)

python main.py
pause
