@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Run setup first. See SETUP.md.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" tools\update_claude_corpus.py
set "result=%errorlevel%"
pause
exit /b %result%
