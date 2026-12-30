@echo off
cd /d "%~dp0"
powershell -NoProfile -Command "try { $r=Invoke-RestMethod -Uri 'http://127.0.0.1:8765/api/model' -TimeoutSec 2 -ErrorAction Stop; if ($r.name) { exit 0 } } catch {}; exit 1"
if not errorlevel 1 (
    start "" "http://127.0.0.1:8765"
    exit /b
)
python app.py
pause
