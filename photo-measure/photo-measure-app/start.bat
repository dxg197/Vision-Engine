@echo off
cd /d "%~dp0"
where node >nul 2>nul
if %ERRORLEVEL% EQU 0 (
  start "" "http://127.0.0.1:8080/"
  node scripts\serve.mjs
  exit /b
)
where py >nul 2>nul
if %ERRORLEVEL% EQU 0 (
  start "" "http://127.0.0.1:8080/"
  py -3 -m http.server 8080 --bind 127.0.0.1 --directory web
  exit /b
)
echo Install Node.js or Python 3, or open web\index.html directly.
pause
