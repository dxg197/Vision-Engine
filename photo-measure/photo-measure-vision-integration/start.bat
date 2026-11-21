@echo off
cd /d "%~dp0"
if exist .venv\Scripts\python.exe (
  .venv\Scripts\python.exe -m photo_measure_vision serve
) else (
  python -m photo_measure_vision serve
)
pause
