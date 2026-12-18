@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set PYTHONUTF8=1
if not exist ".venv\Scripts\python.exe" (
  py -3.12 -m venv .venv || goto failed
)
set "PY=.venv\Scripts\python.exe"
"%PY%" -X utf8 -m pip install -r scripts\mcp-reqs.txt || goto failed
"%PY%" -X utf8 scripts\verify_portable.py || goto failed
"%PY%" -X utf8 scripts\demo.py || goto failed
echo Open the printed .RPP in REAPER or play its .m4a file.
if not defined CI pause
exit /b 0
:failed
echo Check Python 3.12 x64, the py launcher, and the installation log above.
if not defined CI pause
exit /b 1
