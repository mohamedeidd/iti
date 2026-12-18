@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto dependencies
py -3.9 -V >nul 2>&1
if errorlevel 1 goto defaultpython
py -3.9 -m venv .venv
if errorlevel 1 goto failed
goto dependencies
:defaultpython
python -m venv .venv
if errorlevel 1 goto failed
:dependencies
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m streamlit run App.py
if errorlevel 1 goto failed
exit /b 0
:failed
echo Setup or launch failed. See the error above and the README.
pause
exit /b 1
