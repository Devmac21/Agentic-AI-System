@echo off
rem One-click demo launcher: starts the API (port 8000) and the Streamlit UI (port 8501).
cd /d "%~dp0"

if exist ".venv\Scripts\activate.bat" call ".venv\Scripts\activate.bat"
if exist "venv\Scripts\activate.bat" call "venv\Scripts\activate.bat"

start "Copilot API" cmd /k "python -m uvicorn backend.app.main:app --port 8000"
timeout /t 12 /nobreak >nul
start "Copilot UI" cmd /k "python -m streamlit run frontend/streamlit_app.py --server.port 8501"
timeout /t 8 /nobreak >nul
start "" http://localhost:8501
echo.
echo Started. Check http://localhost:8000/health shows {"status":"ok"} before demoing.
