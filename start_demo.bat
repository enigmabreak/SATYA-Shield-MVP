@echo off
echo ========================================================
echo SATYA-Shield Tier-1 Visual Engine (MVP) - Server Startup
echo ========================================================
echo.
echo NOTE: If this is the first time running, it will download
echo the CLIP foundational model weights (~1.7 GB). You will see
echo a progress bar below. Please do not close the window until 
echo you see "Application startup complete".
echo.
set HF_HOME=%~dp0models_cache
python -m uvicorn main:app --host 127.0.0.1 --port 8000
pause
