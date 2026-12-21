@echo off
title Paper Trader - Always-On Worker
cd /d "%~dp0"
python worker.py %*
echo.
echo Worker stopped. Press any key to close this window.
pause >nul
