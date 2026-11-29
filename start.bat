@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
title NN Evolution Lab
where python >nul 2>&1
if errorlevel 1 (
  echo Python not found. Install Python 3.10+ first.
  pause
  exit /b 1
)
python server.py
if errorlevel 1 pause
