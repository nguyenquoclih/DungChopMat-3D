@echo off
chcp 65001 >nul
title DUNG CHOP MAT - Vien Nghien Cuu Thi Giac 07
cd /d "%~dp0"

where python >nul 2>nul
if %errorlevel%==0 (
    python "%~dp0main.py" %*
) else (
    py -3 "%~dp0main.py" %*
)

if %errorlevel% neq 0 (
    echo.
    echo [LOI] Khong chay duoc game. Ma loi: %errorlevel%
    pause
)
