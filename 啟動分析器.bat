@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo === Grid Intersection Analyzer / 格線交點分析器 ===
echo.
set "PYEXE="
where py >nul 2>nul && set "PYEXE=py"
if not defined PYEXE where python >nul 2>nul && set "PYEXE=python"
if not defined PYEXE if exist "%LOCALAPPDATA%\Programs\Python\Python313\python.exe" set "PYEXE=%LOCALAPPDATA%\Programs\Python\Python313\python.exe"
if not defined PYEXE goto NOPY
echo Using: %PYEXE%
"%PYEXE%" grid_analyzer.py
if errorlevel 1 goto ERR
goto END
:NOPY
echo [錯誤] 找不到 Python，請先安裝 Python 3 並勾選 Add to PATH。
echo         下載： https://www.python.org/downloads/
pause
goto END
:ERR
echo.
echo [錯誤] 程式執行失敗。請確認已安裝相依套件：
echo         %PYEXE% -m pip install opencv-python pillow numpy
pause
:END
