@echo off
cd /d "%~dp0.."
py -3.11 --version >nul 2>&1
if errorlevel 1 (
  echo.
  echo No se encontro Python 3.11. El prototipo necesita esa version.
  echo Instalela con:  py install 3.11   o desde python.org ^(Python 3.11.9, Windows installer 64-bit^)
  echo Puede convivir con la version 3.14 que ya tiene.
  pause
  exit /b 1
)
py -3.11 -m venv .venv
call .venv\Scripts\activate
python --version
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m pytest
pause
