@echo off
cd /d "%~dp0.."
call .venv\Scripts\activate
python -m marco ejecutar --prueba
pause
