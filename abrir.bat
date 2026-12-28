@echo off
cd /d "%~dp0"
if exist .venv\Scripts\python.exe goto abrir
echo Preparando por primera vez. Tarda unos minutos.
py -m venv .venv || goto error
.venv\Scripts\python -m pip install -q -e . || goto error
:abrir
.venv\Scripts\python -m mantenimiento %* && exit /b
:error
echo.
echo No se pudo abrir. El motivo esta arriba.
pause