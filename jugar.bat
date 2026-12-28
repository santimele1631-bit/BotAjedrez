@echo off
rem Abre el juego. La primera vez instala lo necesario en %USERPROFILE%\ajedrez-venv
rem (una ruta corta: Windows falla al instalar en carpetas con rutas muy largas).
setlocal
cd /d "%~dp0"
set "V=%USERPROFILE%\ajedrez-venv"
set "NUMBA_CACHE_DIR=%V%\cache"
if not exist "%V%\listo.txt" (
  echo Instalando lo necesario, espera un momento...
  python -m venv "%V%" || goto mal
  "%V%\Scripts\python.exe" -m pip install -q -r requirements.txt || goto mal
  echo ok> "%V%\listo.txt"
)
echo Abriendo el ajedrez. La primera vez prepara el motor y tarda uno o dos minutos...
"%V%\Scripts\python.exe" jugar.py || goto mal
exit /b
:mal
echo Algo ha fallado: mira el mensaje de arriba.
pause
