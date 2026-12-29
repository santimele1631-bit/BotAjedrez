@echo off
rem Abre el juego. La primera vez instala lo necesario en %USERPROFILE%\ajedrez-venv
rem (una ruta corta: Windows falla al instalar en carpetas con rutas muy largas).
setlocal
cd /d "%~dp0"
set "V=%USERPROFILE%\ajedrez-venv"
set "NUMBA_CACHE_DIR=%V%\cache"
if not exist requirements.txt (
  echo Faltan archivos. Si has abierto jugar.bat dentro del ZIP, extrae antes todo el ZIP.
  goto mal
)
if not exist "%V%\listo.txt" (
  python -c "import sys; sys.exit(sys.version_info < (3, 12))" || goto sinpython
  echo Instalando lo necesario. Necesita internet y tarda unos minutos...
  python -m venv "%V%" || goto mal
  "%V%\Scripts\python.exe" -m pip install -q --disable-pip-version-check -r requirements.txt || goto malpip
  echo ok> "%V%\listo.txt"
)
echo Abriendo el ajedrez. La primera vez prepara el motor y tarda uno o dos minutos...
"%V%\Scripts\python.exe" jugar.py || goto mal
exit /b
:sinpython
echo Necesitas Python 3.12 o posterior. Instalalo marcando "Add python.exe to PATH" y prueba otra vez.
goto mal
:malpip
echo No se ha podido instalar. Comprueba la conexion a internet y prueba otra vez.
:mal
echo Algo ha fallado: mira el mensaje de arriba.
pause
