@echo off
rem Build build\bitnet_lut.dll with MSYS2 UCRT64 GCC (see build.py for flags / CC override).
setlocal
cd /d "%~dp0"
python build.py %*
if errorlevel 1 (
  echo Build failed. Install MSYS2 UCRT64 gcc or set CC=C:\msys64\ucrt64\bin\gcc.exe
  exit /b 1
)
