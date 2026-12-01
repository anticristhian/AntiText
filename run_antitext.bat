@echo off
cd /d "%~dp0"
if not exist "%~dp0target\release\antitext.exe" (
  echo Executavel nao encontrado. Compilando versao release...
  call "%~dp0build_rust.bat"
  if %ERRORLEVEL% NEQ 0 exit /b 1
)
start "" "%~dp0target\release\antitext.exe" %*
