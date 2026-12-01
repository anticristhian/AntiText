@echo off
setlocal
cd /d "%~dp0"
for /d %%D in ("%LOCALAPPDATA%\Microsoft\WinGet\Packages\BrechtSanders.WinLibs.POSIX.MSVCRT*") do (
  if exist "%%D\mingw64\bin\dlltool.exe" set "MINGW_BIN=%%D\mingw64\bin"
)
set "PATH=%USERPROFILE%\.cargo\bin;%MINGW_BIN%;%PATH%"
set "ROOT_DIR=%CD%"
set "RUSTFLAGS=--remap-path-prefix=%ROOT_DIR%=/antitext --remap-path-prefix=%USERPROFILE%=/user"

echo Compilando AntiText (Rust release)...
cargo build --release --bin antitext
if %ERRORLEVEL% NEQ 0 (
  echo Falha na compilacao.
  pause
  exit /b 1
)
echo Executavel gerado em: "%~dp0target\release\antitext.exe"

set "ISCC_EXE="
if exist "%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe" set "ISCC_EXE=%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe"
if exist "%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe" set "ISCC_EXE=%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe"
if defined ISCC_EXE (
  echo Gerando instalador Windows com Inno Setup...
  "%ISCC_EXE%" "%~dp0installer\AntiText.iss"
  if %ERRORLEVEL% NEQ 0 (
    echo Falha ao gerar o instalador.
    pause
    exit /b 1
  )
)
