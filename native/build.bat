@echo off
rem Build the OpenMP library on Windows with MSVC (64-bit, same as Python).
rem Works from any terminal: if cl.exe is not on PATH, the 64-bit MSVC
rem environment is loaded automatically with vswhere + vcvars64.bat.
rem Never add /fp:fast: it changes the rounding and the results stop matching V1.
setlocal
cd /d "%~dp0"

where cl >nul 2>nul
if not errorlevel 1 goto build

set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
set "VSDIR="
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
if not defined VSDIR goto nomsvc
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul 2>nul
cd /d "%~dp0"

:build
cl /nologo /O2 /EHsc /fp:precise /openmp /LD score.cpp /Fe:score.dll
if errorlevel 1 exit /b 1
del score.obj score.lib score.exp 2>nul
echo built native\score.dll
exit /b 0

:nomsvc
echo ERROR: MSVC not found. In Visual Studio Installer, add "Desktop development with C++".
exit /b 1
