@echo off
rem Build the OpenMP library on Windows with MSVC.
rem Run it from the "x64 Native Tools Command Prompt for VS" (Start menu).
rem Never add /fp:fast: it changes the rounding and the results stop matching V1.
cd /d "%~dp0"
cl /nologo /O2 /EHsc /openmp /LD score.cpp /Fe:score.dll
del score.obj score.lib score.exp 2>nul
echo built native\score.dll