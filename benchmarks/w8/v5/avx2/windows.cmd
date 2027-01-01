@echo off
setlocal
cd /d "%~dp0" || exit /b 1
where cl.exe >nul || exit /b 1
where ml64.exe >nul || exit /b 1
set "OPENBLAS_NUM_THREADS=1"
set "OMP_NUM_THREADS=1"
python -B generate.py . || exit /b 1
ml64 /nologo /Iamd64 /c /Fofma.obj amd64\SgemmKernelFma3.asm || exit /b 1
cl /nologo /EHsc /std:c++17 /Iinclude /LD /O2 /fp:strict op.cc fma.obj /Fe:w8.dll || exit /b 1
python -B verify_release.py windows-wheel.json
exit /b %ERRORLEVEL%
