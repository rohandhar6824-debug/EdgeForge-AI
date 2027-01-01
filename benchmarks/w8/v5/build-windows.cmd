@echo off
setlocal
rem Use a fresh, dedicated checkout at the pinned revision. Run from the kit.
cd /d "%~dp0" || exit /b 1
set "KIT=%CD%"
if "%~1"=="" exit /b 1
set "SRC=%~f1"
if exist "%KIT%\libraries" exit /b 1
if exist "%SRC%\build\Windows" exit /b 1
where cl.exe >nul || exit /b 1
where git.exe >nul || exit /b 1
where python.exe >nul || exit /b 1
git -C "%SRC%" rev-parse HEAD | findstr /x bdba4a48782f90113e9588cc4894905dac774369 >nul || exit /b 1
git -C "%SRC%" diff --quiet HEAD -- || exit /b 1
git -C "%SRC%" apply --check --whitespace=error "%KIT%\combined.patch" || exit /b 1
mkdir "%KIT%\libraries" || exit /b 1
cl.exe /nologo /std:c++17 /EHsc /O2 /LD /Iinclude runner.cc /Fe:runner.dll || exit /b 1
cd /d "%SRC%" || exit /b 1
call :compile stock || exit /b 1
git apply --whitespace=error "%KIT%\stream-w8.patch" || exit /b 1
git apply --whitespace=error "%KIT%\portable-w8.patch" || exit /b 1
call :compile v3 || exit /b 1
git apply --whitespace=error "%KIT%\panel-w8.patch" || exit /b 1
call :compile v4 || exit /b 1
git apply --whitespace=error "%KIT%\row.patch" || exit /b 1
call :compile v5 || exit /b 1
cd /d "%KIT%" || exit /b 1
set "OPENBLAS_NUM_THREADS=1"
set "OMP_NUM_THREADS=1"
set "QV_USE_DEFAULT_POOL="
python -B guards.py libraries windows-guards.json || exit /b 1

python -B repeat.py libraries windows-repeat.json || exit /b 1
set "QV_USE_DEFAULT_POOL=1"
python -B guards.py libraries windows-guards-default.json || exit /b 1
python -B compare.py libraries windows-cpu.json || exit /b 1
python -B default_rows.py libraries windows-default-rows.json || exit /b 1
python -B interleave.py libraries windows-interleaved.json || exit /b 1
python -B audit.py windows-cpu.json windows-guards.json
exit /b %ERRORLEVEL%

:compile
call build.bat --config Release --update --build --build_shared_lib --skip_tests --parallel 4 || exit /b 1
if exist "%SRC%\build\Windows\Release\Release\onnxruntime.dll" (
  copy /b "%SRC%\build\Windows\Release\Release\onnxruntime.dll" "%KIT%\libraries\%1.dll" >nul
) else (
  copy /b "%SRC%\build\Windows\Release\onnxruntime.dll" "%KIT%\libraries\%1.dll" >nul
)
exit /b %ERRORLEVEL%
