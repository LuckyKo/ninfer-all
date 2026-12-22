@echo off
setlocal
rem ---------------------------------------------------------------------------
rem Quick incremental rebuild of NInfer-all after a source update.
rem Host: 2x RTX 5060 Ti, arch 120a.
rem
rem Fast because it REUSES the existing build dir and the already-built vcpkg
rem triplet - it does NOT clean and does NOT rebuild FFmpeg/curl.
rem
rem   rebuild.bat             git pull + reconfigure + incremental build + verify
rem   rebuild.bat --no-pull   skip git pull (reconfigure + build + verify only)
rem
rem NINFER_PARALLEL defaults to 10 (line below) — optimal for this host
rem (2x RTX 5060 Ti, 8-core / 64 GB). Lower it to 3 ONLY if the shared host is
rem under heavy RAM pressure (the big attention kernels can OOM ptxas at high -j):
rem   set NINFER_PARALLEL=3
rem
rem Full clean rebuild (new deps, switched toolchain, arch change) - do NOT use
rem this; run instead:  N:\work\WD\AgentWorkspace\ninfer-win120a-build.bat configure
rem ---------------------------------------------------------------------------

set SRC=%~dp0
if "%SRC:~-1%"=="\" set SRC=%SRC:~0,-1%
set BUILD_DIR=%SRC%\build-win-120a
set CUDA_ROOT=D:\Program Files\NVIDIA\CUDA\v13.4
set VCVARS=D:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat
set MY_VCPKG_ROOT=N:\work\WD\AgentWorkspace\vcpkg
set MY_VCPKG_TRIPLET=x64-windows

if not defined NINFER_PARALLEL set NINFER_PARALLEL=10

rem --- guards: a quick rebuild needs an existing build dir + vcpkg tree ------
if not exist "%BUILD_DIR%\CMakeCache.txt" (
  echo No existing build dir at %BUILD_DIR%.
  echo Run a full configure first:  N:\work\WD\AgentWorkspace\ninfer-win120a-build.bat configure
  exit /b 1
)
if not exist "%MY_VCPKG_ROOT%\installed\%MY_VCPKG_TRIPLET%" (
  echo vcpkg triplet not found at %MY_VCPKG_ROOT%\installed\%MY_VCPKG_TRIPLET%.
  echo Rebuild the triplet before a quick rebuild.
  exit /b 1
)

rem --- toolchain (MUST run before the gotos below, or the env vars never reach cmake) --
call "%VCVARS%"
if errorlevel 1 (echo vcvars64 failed to initialize MSVC & exit /b 1)
rem vcvars64 exports its own bundled VCPKG_ROOT; re-assert ours. FindFFMPEG.cmake reads
rem both env vars to locate the triplet, so they must be present in cmake's environment.
set "VCPKG_ROOT=%MY_VCPKG_ROOT%"
set "VCPKG_TARGET_TRIPLET=%MY_VCPKG_TRIPLET%"

rem --- argument handling -----------------------------------------------------
if "%~1"=="" goto :pull
if "%~1"=="--no-pull" goto :configure
echo unknown argument: %~1
echo usage: rebuild.bat [--no-pull]
exit /b 2

:pull
rem --- optional: pull latest source ------------------------------------------
echo === git pull ===
pushd "%SRC%"
git pull
if errorlevel 1 (
  echo git pull failed - continuing with current source
  popd
  goto :configure
)
popd

:configure
rem --- reconfigure (fast: reuses the cache; picks up CMakeLists/dep changes) --
echo === configure ===
rem -DCMAKE_MODULE_PATH points at the project's cmake\ dir so find_package(FFMPEG) uses the
rem bundled FindFFMPEG.cmake. Dependencies.cmake only adds that dir when the VCPKG_ROOT /
rem VCPKG_TARGET_TRIPLET env vars are set, which is fragile across reconfigure - pin it here.
cmake -G Ninja -S "%SRC%" -B "%BUILD_DIR%" ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_CUDA_COMPILER="%CUDA_ROOT%\bin\nvcc.exe" ^
  -DCMAKE_CUDA_ARCHITECTURES=120a ^
  -DCMAKE_MODULE_PATH="%SRC%\cmake" ^
  -DVCPKG_TARGET_TRIPLET=%MY_VCPKG_TRIPLET% ^
  -DCMAKE_PREFIX_PATH="%MY_VCPKG_ROOT%\installed\%MY_VCPKG_TRIPLET%"
if errorlevel 1 (echo configure FAILED & exit /b 1)

rem --- incremental build -----------------------------------------------------
echo === build (parallel %NINFER_PARALLEL%) ===
cmake --build "%BUILD_DIR%" --target ninfer-serve ninfer ninfer-calibrate --parallel %NINFER_PARALLEL%
if errorlevel 1 (echo build FAILED & exit /b 1)

rem --- verify ----------------------------------------------------------------
echo === verify ===
"%BUILD_DIR%\apps\ninfer-serve.exe" --help >nul
if errorlevel 1 (echo ninfer-serve --help FAILED & exit /b 1)
"%BUILD_DIR%\apps\ninfer.exe" --version
echo.
echo rebuilt: %BUILD_DIR%\apps\ninfer-serve.exe
exit /b 0
