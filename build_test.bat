@echo off
setlocal
set VCVARS=D:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat
set BUILD_DIR=N:\work\WD\ninfer-all\build-win-120a
set MY_VCPKG_ROOT=N:\work\WD\AgentWorkspace\vcpkg
set MY_VCPKG_TRIPLET=x64-windows
call "%VCVARS%"
if errorlevel 1 (echo vcvars64 failed & exit /b 1)
set "VCPKG_ROOT=%MY_VCPKG_ROOT%"
set "VCPKG_TARGET_TRIPLET=%MY_VCPKG_TRIPLET%"
cmake --build "%BUILD_DIR%" --target ninfer-serve --parallel 8
echo BUILD_EXIT=%ERRORLEVEL%
