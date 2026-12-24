@echo off
rem Builds VisionStation.exe and vision-run.exe and collects everything a PC needs
rem in dist\program: that folder can be copied to another PC as it is.
rem   packaging\build.bat            build, then collect
rem   packaging\build.bat collect    collect again, with the programs built last
rem Needs Visual Studio 2022 or later (or its Build Tools) with C++, rustup, and
rem the internet the first time (OpenCV, ONNX Runtime, crates).
rem The networks are taken from models\, or from the folder VS_MODELS names; what is
rem not there is listed in dist\missing.txt.
rem NOT TRIED ON WINDOWS.
setlocal
for %%d in ("%~dp0..") do set "HERE=%%~fd"
cd /d "%HERE%" || exit /b 1
set "TRIPLE=x86_64-pc-windows-msvc"
set "RUST=stable-%TRIPLE%"
set "CARGO_TARGET_DIR=%HERE%\target"
set "BUILT=%CARGO_TARGET_DIR%\%TRIPLE%\release"
set "OUT=%HERE%\dist\program"
set "MISSING=%HERE%\dist\missing.txt"
if "%~1"=="" goto :start
if /i "%~1"=="collect" goto :start
echo Usage: packaging\build.bat [collect]
exit /b 1

:start
rem the program was started in there: its projects are somebody's work
for %%d in (projects part_library) do if exist "%OUT%\%%d" (
  echo "%OUT%\%%d" exists: move it away first. This folder is emptied for every build.
  exit /b 1
)

rem Visual C++ by name, not by path: "(x86)" in a quoted path breaks for /f
set "PATH=%USERPROFILE%\.cargo\bin;%PATH%;%ProgramFiles(x86)%\Microsoft Visual Studio\Installer"
set "VS="
for /f "usebackq delims=" %%i in (`vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VS=%%i"
if not defined VS (
  echo Visual C++ was not found. Install Visual Studio Build Tools with "Desktop development with C++".
  exit /b 1
)
if /i "%~1"=="collect" goto :collect

if exist "%HERE%\third_party\opencv\include\opencv5\opencv2\core.hpp" goto :have_opencv
call "%HERE%\tools\build_opencv.bat" || exit /b 1
:have_opencv
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul || goto :failed

where rustup >nul 2>&1 || goto :no_rust
rustup run %RUST% rustc --version >nul 2>&1 && goto :have_rust
rustup toolchain install %RUST% --profile minimal || goto :failed
:have_rust

rem icon, version and manifest of both programs
call :version
set "MADE=build\package"
if not exist "%MADE%" mkdir "%MADE%"
> "%MADE%\version.h" echo #define VER_TEXT "%VER%"
>> "%MADE%\version.h" echo #define VER_NUMBERS %VER:.=,%,0
rc /nologo /i "%MADE%" /fo "%MADE%\VisionStation.res" packaging\VisionStation.rc || goto :failed

rem crt-static: the C++ runtime inside the program, as tools\build_opencv.bat builds
rem OpenCV; both must be the same. The .res is named from the project folder, where
rem the linker runs: RUSTFLAGS cannot hold a path with spaces.
set "RUSTFLAGS=-C target-feature=+crt-static -C link-arg=build/package/VisionStation.res"
cargo +%RUST% build --release --locked --target %TRIPLE% -p vs-app -p vs-package || goto :failed

:collect
if not exist "%BUILT%\vision-station.exe" goto :not_built
if not exist "%BUILT%\vision-run.exe" goto :not_built
if not defined VCToolsRedistDir call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul

rem ONNX Runtime with DirectML, from its Python package
if exist runtime\onnxruntime.dll if exist runtime\DirectML.dll if exist runtime\onnxruntime-ThirdPartyNotices.txt goto :have_runtime
set "WHEEL=onnxruntime_directml-1.24.4-cp311-cp311-win_amd64.whl"
set "URL=https://files.pythonhosted.org/packages/be/90/99566dc6398028e7691a5b12720fd85f757a0901818b84599d28abb3f085/%WHEEL%"
set "SHA=96642a787e5a6f33bf043521c0f06eb1eb663f6b830e5862a2026d03f9c90543"
if not exist runtime mkdir runtime
if not exist "runtime\%WHEEL%" curl -L --fail -o "runtime\%WHEEL%" "%URL%" || goto :no_runtime
certutil -hashfile "runtime\%WHEEL%" SHA256 | findstr /i /x "%SHA%" >nul || goto :bad_runtime
tar -xf "runtime\%WHEEL%" -C runtime onnxruntime/capi/onnxruntime.dll onnxruntime/capi/DirectML.dll onnxruntime/LICENSE onnxruntime/ThirdPartyNotices.txt || goto :no_runtime
copy /y runtime\onnxruntime\capi\onnxruntime.dll runtime >nul || goto :failed
copy /y runtime\onnxruntime\capi\DirectML.dll runtime >nul || goto :failed
copy /y runtime\onnxruntime\LICENSE runtime\onnxruntime-LICENSE.txt >nul || goto :failed
copy /y runtime\onnxruntime\ThirdPartyNotices.txt runtime\onnxruntime-ThirdPartyNotices.txt >nul || goto :failed
:have_runtime

if exist "%OUT%" rd /s /q "%OUT%"
if exist "%OUT%" (
  echo "%OUT%" could not be emptied. Is the program running from there?
  exit /b 1
)
mkdir "%OUT%\licenses" || goto :failed
if exist "%MISSING%" del "%MISSING%"

copy /y "%BUILT%\vision-station.exe" "%OUT%\VisionStation.exe" >nul || goto :failed
copy /y "%BUILT%\vision-run.exe" "%OUT%\vision-run.exe" >nul || goto :failed
copy /y runtime\onnxruntime.dll "%OUT%" >nul || goto :failed
copy /y runtime\DirectML.dll "%OUT%" >nul || goto :failed

rem onnxruntime.dll needs the C++ runtime beside it; the programs themselves do not
set "CRT="
for /d %%d in ("%VCToolsRedistDir%x64\Microsoft.VC*.CRT") do set "CRT=%%~fd"
if not defined CRT (
  echo The C++ runtime files of Visual Studio ^(VC\Redist^) were not found.
  exit /b 1
)
for %%f in (msvcp140 msvcp140_1 vcruntime140 vcruntime140_1) do (
  copy /y "%CRT%\%%f.dll" "%OUT%" >nul || goto :failed
)

rem The networks, one by one and never a whole folder: a developer PC may still hold
rem part models made with Ultralytics (AGPL-3.0), which must not be shipped
rem (NOT_SHIPPED in the Python app's packaging\vision_station.spec).
if not defined VS_MODELS set "VS_MODELS=%HERE%\models"
if exist "%VS_MODELS%\ocr\rec_medium.onnx" goto :medium
for %%f in (det_small.onnx rec_small.onnx rec_small.txt) do call :network ocr %%f
goto :other_networks
:medium
for %%f in (det_medium.onnx rec_medium.onnx rec_medium.txt) do call :network ocr %%f
:other_networks
call :network ocr textline_ori.onnx
for %%f in (detect.onnx sr.onnx ESPCN_x2.onnx) do call :network cvai %%f
call :network backbone resnet18_features.onnx
call :network parts parts_general.onnx
for %%f in (vforge.exe WebView2Loader.dll) do call :network forge %%f
rem optional: what a teaching run starts from
if exist "%VS_MODELS%\forge\base_n.vfm" call :network forge base_n.vfm

rem the demo opened at the first start, from the Python app's folder
if not defined VS_DEMO set "VS_DEMO=%HERE%\..\projects\demo_led_panel"
if not exist "%VS_DEMO%\project.json" (
  >> "%MISSING%" echo demo\demo_led_panel
  goto :no_demo
)
robocopy "%VS_DEMO%" "%OUT%\demo\demo_led_panel" /e /xd results dataset __pycache__ /njh /njs /ndl /nfl /np >nul
if errorlevel 8 goto :failed
:no_demo

copy /y packaging\README.txt "%OUT%" >nul || goto :failed
copy /y packaging\LICENSE.txt "%OUT%" >nul || goto :failed
copy /y packaging\THIRD-PARTY.txt "%OUT%\licenses" >nul || goto :failed
copy /y runtime\onnxruntime-LICENSE.txt "%OUT%\licenses" >nul || goto :failed
copy /y runtime\onnxruntime-ThirdPartyNotices.txt "%OUT%\licenses" >nul || goto :failed
robocopy third_party\opencv\share\licenses\opencv5 "%OUT%\licenses\opencv" /e /njh /njs /ndl /nfl /np >nul
if errorlevel 8 goto :failed

rem when and from what this was built; the programs write it to their logs
set "WHEN="
set "COMMIT="
set "CHANGED="
for /f "delims=" %%i in ('powershell -NoProfile -Command "Get-Date -Format 'yyyy-MM-dd HH:mm'"') do set "WHEN=%%i"
for /f "delims=" %%i in ('git rev-parse --short HEAD 2^>nul') do set "COMMIT=%%i"
if not defined COMMIT set "COMMIT=nogit"
for /f "delims=" %%i in ('git status --porcelain 2^>nul') do set "CHANGED=+changes"
> "%OUT%\build_stamp.txt" echo %WHEN% %COMMIT%%CHANGED%

echo.
echo Collected %OUT%
if exist "%MISSING%" (
  echo NOT IN IT, because not on this PC:
  type "%MISSING%"
)
exit /b 0

:network
if not exist "%VS_MODELS%\%1\%2" (
  >> "%MISSING%" echo models\%1\%2
  exit /b 0
)
if not exist "%OUT%\models\%1" mkdir "%OUT%\models\%1"
copy /y "%VS_MODELS%\%1\%2" "%OUT%\models\%1" >nul && exit /b 0
>> "%MISSING%" echo models\%1\%2
exit /b 0

:version
for /f "tokens=2 delims==" %%v in ('findstr /b /c:"version" Cargo.toml') do set "VER=%%~v"
set "VER=%VER: =%"
set "VER=%VER:"=%"
exit /b 0

:not_built
echo Nothing is built yet: run packaging\build.bat without "collect".
exit /b 1
:no_rust
echo rustup was not found. Install it from https://rustup.rs
exit /b 1
:no_runtime
echo ONNX Runtime could not be fetched or unpacked: %URL%
if exist "runtime\%WHEEL%" del "runtime\%WHEEL%"
exit /b 1
:bad_runtime
echo runtime\%WHEEL% is not the file it should be ^(its SHA-256 differs^). Delete it and try again.
exit /b 1
:failed
echo Build failed.
exit /b 1
