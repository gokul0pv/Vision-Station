@echo off
rem Builds the OpenCV the app links with, for Windows x86_64: 5.1.0, the version
rem of the Python app's opencv-contrib-python 5.1.0.95, as static libraries in
rem third_party\opencv. The same as tools\build_opencv.sh does on a Mac, plus what
rem that package has on Windows (Intel IPP, CLAPACK, DirectShow cameras).
rem   tools\build_opencv.bat                    fetches the source (156 MB) first
rem   tools\build_opencv.bat <source folder>    the unpacked opencv_contrib_python-5.1.0.95
rem Needs Visual Studio 2022 (or its Build Tools) with C++, cmake, and the internet:
rem OpenCV's own build fetches Intel IPP.
rem NOT TRIED ON WINDOWS.
setlocal
set "HERE=%~dp0.."
for %%d in ("%HERE%") do set "HERE=%%~fd"
set "WORK=%HERE%\third_party\build"
set "OUT=%HERE%\third_party\opencv"
set "NAME=opencv_contrib_python-5.1.0.95"
set "URL=https://files.pythonhosted.org/packages/54/a8/dcbed7c46ba4a83cc15cfe091b3245c1789f825fd9147aa5daffa81e8fa3/%NAME%.tar.gz"
set "SHA=68e98c989685db112c28e7e921c783324cd3b14ffc0b188ae5ea59fbbfca9bfc"

set "SRC=%~f1"
if not "%~1"=="" goto :have_source
set "SRC=%HERE%\third_party\source\%NAME%"
if exist "%SRC%\opencv\CMakeLists.txt" goto :have_source
if not exist "%HERE%\third_party\source" mkdir "%HERE%\third_party\source"
set "PACK=%HERE%\third_party\source\%NAME%.tar.gz"
if not exist "%PACK%" curl -L --fail -o "%PACK%" "%URL%" || goto :no_source
certutil -hashfile "%PACK%" SHA256 | findstr /i /x "%SHA%" >nul || goto :bad_source
tar -xzf "%PACK%" -C "%HERE%\third_party\source" || goto :no_source
:have_source
if not exist "%SRC%\opencv\CMakeLists.txt" (
  echo No OpenCV source in "%SRC%".
  exit /b 1
)

rem cmake: on the PATH, or the one Visual Studio brings
set "CMAKE=cmake"
where cmake >nul 2>&1 && goto :have_cmake
set "PATH=%PATH%;%ProgramFiles(x86)%\Microsoft Visual Studio\Installer"
set "VS="
for /f "usebackq delims=" %%i in (`vswhere -latest -products * -property installationPath`) do set "VS=%%i"
set "CMAKE=%VS%\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
if not exist "%CMAKE%" (
  echo cmake was not found. Install it, or "C++ CMake tools for Windows" in Visual Studio.
  exit /b 1
)
:have_cmake

rem Folders as on a Mac: crates\vs-cv\build.rs looks in include\opencv5, lib and
rem lib\opencv5\3rdparty. The C++ runtime is inside (/MT), as packaging\build.bat
rem builds the program: both must be the same.
if not exist "%WORK%" mkdir "%WORK%"
"%CMAKE%" -S "%SRC%\opencv" -B "%WORK%" -A x64 -DBUILD_SHARED_LIBS=OFF ^
  "-DCMAKE_INSTALL_PREFIX=%OUT%" ^
  "-DOPENCV_EXTRA_MODULES_PATH=%SRC%\opencv_contrib\modules" ^
  -DOPENCV_INCLUDE_INSTALL_PATH=include/opencv5 -DOPENCV_LIB_INSTALL_PATH=lib ^
  -DOPENCV_LIB_ARCHIVE_INSTALL_PATH=lib -DOPENCV_3P_LIB_INSTALL_PATH=lib/opencv5/3rdparty ^
  -DOPENCV_LICENSES_INSTALL_PATH=share/licenses/opencv5 -DBUILD_WITH_STATIC_CRT=ON ^
  -DBUILD_LIST=core,imgproc,imgcodecs,geometry,calib,features,flann,objdetect,photo,dnn,dnn_superres,wechat_qrcode,videoio,video ^
  -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_opencv_apps=OFF ^
  -DBUILD_JAVA=OFF -DBUILD_opencv_python3=OFF -DWITH_FFMPEG=OFF -DWITH_VTK=OFF ^
  -DWITH_MSMF=OFF -DWITH_OBSENSOR=OFF -DWITH_DIRECTX=OFF -DWITH_IPP=ON ^
  -DWITH_OPENEXR=OFF -DWITH_OPENCL=OFF -DBUILD_ZLIB=ON -DBUILD_PNG=ON -DBUILD_JPEG=ON ^
  -DBUILD_TIFF=ON -DBUILD_WEBP=ON -DWITH_OPENJPEG=OFF -DWITH_JASPER=OFF -DWITH_AVIF=OFF || goto :failed
"%CMAKE%" --build "%WORK%" --config Release --parallel || goto :failed
"%CMAKE%" --install "%WORK%" --config Release || goto :failed

rem what vs-cv's build looks for
if not exist "%OUT%\include\opencv5\opencv2\core.hpp" goto :layout
if not exist "%OUT%\lib\opencv_core510.lib" goto :layout
if not exist "%OUT%\lib\opencv5\3rdparty\zlib.lib" goto :layout
rem without Intel IPP the build passes too, but the Python app on Windows has it
if not exist "%OUT%\lib\opencv5\3rdparty\ippicv*.lib" (
  echo Intel IPP is missing: OpenCV's build could not fetch it. Pictures would be
  echo computed another way than in the Python app. Delete third_party\build and try again.
  exit /b 1
)
echo.
echo Built %OUT%
exit /b 0

:no_source
echo The OpenCV source could not be fetched or unpacked: %URL%
if exist "%PACK%" del "%PACK%"
exit /b 1
:bad_source
echo %PACK% is not the file it should be (its SHA-256 differs). Delete it and try again.
exit /b 1
:layout
echo OpenCV was built, but its files are not where crates\vs-cv\build.rs looks: %OUT%
exit /b 1
:failed
echo The OpenCV build failed.
exit /b 1
