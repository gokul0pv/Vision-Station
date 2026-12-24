@echo off
rem Builds dist\VisionStation-<version>-Setup.exe (Start menu and desktop shortcuts,
rem uninstaller). The program needs nothing installed: copying dist\program to a PC
rem is enough.
rem   packaging\package.bat               build and collect first, then the setup
rem   packaging\package.bat nobuild       use dist\program as it is
rem   ... and "incomplete" as last word   make a setup although dist\missing.txt
rem                                       names networks that are not in it
rem NOT TRIED ON WINDOWS.
setlocal
for %%d in ("%~dp0..") do set "HERE=%%~fd"
cd /d "%HERE%" || exit /b 1
set "BUILD=yes"
set "PARTIAL="
for %%a in (%*) do (
  if /i "%%~a"=="nobuild" set "BUILD="
  if /i "%%~a"=="incomplete" set "PARTIAL=yes"
)
if defined BUILD (
  call packaging\build.bat || exit /b 1
)
if not exist dist\program\VisionStation.exe (
  echo dist\program\VisionStation.exe is missing. Run packaging\build.bat first.
  exit /b 1
)
for %%d in (projects part_library logs) do if exist "dist\program\%%d" (
  echo dist\program\%%d exists: the program was started there. Move it away first, or it
  echo would be on every PC this setup is run on.
  exit /b 1
)
if exist dist\missing.txt if not defined PARTIAL (
  echo Not in dist\program:
  type dist\missing.txt
  echo Add them and run packaging\build.bat collect, or add the word incomplete.
  exit /b 1
)

rem Inno Setup 6: KLTCG_ISCC, the private copy, or a normal install
set "ISCC=%KLTCG_ISCC%"
if not defined ISCC if exist "%LOCALAPPDATA%\KltcgInno\ISCC.exe" set "ISCC=%LOCALAPPDATA%\KltcgInno\ISCC.exe"
if not defined ISCC if exist "%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe" set "ISCC=%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe"
if not defined ISCC if exist "%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe" set "ISCC=%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe"
if not defined ISCC (
  echo Inno Setup 6 not found. Install it, or set KLTCG_ISCC to ISCC.exe.
  exit /b 1
)

for /f "tokens=2 delims==" %%v in ('findstr /b /c:"version" Cargo.toml') do set "VER=%%~v"
set "VER=%VER: =%"
set "VER=%VER:"=%"

"%ISCC%" /Q /DAppVersion=%VER% packaging\VisionStation.iss || (
  echo Setup build failed.
  exit /b 1
)
echo.
echo Built dist\VisionStation-%VER%-Setup.exe
exit /b 0
