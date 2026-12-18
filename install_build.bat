@echo off
cd /d "%~dp0"
rem Puts the last build (build\dist_new) into dist\VisionStation once Vision Station
rem and Vision Result are closed -- projects and logs there are kept.
python packaging\build.py --install-only %*
pause
