Vision Station
==============

Start:         VisionStation.exe
Check this PC: VisionStation.exe --check      what is there and what is missing,
               written to logs\check.txt
One picture:   vision-run.exe package.vsp picture.png      runs an exported job
               without windows; "vision-run.exe -h" shows its options

Your work:     the projects folder beside VisionStation.exe (made at the first
               start, with a demo inside); logs in the logs folder, taught parts
               in part_library. An update or an uninstall leaves the three alone.
Your settings: %APPDATA%\VisionStation\QuickBuild.json

Settings (the gear, top right) holds the camera's IP address and every camera
setting, where result pictures are saved, the line connection, appearance and
Operator Mode. Close Pylon Viewer before starting: a GigE camera accepts one
program at a time.

What the PC needs
-----------------
Windows 10 version 1903 or later, 64 bit. Then only for these:
- Basler cameras: the pylon software from baslerweb.com. It is NOT in this
  package. Other cameras work without it.
- The trainer's window: Microsoft Edge WebView2. Windows 11 has
  it; on Windows 10 it may have to be installed.

Trained models and text reading run on the graphics card when there is one. To
keep them on the processor, start from a command prompt with
    set VS_DEVICE=CPU
    VisionStation.exe

Beside the Python version
-------------------------
Both can be on one PC, but only one can hold the camera, the light and the line
at a time. At its first start this version takes over the Python version's
settings, with its list of recent project folders. A project opened from there
is changed for both: copy the folder first if you want to compare them.

Licences: LICENSE.txt, and the licenses folder for everything used in here.
