"""Vision Result: the result-only program.

Opens an exported application package (.vsp) and runs it on the line --
camera, light, barcode, one job at a time, XML, result pictures, the line
connection -- and shows the results. Nothing can be taught here: jobs are
taught in Vision Station and exported (File > Export Package).

    python -m vision_station.results_app [package.vsp]
    VisionResult.exe [package.vsp]

A job whose pictures come from a folder or files that are not on this PC says
so ("the exact job location is not set") and is changed here with Change
source; the change is kept for that package on this PC.
"""
