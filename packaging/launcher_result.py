"""VisionResult.exe starts here (see vision_station.spec): the result-only
program, opening an application package (.vsp)."""
import multiprocessing
import sys

from vision_station.results_app.app import main  # noqa: E402

if __name__ == "__main__":
    multiprocessing.freeze_support()   # an engine process starts here, not a window
    sys.exit(main())
