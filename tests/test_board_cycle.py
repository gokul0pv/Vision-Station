"""One scanned board through every job, one picture each, with Undo; and the
XML file written for each board (Settings > XML).

    python -m pytest tests/test_board_cycle.py -q
"""
import glob
import os
import shutil
import sys
import time
import xml.etree.ElementTree as ET

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QSettings                        # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox     # noqa: E402

from vision_station.core import xml_report                  # noqa: E402
from vision_station.core.board_cycle import BoardCycle      # noqa: E402
from vision_station.ui import main_window as V              # noqa: E402

GOOD = os.path.join(HERE, "projects", "demo_led_panel", "good.png")
BAD = os.path.join(HERE, "projects", "demo_led_panel", "bad.png")
CODE = "FIC12345678"


# ---------------------------------------------------------------- the cycle
def _jobs(n=3):
    return [{"pid": "p%d" % i, "name": "Side %d" % i} for i in range(1, n + 1)]


def test_a_cycle_takes_each_job_once_in_order():
    c = BoardCycle(CODE, _jobs())
    assert c.begin() == "p1"
    assert c.begin() is None, "a second picture started while one is being taken"
    assert not c.accept("p2", {"verdict": "PASS"}), "job 2 took job 1's picture"
    assert c.accept("p1", {"verdict": "PASS"})
    assert not c.accept("p1", {"verdict": "PASS"}), "one job, two pictures"
    assert c.current()["pid"] == "p2" and c.taken == 1
    assert c.begin() == "p2"
    assert c.accept("p2", {"verdict": "FAIL"})
    assert c.begin() == "p3"
    assert c.accept("p3", {"verdict": "PASS"})
    assert c.done and c.verdict() == "FAIL"


def test_undo_takes_back_only_the_last_job():
    c = BoardCycle(CODE, _jobs())
    for pid in ("p1", "p2"):
        c.begin()
        c.accept(pid, {"verdict": "PASS", "id": pid}, ["/x/%s.jpg" % pid])
    pid, res, saved = c.undo()
    assert pid == "p2" and res["id"] == "p2" and saved == ["/x/p2.jpg"]
    assert c.current()["pid"] == "p2" and c.taken == 1 and "p1" in c.results
    assert c.begin() == "p2"
    assert c.undo() is None, "undone while its picture was being taken"


def test_a_board_passes_only_when_every_job_passes():
    c = BoardCycle(CODE, _jobs(2))
    c.begin()
    c.accept("p1", {"verdict": "PASS"})
    assert c.verdict() == "FAIL", "a board with a job not taken passed"
    c.begin()
    c.accept("p2", {"verdict": "PASS"})
    assert c.verdict() == "PASS"


def test_a_failed_grab_waits_for_the_same_job():
    c = BoardCycle(CODE, _jobs(2))
    c.begin()
    assert c.failed("p1")
    assert c.current()["pid"] == "p1" and c.begin() == "p1"


# ---------------------------------------------------------------- XML
def test_the_xml_has_the_serial_and_the_result(tmp_path):
    cfg = {"enabled": True, "pickup_folder": str(tmp_path / "pick"),
           "archive_folder": str(tmp_path / "arch"), "keep_days": 90}
    paths, errors = xml_report.write(cfg, CODE, "PASS",
                                     [{"name": "Top", "verdict": "PASS"}], "Chassis")
    assert not errors and len(paths) == 2
    for p in paths:
        root = ET.parse(p).getroot()
        assert root.tag == "InspectionResult"
        assert root.findtext("SerialNo") == CODE and root.findtext("Result") == "PASS"
        assert os.path.basename(p).startswith(CODE + "_")
    assert not glob.glob(str(tmp_path / "*" / ("*" + xml_report.TMP_SUFFIX)))
    # the same board twice in a second: two files, not one overwritten
    paths2, _ = xml_report.write(cfg, CODE, "FAIL")
    assert set(paths2).isdisjoint(paths)
    assert ET.parse(paths2[0]).getroot().findtext("Result") == "FAIL"


def test_the_archive_keeps_three_months_at_least(tmp_path):
    arch = tmp_path / "arch"
    arch.mkdir()
    old, recent, other = arch / "old.xml", arch / "recent.xml", arch / "old.txt"
    for f in (old, recent, other):
        f.write_text("x")
    now = time.time()
    os.utime(str(old), (now - 100 * 86400,) * 2)
    os.utime(str(recent), (now - 80 * 86400,) * 2)
    os.utime(str(other), (now - 300 * 86400,) * 2)
    assert xml_report.purge(str(arch), keep_days=30, now=now) == 1, \
        "fewer than three months kept"
    assert not old.exists() and recent.exists() and other.exists()


def test_xml_settings_never_keep_less_than_three_months(tmp_path):
    qs = QSettings(str(tmp_path / "s.ini"), QSettings.IniFormat)
    xml_report.save(qs, {"enabled": True, "keep_days": 10})
    assert xml_report.load(qs)["keep_days"] == xml_report.MIN_KEEP_DAYS


# ---------------------------------------------------------------- on screen
@pytest.fixture(scope="session")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def qb(qapp, tmp_path, monkeypatch):
    shutil.copytree(os.path.join(HERE, "projects", "demo_led_panel"),
                    str(tmp_path / "projects" / "demo_led_panel"),
                    ignore=shutil.ignore_patterns("results", "dataset"))
    ini = str(tmp_path / "settings.ini")
    monkeypatch.setattr(V.QuickBuild, "_settings",
                        lambda self: QSettings(ini, QSettings.IniFormat))
    monkeypatch.setattr(QMessageBox, "question",
                        staticmethod(lambda *a, **k: QMessageBox.Yes))
    w = V.QuickBuild(str(tmp_path / "projects"))
    w.show()
    QApplication.processEvents()
    yield w
    w.dirty.clear()
    w.cycle = w.last_cycle = None
    w.close()
    QApplication.processEvents()


def _three_jobs(qb, tmp_path):
    qb.new_application("Board", GOOD)
    qb.add_job("Top", GOOD)
    qb.add_job("Bottom", GOOD)
    pics = str(tmp_path / "pictures")
    qb.station.result_images.configure({"folder": pics, "which": "all", "annotated": True})
    qb.apply_barcode({"enabled": True, "prefix": "FIC", "length": 11, "auto_run": True,
                      "one_job_at_a_time": True})
    qb.apply_xml({"enabled": True, "pickup_folder": str(tmp_path / "pickup"),
                  "archive_folder": str(tmp_path / "archive"), "keep_days": 90})
    for pid in qb.station.sources:
        qb.station.sources[pid].use_files([GOOD])
    return [j["pid"] for j in qb.station.jobs], pics


def _settle(qb):
    qb.station.wait(60)
    for _ in range(5):
        QApplication.processEvents()


def test_a_scan_takes_one_job_then_waits_for_the_next(qb, tmp_path):
    pids, _pics = _three_jobs(qb, tmp_path)
    assert qb.barcode_scanned(CODE)
    _settle(qb)
    c = qb.cycle
    assert c is not None and c.taken == 1 and c.current()["pid"] == pids[1]
    assert set(qb.station.last) == {pids[0]}, "more than the first job was inspected"
    assert qb.boardPanel.isVisible() and qb.boardPanel.spinner.spinning()
    assert "Pictures 1 / 3" in qb.boardPanel.count.text()
    assert "Job 2 of 3" in qb.boardPanel.next.text()
    # a new board is refused until this one is finished
    assert not qb.barcode_scanned("FIC99999999")
    assert qb.cycle is c and "not finished" in qb.barcodeBar.state.text()
    assert not glob.glob(str(tmp_path / "pickup" / "*.xml")), "XML before the board was done"
    qb.capture_next()
    _settle(qb)
    qb.run_once()                            # F5 / Run: the board's next job
    _settle(qb)
    assert qb.cycle is None and qb.last_cycle.done and qb.last_cycle.verdict() == "PASS"
    xmls = glob.glob(str(tmp_path / "pickup" / "*.xml"))
    assert len(xmls) == 1 and glob.glob(str(tmp_path / "archive" / "*.xml"))
    root = ET.parse(xmls[0]).getroot()
    assert root.findtext("SerialNo") == CODE and root.findtext("Result") == "PASS"
    assert len(root.find("Jobs")) == 3
    # the next board can be scanned now
    assert qb.barcode_scanned("FIC99999999")
    _settle(qb)
    assert qb.cycle.code == "FIC99999999"


def test_undo_deletes_the_wrong_picture_and_takes_the_job_again(qb, tmp_path):
    from vision_station.core.result_images import day_folder
    pids, pics = _three_jobs(qb, tmp_path)
    assert qb.barcode_scanned(CODE)
    _settle(qb)
    qb.station.sources[pids[1]].use_files([BAD])     # the board placed the wrong way
    qb.capture_next()
    _settle(qb)
    assert pids[1] in qb.station.last and qb.cycle.taken == 2
    qb.station.result_images.flush()
    folder = os.path.join(pics, day_folder(), CODE)
    assert len(glob.glob(os.path.join(folder, "*.jpg"))) == 2
    counted = sum(qb.station.counts.values())
    assert qb.undo_last_job()
    qb.station.result_images.flush()
    left = glob.glob(os.path.join(folder, "*.jpg"))
    assert len(left) == 1 and "Job_1" in os.path.basename(left[0]), \
        "the wrong picture was not deleted, or the first was"
    assert sum(qb.station.counts.values()) == counted - 1
    assert pids[1] not in qb.station.last
    assert qb.cycle.taken == 1 and qb.cycle.current()["pid"] == pids[1]
    assert pids[0] in qb.cycle.results, "the first job's picture was not kept"
    qb.station.sources[pids[1]].use_files([GOOD])
    qb.capture_next()
    _settle(qb)
    qb.capture_next()
    _settle(qb)
    assert qb.last_cycle.verdict() == "PASS"
    xml = glob.glob(str(tmp_path / "pickup" / "*.xml"))
    assert ET.parse(xml[0]).getroot().findtext("Result") == "PASS"


def test_one_failed_job_fails_the_board(qb, tmp_path):
    import cv2
    import numpy as np
    pids, _ = _three_jobs(qb, tmp_path)
    blank = str(tmp_path / "blank.png")
    cv2.imwrite(blank, np.zeros((480, 640, 3), np.uint8))     # no board at all
    qb.station.sources[pids[2]].use_files([blank])
    assert qb.barcode_scanned(CODE)
    _settle(qb)
    for _ in range(2):
        qb.capture_next()
        _settle(qb)
    assert qb.last_cycle.verdict() == "FAIL"
    xml = glob.glob(str(tmp_path / "pickup" / "*.xml"))
    assert ET.parse(xml[0]).getroot().findtext("Result") == "FAIL"


def test_a_cancelled_board_writes_no_xml(qb, tmp_path):
    _three_jobs(qb, tmp_path)
    assert qb.barcode_scanned(CODE)
    _settle(qb)
    assert qb.cancel_board()
    assert qb.cycle is None
    assert not glob.glob(str(tmp_path / "pickup" / "*.xml"))
    assert qb.barcode_scanned("FIC99999999")
    _settle(qb)


# ---------------------------------------------------------------- job folders
def test_a_job_folder_gives_the_oldest_picture_once(tmp_path):
    folder = tmp_path / "Job 1"
    folder.mkdir()
    old, new = folder / "b.png", folder / "a.png"
    shutil.copy(GOOD, old)
    shutil.copy(BAD, new)
    os.utime(old, (time.time() - 60, time.time() - 60))
    os.utime(new, (time.time() - 30, time.time() - 30))
    img, path, err = V.take_image(str(folder))
    assert img is not None and not err and path == str(old)
    assert not old.exists(), "the picture stayed and would be inspected again"
    img, path, err = V.take_image(str(folder))
    assert path == str(new) and not new.exists()
    img, path, err = V.take_image(str(folder))
    assert img is None and "no images" in err


def test_an_unreadable_picture_is_put_aside(tmp_path):
    folder = tmp_path / "Job 1"
    folder.mkdir()
    bad = folder / "x.png"
    bad.write_bytes(b"not a picture")
    os.utime(bad, (time.time() - 60, time.time() - 60))
    img, _p, err = V.take_image(str(folder), wait_s=0.2)
    assert img is None and "unreadable" in err
    assert not bad.exists() and (folder / "x.png.unreadable").exists()
    assert V.take_image(str(folder))[0] is None, "a bad file blocked the queue"


def test_the_job_folder_choice_is_saved_with_the_job(tmp_path):
    class P:
        spec = {}
        reference = None
    src = V.ImageSource(P())
    src.use_folder(str(tmp_path), consume=True)
    spec = src.to_spec()
    assert spec["consume"] is True
    again = V.ImageSource.from_spec(P(), spec)
    assert again.mode == "folder" and again.consume and again.waiting()
    src.use_folder(str(tmp_path))
    assert "consume" not in src.to_spec()


def test_a_board_takes_each_job_when_its_picture_lands(qb, tmp_path):
    pids, _pics = _three_jobs(qb, tmp_path)
    folders = []
    for i, pid in enumerate(pids, 1):
        f = tmp_path / ("Job %d" % i)
        f.mkdir()
        folders.append(f)
        qb.station.sources[pid].use_folder(str(f), consume=True)
    shutil.copy(GOOD, folders[1] / "early.png")     # job 2's picture, before its turn
    assert qb.barcode_scanned(CODE)
    _settle(qb)
    c = qb.cycle
    assert c.taken == 0, "job 1 was inspected with no picture in its folder"
    assert (folders[1] / "early.png").exists(), "job 2's picture was taken for job 1"
    shutil.copy(GOOD, folders[0] / "one.png")
    for _ in range(3):                               # job 1 lands -> job 1, then job 2
        qb._watch_job_folder()
        _settle(qb)
    assert c.taken == 2 and c.current()["pid"] == pids[2]
    assert not list(folders[0].iterdir()) and not list(folders[1].iterdir())
    shutil.copy(GOOD, folders[2] / "three.png")
    qb._watch_job_folder()
    _settle(qb)
    assert qb.cycle is None and qb.last_cycle.done and qb.last_cycle.verdict() == "PASS"
    assert not list(folders[2].iterdir())


class _Camera:
    """A stand-in camera: get_frame() returns the given picture."""
    def __init__(self, img):
        self.img = img
        self.taken = 0

    def get_frame(self):
        self.taken += 1
        return None if self.img is None else self.img.copy()


def test_a_camera_fed_job_folder_is_saved_with_the_job(tmp_path):
    class P:
        spec = {}
        reference = None
    src = V.ImageSource(P())
    src.use_folder(str(tmp_path), consume=True, camera_feed=True, camera=2)
    spec = src.to_spec()
    assert spec["camera_feed"] is True and spec["camera"] == 2
    again = V.ImageSource.from_spec(P(), spec)
    assert again.fed_by_camera() and again.camera_index == 2 and again.uses_camera()
    assert not again.waiting(), "a camera-fed folder waited for a picture to land"
    src.use_folder(str(tmp_path), consume=False, camera_feed=True)
    assert "camera_feed" not in src.to_spec(), "a plain folder kept the camera"


def test_the_camera_puts_its_picture_in_the_job_folder_and_it_is_taken(tmp_path, monkeypatch):
    from vision_station.core import imio
    class P:
        spec = {}
        reference = None
    folder = tmp_path / "Job 1"
    folder.mkdir()
    cam = _Camera(imio.imread(GOOD))
    src = V.ImageSource(P())
    src.use_folder(str(folder), consume=True, camera_feed=True)
    src.camera_factory = lambda i: cam
    seen = []
    real = V.take_image

    def spy(f, wait_s=V.WRITE_WAIT_S, path=None):
        seen.append(sorted(os.listdir(f)))
        return real(f, wait_s, path)
    monkeypatch.setattr(V, "take_image", spy)
    shutil.copy(BAD, folder / "someone_else.png")   # not the picture Capture asked for
    img = src.grab()
    assert img is not None and not src.last_error and cam.taken == 1
    assert img.shape == imio.imread(GOOD).shape
    assert any(n.startswith("camera0_") and n.endswith(".bmp") for n in seen[0]), \
        "the camera's picture was never in the job folder"
    assert sorted(os.listdir(folder)) == ["someone_else.png"], \
        "the camera's picture stayed, or another picture was taken in its place"
    cam.img = None
    assert src.grab() is None and "no image" in src.last_error
    assert sorted(os.listdir(folder)) == ["someone_else.png"]


def test_a_board_captures_a_camera_fed_job_without_waiting(qb, tmp_path):
    from vision_station.core import imio
    pids, _pics = _three_jobs(qb, tmp_path)
    cam = _Camera(imio.imread(GOOD))
    folders = []
    for i, pid in enumerate(pids, 1):
        f = tmp_path / ("Job %d" % i)
        f.mkdir()
        folders.append(f)
        src = qb.station.sources[pid]
        src.use_folder(str(f), consume=True, camera_feed=True)
        src.camera_factory = lambda i: cam
    assert qb.barcode_scanned(CODE)                 # auto run: job 1 at once
    _settle(qb)
    assert qb.cycle.taken == 1
    for _ in range(2):
        assert qb.capture_next()
        _settle(qb)
    assert qb.cycle is None and qb.last_cycle.done and qb.last_cycle.verdict() == "PASS"
    assert cam.taken == 3 and not any(list(f.iterdir()) for f in folders)


# ---------------------------------------------------------------- the scanner's loop
def test_one_code_one_board_and_read_again(qb, tmp_path, monkeypatch):
    """A finished board left under the reader is not inspected again; Read
    again takes it (its result deleted); a cancelled board waits for Read
    again; the open board's own code repeated is not beeped at."""
    pids, _pics = _three_jobs(qb, tmp_path)
    qb.apply_barcode(dict(qb.station.barcode.cfg, mode="auto", auto_trigger="always"))
    beeps = []
    monkeypatch.setattr(QApplication, "beep", staticmethod(lambda: beeps.append(1)))
    assert qb.scan_loop()["stage"] == "wait" and qb.scan_loop()["step"] == 0
    qb._auto_scanned(CODE)
    _settle(qb)
    assert qb.cycle is not None and qb.scan_loop()["stage"] == "board"
    assert qb.autoScanner.held_code() == CODE
    qb.barcode_scanned(CODE, scanner=True)       # the same board's code again
    assert not beeps and qb.cycle.code == CODE
    qb.barcode_scanned("FIC99999999", scanner=True)
    qb.barcode_scanned("FIC99999999", scanner=True)
    assert len(beeps) == 1, "a code sent over and over beeped on and on"
    for _ in range(2):
        qb.capture_next()
        _settle(qb)
    assert qb.cycle is None and qb.last_cycle.done
    # still under the reader: the reader sees it again (held) -> no new board
    qb._auto_held(CODE)
    loop = qb.scan_loop()
    assert loop["stage"] == "held" and loop["can_read_again"]
    assert qb.cycle is None
    # its result deleted, the same board wanted again: Read again
    assert qb.read_again()
    assert qb.autoScanner.held_code() is None and qb.scan_loop()["stage"] == "wait"
    qb._auto_scanned(CODE)
    _settle(qb)
    assert qb.cycle is not None and qb.cycle.code == CODE
    # cancelled: held, nothing starts by itself
    assert qb.cancel_board(ask=False)
    assert qb.autoScanner.held_code() == CODE
    assert qb.scan_loop()["can_read_again"]
    assert qb.read_again()
    qb._auto_scanned(CODE)
    _settle(qb)
    assert qb.cycle is not None and qb.cycle.code == CODE
    qb.cancel_board(ask=False)


def test_a_code_dropped_while_busy_is_not_held(qb, tmp_path):
    _three_jobs(qb, tmp_path)
    qb.apply_barcode(dict(qb.station.barcode.cfg, mode="auto", auto_trigger="always"))
    qb.station.barcode.pending = "FIC00000000"   # not ready for a board
    qb._auto_scanned(CODE)
    assert qb.autoScanner.held_code() is None, "a dropped code was held: stuck"
    qb.station.barcode.pending = None


def test_scan_button_reads_only_when_pressed(qb, tmp_path, monkeypatch):
    """Read the code: When Scan is pressed -- a board under the reader when
    the program opens is not started; Scan takes it, and takes the same
    board again after it was finished (its result deleted)."""
    import time as _t
    _three_jobs(qb, tmp_path)
    qb.apply_barcode(dict(qb.station.barcode.cfg, mode="auto", auto_trigger="button",
                          auto_scan_s=5))
    qb.autoScanner.state = ("ok", "COM8 9600 even")
    assert not qb._auto_ready(), "the reader reads before Scan"
    qb._auto_scanned(CODE)                       # read anyway (a stray line)
    _settle(qb)
    assert qb.cycle is None, "a board started without Scan"
    loop = qb.scan_loop()
    assert loop["button"] and loop["can_scan"] and loop["stage"] == "wait"
    assert qb.scan_now()
    assert qb._auto_ready() and qb.scan_loop()["stage"] == "scanning"
    qb._auto_scanned(CODE)
    _settle(qb)
    assert qb.cycle is not None and qb.cycle.code == CODE
    assert not qb.scan_now(), "Scan took a new board while one is open"
    for _ in range(2):
        qb.capture_next()
        _settle(qb)
    assert qb.cycle is None and not qb._auto_ready()
    assert qb.scan_now()                         # the same board once more
    qb._auto_scanned(CODE)
    _settle(qb)
    assert qb.cycle is not None and qb.cycle.code == CODE
    qb.cancel_board(ask=False)
    # nothing read within the Scan time: it stops and says so
    assert qb.scan_now()
    qb._scan_until = _t.monotonic() - 0.1
    qb._arm_auto_scanner()
    assert not qb._auto_ready() and "No code read" in qb.barcodeBar.state.text()


def _two_sides_no_barcode(qb, tmp_path, one_by_one=True, one_camera=True):
    """A front and a back. one_camera: both taken by the same camera (each
    job's camera puts its picture in its own job folder); else each job has
    its own picture file and they can be inspected together."""
    from vision_station.core import imio
    qb.new_application("Board", GOOD)      # its first job: the front
    qb.add_job("Back", GOOD)
    qb.station.result_images.configure({"folder": str(tmp_path / "pictures"), "which": "all",
                                        "annotated": True})
    qb.apply_barcode({"enabled": False, "prefix": "FIC", "length": 11, "auto_run": True,
                      "one_job_at_a_time": one_by_one})
    qb.apply_xml({"enabled": True, "pickup_folder": str(tmp_path / "pickup"),
                  "archive_folder": str(tmp_path / "archive"), "keep_days": 90})
    cam = _Camera(imio.imread(GOOD))
    for i, pid in enumerate(qb.station.sources, 1):
        src = qb.station.sources[pid]
        if one_camera:
            f = tmp_path / ("Side %d" % i)
            f.mkdir()
            src.use_folder(str(f), consume=True, camera_feed=True)
            src.camera_factory = lambda _i: cam
        else:
            src.use_files([GOOD])
    return [j["pid"] for j in qb.station.jobs]


def test_without_barcode_run_takes_front_then_back(qb, tmp_path):
    """One camera, a job per side: Run took the front and the back at once
    when barcodes were off. Run now takes one side; the next Run the other."""
    pids = _two_sides_no_barcode(qb, tmp_path)
    assert len(pids) == 2
    qb.run_once()
    _settle(qb)
    assert set(qb.station.last) == {pids[0]}, "front and back were taken together"
    c = qb.cycle
    assert c is not None and c.taken == 1 and c.current()["pid"] == pids[1]
    assert qb.boardPanel.isVisible()
    assert "Job 2 of 2" in qb.boardPanel.next.text()
    qb.run_once()
    _settle(qb)
    assert set(qb.station.last) == {pids[0], pids[1]}
    assert qb.cycle is None and qb.last_cycle.done and qb.last_cycle.verdict() == "PASS"
    assert not glob.glob(str(tmp_path / "pickup" / "*.xml")), "XML with no serial"
    qb.run_once()                                # the next board starts at the front
    _settle(qb)
    assert qb.cycle is not None and qb.cycle.taken == 1


def test_without_barcode_jobs_with_their_own_pictures_run_together(qb, tmp_path):
    """Jobs that do not share a camera (files, job folders, a camera each)
    are inspected together by one Run, as before."""
    pids = _two_sides_no_barcode(qb, tmp_path, one_camera=False)
    qb.run_once()
    _settle(qb)
    assert set(qb.station.last) == set(pids) and qb.cycle is None


def test_without_barcode_one_job_at_a_time_off_runs_every_job(qb, tmp_path):
    pids = _two_sides_no_barcode(qb, tmp_path, one_by_one=False)
    qb.run_once()
    _settle(qb)
    assert set(qb.station.last) == set(pids) and qb.cycle is None
