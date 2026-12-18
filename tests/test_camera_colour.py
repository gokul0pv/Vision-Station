"""Regression tests for saturated highlights and the operator's color reset."""
import numpy as np
import pytest

from test_board_cycle import qapp, qb  # noqa: F401
from test_end_to_end import FakeCam, Line
from test_light import opener_for
from vision_station.hardware.camera import CameraSettings, balance_on_white
from vision_station.ui import settings_dialog as settings


def test_failed_balance_restores_original_channels_even_after_a_write():
    line = Line()
    line.gains = [2.1, 1.0, 3.1]
    original = line.gains.copy()
    frames = iter([np.full((100, 100, 3), color, np.uint8)
                   for color in ((72, 130, 89), (95, 125, 109))])
    ok, _ = balance_on_white(FakeCam(line).call, lambda: next(frames), steps=1)
    assert not ok and line.gains == original


def test_a_clipped_patch_never_saves_a_green_cast():
    line = Line()
    line.gains = [2.1, 1.0, 3.1]
    white = np.full((100, 100, 3), 255, np.uint8)
    ok, _ = balance_on_white(FakeCam(line).call, lambda: white)
    assert not ok and line.gains == [2.1, 1.0, 3.1]


def test_ai_reference_dims_clipped_green_and_keeps_new_camera_gains(qb, monkeypatch):
    from vision_station.ui import main_window
    from vision_station.core import light_tuning
    line = Line()
    line.sensor = True
    line.lamp = 4
    line.gains = [.969, 1, .969]
    opened = []
    monkeypatch.setattr(main_window, "open_camera", lambda i: opened.append(i) or FakeCam(line))
    monkeypatch.setattr(light_tuning, "ai_stats", lambda img: dict(parts=None, text=None))
    qb.station.light._opener = opener_for(line.dev)
    qb.apply_light({"enabled": True, "port": "COM7", "always_on": False,
                    "on_before_ms": 0}, save=False)
    got = qb.ai_reference("Teach", camera=2)
    assert got and opened == [2] and (True, 24) in line.grabs
    assert np.ptp(got["image"].mean((0, 1))) < 4
    saved = settings.load_camera_settings(qb._settings(), 2)
    assert saved.balance_red > 4 and saved.balance_blue > 2
    assert not saved.neutral_balance and not saved.auto_white_balance


@pytest.mark.parametrize("succeeds", [True, False])
def test_settings_reset_measures_selected_camera_and_preserves_other_settings(qb, succeeds):
    line = Line()
    line.sensor = True
    line.lamp = 4.0  # the green reference channel clips at level 96
    if not succeeds:
        line.base.fill(0)
    light = qb.station.light
    light._opener = opener_for(line.dev)
    qb.apply_light({"enabled": True, "port": "COM7", "brightness": [29] * 4,
                    "set_brightness": True, "always_on": False, "on_before_ms": 0}, save=False)
    s = CameraSettings()
    s.address, s.exposure_ms = "camera-one", 22.75
    s.auto_white_balance = False
    s.balance_red = s.balance_blue = 0.969
    qs = qb._settings()
    settings.save_camera_settings(qs, 1, s)
    other = qs.value("camera0/settings")
    opened = []
    dlg = settings.SettingsDialog(qs=qs, qb=qb, page="camera",
                                  open_camera=lambda i: opened.append(i) or FakeCam(line))
    try:
        page = dlg.cameraPage
        page.slot.setValue(1)
        page.exposure.setValue(55)
        page.resetColour.click()
        kept = settings.load_camera_settings(qs, 1)
        assert opened == [1] and qs.value("camera0/settings") == other
        assert kept.address == s.address and kept.exposure_ms == 22.75
        assert not line.dev.on[1] and line.dev.level[1] == 29
        if succeeds:
            assert kept.balance_red == pytest.approx(1 / .22, rel=.04)
            assert kept.balance_blue == pytest.approx(1 / .42, rel=.04)
            assert "Saved" in page.colourStatus.text()
        else:
            assert kept.balance_red == kept.balance_blue == 0.969
            assert "failed" in page.colourStatus.text()
    finally:
        dlg.close()


def test_ai_reference_keeps_the_camera_colour_that_was_saved(qb, monkeypatch):
    """12-16: every AI reference image balanced white again on the board under
    the camera and saved those gains: the colour of the camera changed with
    each new job (2.219/1.922 -> 2.30/2.09 -> 2.234/2.078), and the pictures
    of the jobs taught before no longer matched. Gains measured on a white
    card (Settings > Camera > Reset camera color) are kept, and put back."""
    from vision_station.ui import main_window
    from vision_station.core import light_tuning
    line = Line()
    line.sensor = True
    line.gains = [.5, 1, .5]                      # something else changed the camera
    monkeypatch.setattr(main_window, "open_camera", lambda i: FakeCam(line))
    monkeypatch.setattr(light_tuning, "ai_stats", lambda img: dict(parts=None, text=None))
    s = CameraSettings()
    s.auto_white_balance = False
    s.balance_red, s.balance_blue = 4.5, 2.4
    settings.save_camera_settings(qb._settings(), 3, s)
    qb.station.light._opener = opener_for(line.dev)
    qb.apply_light({"enabled": True, "port": "COM7", "always_on": False,
                    "on_before_ms": 0}, save=False)
    got = qb.ai_reference("Teach", camera=3)
    assert got
    kept = settings.load_camera_settings(qb._settings(), 3)
    assert (kept.balance_red, kept.balance_blue) == (4.5, 2.4), "the saved colour was changed"
    assert line.gains == [2.4, 1.0, 4.5], "the saved colour was not put back on the camera"
