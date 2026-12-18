"""Parts found by their look: a kind kept once is found again in later
searches; the kinds the network found are completed in the area."""
import numpy as np
import cv2

from vision_station.core import part_library as pl
from vision_station.core import part_finder as pf


def _board(n=5, turned=None, size=(400, 900)):
    """Green board with n identical dark parts (a white mark on each, so
    they have a look) in a row; `turned`: index of one turned 3 degrees."""
    img = np.zeros(size + (3,), np.uint8)
    img[:] = (60, 140, 60)
    rng = np.random.default_rng(0)
    img += rng.integers(0, 6, img.shape, dtype=np.uint8)
    part = np.full((48, 48, 3), 35, np.uint8)
    cv2.rectangle(part, (6, 6), (16, 16), (230, 230, 230), -1)
    cv2.rectangle(part, (4, 38), (44, 44), (150, 150, 150), -1)
    boxes = []
    for i in range(n):
        x, y = 80 + i * 150, 150
        p = part
        if i == turned:
            M = cv2.getRotationMatrix2D((24, 24), -3, 1.0)
            p = cv2.warpAffine(part, M, (48, 48), borderValue=(60, 140, 60))
        img[y:y + 48, x:x + 48] = p
        boxes.append([x, y, 48, 48])
    return img, boxes


def test_a_kind_kept_once_is_found_by_its_look():
    img, boxes = _board(turned=2)
    assert pl.entries() == []
    added = pl.learn(img, [{"box": boxes[0], "score": 0.9, "type": 0}], {0: "black_part"})
    assert added == 1 and pl.entries()[0]["name"] == "black_part"
    assert pl.learn(img, [{"box": boxes[3], "score": 0.9, "type": 0}]) == 0, "learnt twice"
    found = pl.extras(img, [], None)
    assert len(found) == 5, [f["box"] for f in found]
    assert all(f["how"] == "library" and f["name"] == "black_part" for f in found)
    merged = pl.merge({"parts": [], "types": 0}, found)
    assert merged["types"] == 1 and merged["names"] == {0: "black_part"}


def test_the_kinds_found_are_completed():
    img, boxes = _board()
    net = [{"box": boxes[1], "score": 0.9, "type": 0}, {"box": boxes[4], "score": 0.6, "type": 0}]
    found = pl.extras(img, net, None, use_library=False)
    got = sorted(f["box"][0] for f in found)
    assert got == sorted(b[0] for b in (boxes[0], boxes[2], boxes[3])), got
    assert all(f["type"] == 0 and f["how"] == "like A" for f in found)


def test_bare_board_is_never_a_part():
    img, boxes = _board(n=0)
    flat = np.full((60, 60, 3), (60, 140, 60), np.uint8)
    pl.learn(img, [{"box": [10, 10, 40, 40], "score": 0.9, "type": 0}])   # too plain
    assert pl.entries() == []
    assert pl.extras(img, [], None) == []
    assert flat is not None
