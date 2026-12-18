"""Pictures cross between the window and the engine process through shared
memory (vision_station/engine/shm.py): a 20 MP frame pickled through a pipe
would be copied twice and cost ~60 ms each way."""
import os
import pickle
import sys
from multiprocessing import shared_memory

import numpy as np
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)


def test_round_trip_20mp_colour():
    from vision_station.engine import shm
    a = np.random.default_rng(0).integers(0, 255, (3648, 5472, 3), dtype=np.uint8)
    ref = shm.put(a)
    b = shm.take(ref)
    assert b.shape == a.shape and b.dtype == a.dtype and np.array_equal(a, b)
    with pytest.raises(FileNotFoundError):
        shared_memory.SharedMemory(name=ref.name)


def test_grey_odd_width_and_float():
    from vision_station.engine import shm
    g = np.random.default_rng(1).integers(0, 255, (3647, 5471), dtype=np.uint8)
    f = np.random.default_rng(2).random((10, 7)).astype(np.float32)
    assert np.array_equal(shm.take(shm.put(g)), g)
    assert np.array_equal(shm.take(shm.put(f)), f)


def test_an_empty_array_round_trips():
    from vision_station.engine import shm
    e = np.zeros((0, 4), np.uint8)
    out = shm.take(shm.put(e))
    assert out.shape == (0, 4)


def test_pack_nested_result():
    from vision_station.engine import shm
    a = np.zeros((480, 640, 3), np.uint8)
    b = np.ones((20, 30), np.uint8)
    r = {"input_image": a, "tools": [{"overlay": b, "score": 0.5}], "verdict": "PASS",
         "pair": (b, "x")}
    packed = shm.pack(r)
    assert len(pickle.dumps(packed)) < 4096
    back = shm.unpack(packed)
    assert back["verdict"] == "PASS" and back["tools"][0]["score"] == 0.5
    assert np.array_equal(back["input_image"], a)
    assert np.array_equal(back["tools"][0]["overlay"], b)
    assert isinstance(back["pair"], tuple) and np.array_equal(back["pair"][0], b)


def test_release_frees_a_block_never_taken():
    from vision_station.engine import shm
    ref = shm.put(np.zeros((10, 10), np.uint8))
    shm.release(ref)
    with pytest.raises(FileNotFoundError):
        shared_memory.SharedMemory(name=ref.name)
