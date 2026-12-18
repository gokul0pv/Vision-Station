"""Pictures between the window and the engine process, in shared memory.

A 20 MP frame pickled through a pipe is copied twice and costs ~60 ms each
way; here the writer copies it once into a named block and only the block's
name, shape and type cross the pipe.

On Windows a block lives while any handle to it is open, so the writer keeps
its handle (`put`) until the reader has copied the pixels out (`take`) and
the writer is told to `release` it. Within one process `take` releases the
block itself.
"""
import threading
from multiprocessing import shared_memory
from typing import NamedTuple

import numpy as np


class ArrayRef(NamedTuple):
    name: str
    shape: tuple
    dtype: str


_held = {}                      # name -> SharedMemory, blocks this process wrote
_lock = threading.Lock()
_KEY = "__shm__"


def put(arr):
    """Copy arr into a new block, held open by this process until released."""
    arr = np.ascontiguousarray(arr)
    block = shared_memory.SharedMemory(create=True, size=max(1, arr.nbytes))
    if arr.nbytes:
        np.ndarray(arr.shape, arr.dtype, buffer=block.buf)[...] = arr
    with _lock:
        _held[block.name] = block
    return ArrayRef(block.name, tuple(arr.shape), arr.dtype.str)


def take(ref):
    """The array, copied out of its block; this process's handle is closed
    (and, when this process wrote it, the block released)."""
    block = shared_memory.SharedMemory(name=ref.name)
    try:
        out = np.ndarray(ref.shape, np.dtype(ref.dtype), buffer=block.buf).copy()
    finally:
        block.close()
    release(ref)
    return out


def release(ref_or_name):
    """Drop this process's writer handle: the block goes once nobody holds it."""
    name = ref_or_name.name if isinstance(ref_or_name, ArrayRef) else ref_or_name
    with _lock:
        block = _held.pop(name, None)
    if block is not None:
        block.close()
        try:
            block.unlink()                 # POSIX; nothing to do on Windows
        except FileNotFoundError:
            pass


def held():
    """Names of the blocks this process still holds (for tests and leaks)."""
    with _lock:
        return list(_held)


def pack(obj):
    """obj with every ndarray at any depth (dict, list, tuple) replaced by a
    reference to a shared block."""
    if isinstance(obj, np.ndarray):
        return {_KEY: tuple(put(obj))}
    if isinstance(obj, dict):
        return {k: pack(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [pack(v) for v in obj]
    if isinstance(obj, tuple):
        return ("__tuple__", [pack(v) for v in obj])
    return obj


def unpack(obj, taken=None):
    """pack() undone. taken: a list collecting the names read, so the writer
    can be told to release them."""
    if isinstance(obj, dict):
        if set(obj) == {_KEY}:
            ref = ArrayRef(*obj[_KEY])
            if taken is not None:
                taken.append(ref.name)
            return take(ref)
        return {k: unpack(v, taken) for k, v in obj.items()}
    if isinstance(obj, list):
        return [unpack(v, taken) for v in obj]
    if isinstance(obj, tuple) and len(obj) == 2 and obj[0] == "__tuple__":
        return tuple(unpack(v, taken) for v in obj[1])
    return obj
