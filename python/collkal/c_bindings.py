"""Optional ctypes bridge to the compiled Collkal C++20 C ABI (`libcollkal_c`)."""

from __future__ import annotations

import ctypes
from ctypes import POINTER, Structure, c_char, c_char_p, c_float, c_int, c_size_t, c_uint8, c_uint32, c_void_p
from pathlib import Path
from typing import Sequence


class _SearchHitStruct(Structure):
    _fields_ = [("id", c_char * 256), ("distance", c_float)]


def _load_library(lib_path: str | Path | None = None) -> ctypes.CDLL:
    candidates: list[Path] = []
    if lib_path is not None:
        candidates.append(Path(lib_path))
    else:
        repo_root = Path(__file__).resolve().parents[2]
        for name in ("libcollkal_c.so", "libcollkal_c.dylib", "collkal_c.dll"):
            candidates.append(repo_root / "cpp" / "build" / name)
            candidates.append(repo_root / "cpp" / "build" / "Release" / name)
    for path in candidates:
        if path.exists():
            return ctypes.CDLL(str(path))
    raise FileNotFoundError(
        "Compiled libcollkal_c shared library not found. Build cpp/ with CMake to enable native FFI."
    )


class NativeCollkalLibrary:
    """Thin Python wrapper around Collkal's C ABI (`cpp/include/collkal/c_api.h`)."""

    def __init__(self, lib_path: str | Path | None = None) -> None:
        self._lib = _load_library(lib_path)
        self._bind()

    def _bind(self) -> None:
        self._lib.collkal_crc32.argtypes = [POINTER(c_uint8), c_size_t]
        self._lib.collkal_crc32.restype = c_uint32

        self._lib.collkal_db_open.argtypes = [c_char_p]
        self._lib.collkal_db_open.restype = c_void_p

        self._lib.collkal_db_close.argtypes = [c_void_p]
        self._lib.collkal_db_close.restype = None

        self._lib.collkal_create_collection.argtypes = [c_void_p, c_char_p, c_size_t, c_int, c_int, c_int]
        self._lib.collkal_create_collection.restype = c_void_p

        self._lib.collkal_collection_free.argtypes = [c_void_p]
        self._lib.collkal_collection_free.restype = None

        self._lib.collkal_upsert_point.argtypes = [c_void_p, c_char_p, POINTER(c_float), c_size_t]
        self._lib.collkal_upsert_point.restype = c_int

        self._lib.collkal_collection_count.argtypes = [c_void_p]
        self._lib.collkal_collection_count.restype = c_size_t

        self._lib.collkal_search.argtypes = [
            c_void_p,
            POINTER(c_float),
            c_size_t,
            c_size_t,
            POINTER(_SearchHitStruct),
            c_size_t,
        ]
        self._lib.collkal_search.restype = c_size_t

    def crc32(self, payload: bytes) -> int:
        buf = (c_uint8 * len(payload)).from_buffer_copy(payload)
        return int(self._lib.collkal_crc32(buf, len(payload)))

    def search_raw(self, coll_handle: int, query: Sequence[float], k: int = 5) -> list[tuple[str, float]]:
        dim = len(query)
        qbuf = (c_float * dim)(*query)
        hits_buf = (_SearchHitStruct * k)()
        n = int(self._lib.collkal_search(coll_handle, qbuf, dim, k, hits_buf, k))
        return [(hits_buf[i].id.decode("utf-8"), float(hits_buf[i].distance)) for i in range(n)]
