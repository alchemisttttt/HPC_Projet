"""Direct disk reads that bypass the operating system's file cache.

Windows : CreateFileW(..., FILE_FLAG_NO_BUFFERING) + ReadFile, through ctypes
Linux   : os.open(..., O_DIRECT) + os.preadv
other   : normal reads (no bypass), DirectFile.bypass is then False

With unbuffered I/O the OS demands ALIGNED reads: the file offset, the
number of bytes and the memory address of the buffer must all be multiples
of the sector size. We use ALIGN = 4096, a multiple of every common sector
size (512 and 4096). To read an arbitrary byte range [offset, offset + n)
we round the start down and the end up to ALIGN, read that aligned block
into an aligned buffer, and return only the bytes that were asked for.

Every read really goes to the disk, so the only RAM cache left is ours
(the posting-list caches C1/C2/C3).
"""
import mmap
import os
import sys

import numpy as np

ALIGN = 4096
MAX_CHUNK = 64 * 1024 * 1024        # bytes per system call (multiple of ALIGN)


def _aligned_buffer(n):
    """Zeroed uint8 array of n bytes whose start address is a multiple of ALIGN."""
    raw = np.empty(n + ALIGN, dtype=np.uint8)
    shift = (-raw.ctypes.data) % ALIGN
    return raw[shift:shift + n]


if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)

    GENERIC_READ = 0x80000000
    FILE_SHARE_READ = 0x00000001
    OPEN_EXISTING = 3
    FILE_FLAG_NO_BUFFERING = 0x20000000
    ERROR_HANDLE_EOF = 38
    INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value

    class _OVERLAPPED(ctypes.Structure):          # only used to pass the file offset
        _fields_ = [("Internal", ctypes.c_size_t), ("InternalHigh", ctypes.c_size_t),
                    ("Offset", wintypes.DWORD), ("OffsetHigh", wintypes.DWORD),
                    ("hEvent", wintypes.HANDLE)]

    _k32.CreateFileW.restype = wintypes.HANDLE
    _k32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                                 ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD,
                                 wintypes.HANDLE]
    _k32.ReadFile.restype = wintypes.BOOL
    _k32.ReadFile.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD,
                              ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(_OVERLAPPED)]
    _k32.CloseHandle.argtypes = [wintypes.HANDLE]


class DirectFile:
    """A read-only file whose reads bypass the OS cache."""

    def __init__(self, path):
        self.path = str(path)
        self.size = os.path.getsize(self.path)
        self._handle = self._fd = None
        if sys.platform == "win32":
            h = _k32.CreateFileW(self.path, GENERIC_READ, FILE_SHARE_READ, None,
                                 OPEN_EXISTING, FILE_FLAG_NO_BUFFERING, None)
            if h is None or h == INVALID_HANDLE_VALUE:
                raise ctypes.WinError(ctypes.get_last_error())
            self._handle = h
            self.bypass = True
        elif hasattr(os, "O_DIRECT"):
            self._fd = os.open(self.path, os.O_RDONLY | os.O_DIRECT)
            self.bypass = True
        else:                                          # e.g. macOS: no bypass
            self._fd = os.open(self.path, os.O_RDONLY)
            self.bypass = False

    def _read_aligned(self, buf, offset):
        """Fill buf (aligned, len multiple of ALIGN) from the aligned offset.
        Returns the number of bytes read (less than len(buf) at end of file)."""
        done = 0
        while done < len(buf):
            n = min(MAX_CHUNK, len(buf) - done)
            pos = offset + done
            if self._handle is not None:
                ov = _OVERLAPPED(Offset=pos & 0xFFFFFFFF, OffsetHigh=pos >> 32)
                got = wintypes.DWORD(0)
                ok = _k32.ReadFile(self._handle, ctypes.c_void_p(buf.ctypes.data + done),
                                   n, ctypes.byref(got), ctypes.byref(ov))
                if not ok:
                    err = ctypes.get_last_error()
                    if err == ERROR_HANDLE_EOF:
                        break
                    raise ctypes.WinError(err)
                got = got.value
            else:
                mv = memoryview(buf[done:done + n])
                got = os.preadv(self._fd, [mv], pos)
            done += got
            if got < n:                                # end of file
                break
        return done

    def read(self, offset, nbytes):
        """Bytes [offset, offset + nbytes) of the file, as a new uint8 array."""
        offset, nbytes = int(offset), int(nbytes)
        if nbytes <= 0:
            return np.empty(0, dtype=np.uint8)
        if offset < 0 or offset + nbytes > self.size:
            raise ValueError(f"range [{offset}, {offset + nbytes}) outside {self.path}")
        start = offset - offset % ALIGN                  # round down
        end = -(-(offset + nbytes) // ALIGN) * ALIGN     # round up
        buf = _aligned_buffer(end - start)
        got = self._read_aligned(buf, start)
        if got < offset - start + nbytes:
            raise OSError(f"short read in {self.path}")
        return buf[offset - start:offset - start + nbytes].copy()

    def close(self):
        if self._handle is not None:
            _k32.CloseHandle(self._handle)
            self._handle = None
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class DirectArray:
    """1-D array stored on disk (.npy or raw .bin), read with direct I/O.
    Slicing  arr[a:b]  reads only those elements from the disk."""

    def __init__(self, path, dtype=None):
        path = str(path)
        if path.endswith(".npy"):
            with open(path, "rb") as f:                  # header only (a few bytes)
                fmt = np.lib.format
                version = fmt.read_magic(f)
                if version == (1, 0):
                    shape, fortran, dtype = fmt.read_array_header_1_0(f)
                elif version == (2, 0):
                    shape, fortran, dtype = fmt.read_array_header_2_0(f)
                else:
                    raise ValueError(f"{path}: unsupported .npy version {version}")
                self.data_offset = f.tell()
            if len(shape) != 1 or fortran:
                raise ValueError(f"{path}: only 1-D arrays are supported")
            self.dtype = np.dtype(dtype)
            self.shape = shape
        else:
            self.dtype = np.dtype(dtype or np.uint8)
            self.data_offset = 0
            self.shape = (os.path.getsize(path) // self.dtype.itemsize,)
        self.file = DirectFile(path)

    def __len__(self):
        return self.shape[0]

    @property
    def nbytes(self):
        return self.shape[0] * self.dtype.itemsize

    def __getitem__(self, key):
        if not isinstance(key, slice):
            raise TypeError("DirectArray only supports slices arr[a:b]")
        start, stop, step = key.indices(len(self))
        if step != 1:
            raise ValueError("DirectArray only supports contiguous slices")
        count = max(0, stop - start)
        raw = self.file.read(self.data_offset + start * self.dtype.itemsize,
                             count * self.dtype.itemsize)
        return raw.view(self.dtype)

    def close(self):
        self.file.close()
