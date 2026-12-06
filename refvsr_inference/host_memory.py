"""Page-locked host tensors of exactly the requested size.

``torch.empty(..., pin_memory=True)`` goes through a caching allocator that rounds every
request up to a power of two: a 191 MiB K/V ring of a 4K stream takes 256 MiB, and the 60
rings 15 GiB instead of 11.2 GiB. Large tensors here are instead memory of our own that is
registered with ``cudaHostRegister``, which locks exactly the pages that are used.

On Linux the memory is an anonymous mapping. Copies from 4 KiB pages are about a third
slower than from torch's pinned memory, so the mapping is aligned to 2 MiB and advised for
transparent huge pages.

On Windows the memory comes from ``VirtualAlloc``. An anonymous ``mmap`` is a section
backed by the page file there, and a 4K stream whose K/V rings were such sections took
about 5 % longer per Wan keyframe than with torch's pinned memory; with private pages it is
as fast.
"""

from __future__ import annotations

import math
import mmap
import sys

import numpy as np
import torch

_HUGE_PAGE = 2 << 20
_PAGE = 4096
# Below this, the rounding wastes little and a 2 MiB-aligned mapping would waste more.
_SMALL = 32 << 20


def _unregister(pointer) -> None:
    try:
        # Queued copies may still read or write these pages.
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaHostUnregister(pointer)
    except Exception:  # noqa: BLE001 - e.g. CUDA already torn down at interpreter exit
        pass


class _Registered(mmap.mmap):
    """An anonymous mapping that is unregistered before it is unmapped.

    It is freed once no tensor, array or view refers to it, and ``__del__`` runs before
    the mapping goes away.
    """

    pointer = None

    def __del__(self):
        pointer, self.pointer = self.pointer, None
        if pointer is not None:
            _unregister(pointer)


if sys.platform == "win32":
    import ctypes

    _MEM_COMMIT_RESERVE = 0x3000
    _MEM_RELEASE = 0x8000
    _PAGE_READWRITE = 0x04

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _kernel32.VirtualAlloc.restype = ctypes.c_void_p
    _kernel32.VirtualAlloc.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_uint32,
        ctypes.c_uint32,
    ]
    _kernel32.VirtualFree.restype = ctypes.c_int
    _kernel32.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32]

    def _virtual_block(size: int):
        """``size`` bytes of private pages as a ctypes array that frees them when it dies.

        Like ``_Registered``, the array lives as long as a tensor, array or view refers
        to it; setting ``registered`` makes it unregister the pages first.
        """
        address = _kernel32.VirtualAlloc(None, size, _MEM_COMMIT_RESERVE, _PAGE_READWRITE)
        if not address:
            raise ctypes.WinError(ctypes.get_last_error())

        class Block(ctypes.c_ubyte * size):
            registered = False

            def __del__(self):
                if self.registered:
                    _unregister(address)
                _kernel32.VirtualFree(address, 0, _MEM_RELEASE)

        return Block.from_address(address)


def locked_empty(shape, dtype: torch.dtype) -> torch.Tensor:
    """An uninitialized page-locked CPU tensor; raises when the memory cannot be locked."""
    nbytes = math.prod(shape) * torch.empty((), dtype=dtype).element_size()
    if nbytes < _SMALL:
        return torch.empty(shape, dtype=dtype, pin_memory=True)
    register = torch.cuda.cudart().cudaHostRegister
    if sys.platform == "win32":
        size = -(-nbytes // _PAGE) * _PAGE
        block = _virtual_block(size)
        array = np.frombuffer(block, dtype=np.uint8)
        torch.cuda.check_error(register(array.ctypes.data, size, 0))
        block.registered = True
    else:
        size = -(-nbytes // _HUGE_PAGE) * _HUGE_PAGE
        region = _Registered(-1, size + _HUGE_PAGE)
        if hasattr(mmap, "MADV_HUGEPAGE"):
            region.madvise(mmap.MADV_HUGEPAGE)
        array = np.frombuffer(region, dtype=np.uint8)
        start = -array.ctypes.data % _HUGE_PAGE
        array = array[start : start + size]
        pointer = array.ctypes.data
        torch.cuda.check_error(register(pointer, size, 0))
        region.pointer = pointer
    return torch.from_numpy(array[:nbytes]).view(dtype).view(shape)
