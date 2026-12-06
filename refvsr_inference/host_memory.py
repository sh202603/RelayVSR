"""Page-locked host tensors of exactly the requested size.

``torch.empty(..., pin_memory=True)`` goes through a caching allocator that rounds every
request up to a power of two: a 191 MiB K/V ring of a 4K stream takes 256 MiB, and the 60
rings 15 GiB instead of 11.2 GiB. Large tensors here are instead an anonymous mapping
registered with ``cudaHostRegister``, which locks exactly the pages that are used.

Copies from 4 KiB pages are about a third slower than from torch's pinned memory, so the
mapping is aligned to 2 MiB and advised for transparent huge pages where Linux has them.
"""

from __future__ import annotations

import math
import mmap

import numpy as np
import torch

_HUGE_PAGE = 2 << 20
# Below this, the rounding wastes little and a 2 MiB-aligned mapping would waste more.
_SMALL = 32 << 20


class _Registered(mmap.mmap):
    """An anonymous mapping that is unregistered before it is unmapped.

    It is freed once no tensor, array or view refers to it, and ``__del__`` runs before
    the mapping goes away.
    """

    pointer = None

    def __del__(self):
        pointer, self.pointer = self.pointer, None
        if pointer is None:
            return
        try:
            # Queued copies may still read or write these pages.
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaHostUnregister(pointer)
        except Exception:  # noqa: BLE001 - e.g. CUDA already torn down at interpreter exit
            pass


def locked_empty(shape, dtype: torch.dtype) -> torch.Tensor:
    """An uninitialized page-locked CPU tensor; raises when the memory cannot be locked."""
    nbytes = math.prod(shape) * torch.empty((), dtype=dtype).element_size()
    if nbytes < _SMALL:
        return torch.empty(shape, dtype=dtype, pin_memory=True)
    size = -(-nbytes // _HUGE_PAGE) * _HUGE_PAGE
    region = _Registered(-1, size + _HUGE_PAGE)
    if hasattr(mmap, "MADV_HUGEPAGE"):
        region.madvise(mmap.MADV_HUGEPAGE)
    array = np.frombuffer(region, dtype=np.uint8)
    start = -array.ctypes.data % _HUGE_PAGE
    array = array[start : start + size]
    pointer = array.ctypes.data
    torch.cuda.check_error(torch.cuda.cudart().cudaHostRegister(pointer, size, 0))
    region.pointer = pointer
    return torch.from_numpy(array[:nbytes]).view(dtype).view(shape)
