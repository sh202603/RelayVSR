"""Wan block weights kept in host memory and copied to the GPU just ahead of use.

The 30 Wan blocks hold almost all of the weights, but a keyframe only needs one block at a
time. With streaming on, each block's tensors live in one page-locked host buffer, and the
GPU holds two slots of one block each. While block i computes, a side stream copies block i+1
into the other slot; after the last block it copies the first one, so the next keyframe
starts from a loaded slot. The tensors point at the slot only during their block's forward.
The weights are copied bit for bit, so the output does not change.
"""

from __future__ import annotations

import contextlib
import itertools
import warnings

import torch
import torch.nn as nn

from refvsr_inference.host_memory import locked_empty

_ALIGN = 512  # what the CUDA caching allocator guarantees, so kernels see the same alignment


@contextlib.contextmanager
def one_block_at_a_time(blocks: nn.ModuleList, device: torch.device):
    """Run host-resident blocks by moving each to ``device`` for its own forward only.

    Synchronous and slow; meant for the one-off pass that builds the text cache. The
    host tensors are put back afterwards instead of copied back, so the host keeps one
    copy of the weights.
    """
    host = {}

    def load(module, args):
        host[module] = [(t, t.data) for t in block_tensors(module)]
        for t, data in host[module]:
            t.data = data.to(device)

    def unload(module, args, output):
        for t, data in host.pop(module):
            t.data = data

    handles = []
    for block in blocks:
        handles.append(block.register_forward_pre_hook(load))
        handles.append(block.register_forward_hook(unload))
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


def block_tensors(block: nn.Module, skip: tuple[nn.Module, ...] = ()) -> list[torch.Tensor]:
    """Parameters and buffers of ``block`` outside the modules in ``skip``."""
    skipped = {
        id(t) for module in skip for t in itertools.chain(module.parameters(), module.buffers())
    }
    return [
        t
        for t in itertools.chain(block.parameters(), block.buffers())
        if t is not None and id(t) not in skipped
    ]


def _layout(tensors):
    offsets, size = [], 0
    for t in tensors:
        offsets.append(size)
        size += -(-t.numel() * t.element_size() // _ALIGN) * _ALIGN
    return offsets, size


def _views(flat: torch.Tensor, tensors, offsets) -> list[torch.Tensor]:
    return [
        flat[offset : offset + t.numel() * t.element_size()].view(t.dtype).view(t.shape)
        for t, offset in zip(tensors, offsets)
    ]


class WanBlockStreamer:
    """Streams the weights of ``blocks`` through two GPU slots; see the module docstring.

    ``skip(block)`` names submodules that stay where they are (the text K/V projections,
    which are idle after the text cache is built). ``prepare(block)``, if given, runs on
    each block while its weights are on the GPU, just before they are packed (the FP8
    conversion): the result goes from the GPU straight into the host buffer, with no
    intermediate copy in pageable memory. Blocks may run in any order; in order, every
    copy overlaps the computation of the block before.
    """

    def __init__(
        self, blocks: nn.ModuleList, device: torch.device, skip=lambda block: (), prepare=None
    ):
        self.device = torch.device(device)
        self.pinned = True
        self.tensors, self.sizes, self.host, self.host_views, layouts = [], [], [], [], []
        for block in blocks:
            if prepare is not None:
                for t in block_tensors(block, tuple(skip(block))):
                    t.data = t.data.to(self.device)
                prepare(block)
            # After prepare, which may have replaced modules and so tensors.
            ts = block_tensors(block, tuple(skip(block)))
            offsets, size = _layout(ts)
            flat = self._host_memory(size)
            views = _views(flat, ts, offsets)
            for t, view in zip(ts, views):
                view.copy_(t)
                # The original storage goes away once nothing else refers to it.
                t.data = view
            self.tensors.append(ts)
            self.sizes.append(size)
            self.host.append(flat)
            self.host_views.append(views)
            layouts.append((offsets, size))
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        slot_size = max(size for _, size in layouts)
        self.slots = [
            torch.empty(slot_size, dtype=torch.uint8, device=self.device) for _ in range(2)
        ]
        self.slot_views = [
            [_views(slot, ts, offsets) for ts, (offsets, _) in zip(self.tensors, layouts)]
            for slot in self.slots
        ]
        main = torch.cuda.current_stream(self.device)
        self.side = torch.cuda.Stream(self.device)
        self.ready = [torch.cuda.Event() for _ in range(2)]
        # The first copy into a new slot waits for the work queued before the slot was
        # allocated: its memory may have belonged to a tensor that work still uses.
        self.free = [main.record_event() for _ in range(2)]
        self.loaded: list[int | None] = [None, None]
        self.current: int | None = None
        self.handles = []
        for index, block in enumerate(blocks):
            self.handles.append(block.register_forward_pre_hook(self._before(index)))
            self.handles.append(block.register_forward_hook(self._after(index)))

    def _host_memory(self, size):
        if not self.pinned:
            return torch.empty(size, dtype=torch.uint8)
        try:
            return locked_empty((size,), torch.uint8)
        except (RuntimeError, OSError, ValueError) as error:
            # Locking can fail when the OS refuses that much memory. Pageable memory still
            # gives the same output, but every copy stalls the host until it is done.
            warnings.warn(
                f"Wan weight streaming could not lock host memory ({error}); "
                "using pageable memory, which is slower.",
                stacklevel=4,
            )
            self.pinned = False
            return torch.empty(size, dtype=torch.uint8)

    @property
    def host_bytes(self) -> int:
        return sum(self.sizes)

    @property
    def slot_bytes(self) -> int:
        return sum(slot.numel() for slot in self.slots)

    def _load(self, index: int, slot: int) -> None:
        with torch.cuda.stream(self.side):
            # Block until the main stream has finished reading the previous block in the slot.
            self.side.wait_event(self.free[slot])
            size = self.sizes[index]
            self.slots[slot][:size].copy_(self.host[index], non_blocking=True)
            self.ready[slot].record(self.side)
        self.loaded[slot] = index

    def _before(self, index):
        def hook(module, args):
            if index in self.loaded:
                slot = self.loaded.index(index)
            else:
                slot = 0 if self.current is None else 1 - self.current
                self._load(index, slot)
            torch.cuda.current_stream(self.device).wait_event(self.ready[slot])
            for t, view in zip(self.tensors[index], self.slot_views[slot][index]):
                t.data = view
            self.current = slot
            following = (index + 1) % len(self.tensors)
            if following != index and following not in self.loaded:
                self._load(following, 1 - slot)

        return hook

    def _after(self, index):
        def hook(module, args, output):
            self.free[self.current].record(torch.cuda.current_stream(self.device))
            for t, view in zip(self.tensors[index], self.host_views[index]):
                t.data = view

        return hook
