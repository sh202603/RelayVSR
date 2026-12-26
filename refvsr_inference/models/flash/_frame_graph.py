# Adapted from https://github.com/qlmq/RelayVSR (Apache-2.0).
"""Replay Flash's per-frame work as one CUDA graph.

After the first frame of a window, every frame runs the same few hundred
kernels on tensors of the same shapes. With the INT8 options the GPU finishes
them faster than Python launches them (at 1080p output), so the launches are
recorded once and replayed with a single call. The kernels are the same: the
output is bit-identical.

A graph reads and writes fixed addresses. The LR frame and the previous
frame's KV are copied into its buffers, and the KV of the new frame is copied
back there at the end of the graph, so consecutive frames need no copy. The
condition KV of a new window is written over the recorded one (see
_ConditionedGroupedQueryAttention._int8_storage).

So a returned state is only valid until the next frame: one stream at a time,
which is why this is opt-in (FlashVSRConditionNet.use_frame_graph).
"""

import torch

from ._flashvsr_ops import _KVCache


class FrameGraph:
    # Tokens per frame above which the GPU is the limit and a graph would only
    # hold memory (its buffers are not shared with Wan).
    MAX_TOKENS = 16384
    # GPU memory of the buffers above, measured at 1080p and 1440p output.
    BYTES_PER_TOKEN = 12 * 1024

    @classmethod
    def memory_bytes(cls, tokens):
        return cls.BYTES_PER_TOKEN * tokens if tokens <= cls.MAX_TOKENS else 0

    def __init__(self, attentions):
        self._attentions = tuple(attentions)
        self.reset()

    def reset(self):
        self._shape = None
        self._graph = self._frame = self._output = self._caches = self._kept = None
        for attention in self._attentions:
            attention._int8_storage = None

    def step(self, decode, frame, caches, tokens, kept):
        """decode(frame, caches) -> (output, new caches), recorded or replayed.

        caches hold at least the previous frame (``tokens`` tokens) per layer.
        ``kept``: tensors decode reads that must outlive the graph.
        """
        shape = (tuple(frame.shape), frame.dtype, frame.device)
        if shape != self._shape:
            # The first such frame runs normally, which compiles the kernels.
            self.reset()
            self._shape = shape
            return decode(frame, caches)
        if self._graph is None:
            self._record(decode, frame, caches, tokens, kept)
        elif caches[0] is not self._caches[0]:
            self._load(caches, tokens)
        self._frame.copy_(frame)
        self._graph.replay()
        return self._output.clone(), self._caches

    def _load(self, caches, tokens):
        for own, cache in zip(self._caches, caches, strict=True):
            own.key.copy_(cache.key[:, :, -tokens:])
            own.value.copy_(cache.value[:, :, -tokens:])

    def _record(self, decode, frame, caches, tokens, kept):
        def own(tensor):
            return tensor.clone(memory_format=torch.contiguous_format)

        self._kept = kept
        self._frame = own(frame)
        self._caches = tuple(
            _KVCache(key=own(cache.key[:, :, -tokens:]), value=own(cache.value[:, :, -tokens:]))
            for cache in caches
        )
        for attention in self._attentions:
            attention._int8_storage = attention._int8_condition[1:]
        graph = torch.cuda.CUDAGraph()
        # thread_local: the threads that read and write the video may allocate
        # (pinned) memory meanwhile, which the default mode turns into an error.
        with torch.cuda.graph(graph, capture_error_mode="thread_local"):
            self._output, new = decode(self._frame, self._caches)
            self._load(new, tokens)
        self._graph = graph
