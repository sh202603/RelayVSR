# The INT8 and tile variants are adapted from https://github.com/qlmq/RelayVSR (Apache-2.0).
"""Exact boundary-preserving spatial attention for inference on CUDA.

Q/K already carry spatial RoPE and their resolved temporal RoPE. Each program handles a 2-D query
tile and directly loads its rectangular KV neighborhood. No replicated
KV windows or quadratic mask are materialized. Training uses FlexAttention.
"""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl


@dataclass(frozen=True)
class SpatialAttentionSpec:
    frames: int
    height: int
    width: int
    window_height: int
    window_width: int
    temporal_window: int
    key_frames: int | None = None
    query_frame_offset: int = 0
    key_frame_offset: int = 0

    def mask_mod(self):
        height, width = self.height, self.width
        wh, ww = min(self.window_height, height), min(self.window_width, width)
        span = height * width
        q_offset, k_offset, window = (
            self.query_frame_offset,
            self.key_frame_offset,
            self.temporal_window,
        )

        def mask(batch, head, q, k):
            del batch, head
            qt, kt = q // span + q_offset, k // span + k_offset
            qy, qx = q % span // width, q % width
            ky, kx = k % span // width, k % width
            top = torch.clamp(qy - wh // 2, 0, height - wh)
            left = torch.clamp(qx - ww // 2, 0, width - ww)
            return (
                (kt <= qt)
                & (kt > qt - window)
                & (ky >= top)
                & (ky < top + wh)
                & (kx >= left)
                & (kx < left + ww)
            )

        return mask


@triton.jit
def _spatial_forward(
    Q,
    K,
    V,
    OUT,
    Q_SCALE,
    K_SCALE,
    qs0: tl.constexpr,
    qs1: tl.constexpr,
    qs2: tl.constexpr,
    ks0: tl.constexpr,
    ks1: tl.constexpr,
    ks2: tl.constexpr,
    vs0: tl.constexpr,
    vs1: tl.constexpr,
    vs2: tl.constexpr,
    FRAMES: tl.constexpr,
    KEY_FRAMES: tl.constexpr,
    QUERY_OFFSET: tl.constexpr,
    KEY_OFFSET: tl.constexpr,
    HEIGHT: tl.constexpr,
    WIDTH: tl.constexpr,
    WH: tl.constexpr,
    WW: tl.constexpr,
    TW: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    SCALE: tl.constexpr,
    BH: tl.constexpr,
    BW: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    COLS: tl.constexpr,
    ROWS: tl.constexpr,
    INT8: tl.constexpr = False,
):
    row = tl.program_id(0)
    segment = tl.program_id(1)
    bh = tl.program_id(2)
    batch, head = bh // HEADS, bh % HEADS
    qt, row_tile = row // triton.cdiv(HEIGHT, BH), row % triton.cdiv(HEIGHT, BH)
    qy = row_tile * BH + tl.arange(0, BM) // BW
    qx = segment * BW + tl.arange(0, BM) % BW
    qi = (qt * HEIGHT + qy) * WIDTH + qx
    valid_q = (qx < WIDTH) & (qy < HEIGHT)
    d = tl.arange(0, DIM)
    top = tl.minimum(tl.maximum(qy - WH // 2, 0), HEIGHT - WH)
    left = tl.minimum(tl.maximum(qx - WW // 2, 0), WIDTH - WW)
    base_left = tl.minimum(tl.maximum(segment * BW - WW // 2, 0), WIDTH - WW)
    base_top = tl.minimum(tl.maximum(row_tile * BH - WH // 2, 0), HEIGHT - WH)
    q = tl.load(
        Q + batch * qs0 + qi[:, None] * qs1 + head * qs2 + d[None, :],
        valid_q[:, None],
        0,
    )
    if INT8:
        q_scales = Q_SCALE + (batch * HEADS + head) * FRAMES * HEIGHT * WIDTH
        q_scale = tl.load(q_scales + qi, valid_q, 0.0) * SCALE
        k_scales = K_SCALE + (batch * HEADS + head) * KEY_FRAMES * HEIGHT * WIDTH
    acc = tl.full((BM, DIM), 0, tl.float32)
    maximum = tl.full((BM,), -float("inf"), tl.float32)
    denominator = tl.full((BM,), 0, tl.float32)
    logical_qt = qt + QUERY_OFFSET - KEY_OFFSET
    first_t = tl.maximum(0, logical_qt - TW + 1)
    last_t = tl.minimum(KEY_FRAMES, logical_qt + 1)
    for kt in range(first_t, last_t):
        for offset in range(triton.cdiv(ROWS * COLS, BN)):
            p = offset * BN + tl.arange(0, BN)
            ky = base_top + p // COLS
            kx = base_left + p % COLS
            valid_k = (p < ROWS * COLS) & (kx < WIDTH) & (ky < HEIGHT)
            ki = kt * HEIGHT * WIDTH + ky * WIDTH + kx
            k = tl.load(
                K + batch * ks0 + ki[None, :] * ks1 + head * ks2 + d[:, None],
                valid_k[None, :],
                0,
            )
            if INT8:
                # One scale per token: the integer dot products are exact.
                k_scale = tl.load(k_scales + ki, valid_k, 0.0)
                scores = tl.dot(q, k).to(tl.float32) * (q_scale[:, None] * k_scale[None, :])
            else:
                scores = tl.dot(q, k).to(tl.float32) * SCALE
            allowed = (
                valid_k[None, :]
                & (ky[None, :] >= top[:, None])
                & (ky[None, :] < top[:, None] + WH)
                & (kx[None, :] >= left[:, None])
                & (kx[None, :] < left[:, None] + WW)
            )
            scores = tl.where(allowed, scores, -float("inf"))
            new_max = tl.maximum(maximum, tl.max(scores, 1))
            safe_max = tl.where(new_max == -float("inf"), 0.0, new_max)
            probabilities = tl.exp2(scores - safe_max[:, None])
            correction = tl.exp2(maximum - safe_max)
            v = tl.load(
                V + batch * vs0 + ki[:, None] * vs1 + head * vs2 + d[None, :],
                valid_k[:, None],
                0,
            )
            acc = acc * correction[:, None]
            if INT8:  # FP16 sums within a key block, FP32 across blocks
                acc += tl.dot(
                    probabilities.to(tl.float16), v.to(tl.float16), out_dtype=tl.float16
                ).to(tl.float32)
            else:
                acc += tl.dot(probabilities.to(v.dtype), v)
            denominator = denominator * correction + tl.sum(probabilities, 1)
            maximum = new_max
    output = acc / denominator[:, None]
    tl.store(
        OUT + ((batch * FRAMES * HEIGHT * WIDTH + qi[:, None]) * HEADS + head) * DIM + d[None, :],
        output,
        valid_q[:, None],
    )


def spatial_attention(query, key, value, spec: SpatialAttentionSpec):
    """[B,T*H*W,heads,dim] -> same layout, exact shifted rectangular mask."""
    if torch.is_grad_enabled() and any(t.requires_grad for t in (query, key, value)):
        raise RuntimeError("Spatial Triton attention is inference-only")
    if not query.is_cuda or query.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("Spatial Triton attention requires CUDA BF16/FP16")
    if key.dtype != value.dtype:
        raise ValueError("Spatial attention requires matching batch, heads, dtype and device")
    return _launch(query, key, value, spec, query.dtype)


def spatial_attention_int8(query, query_scale, key, key_scale, value, spec, dtype):
    """spatial_attention with INT8 Q/K [B,heads,T*H*W,dim] and FP32 scales
    [B,heads,T*H*W] (see rotary.rotate_quantize) and BF16/FP16 V
    [B,T*H*W,heads,dim]; the output in ``dtype``. Not bit-identical."""
    if query.dtype != torch.int8 or value.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("INT8 spatial attention requires INT8 Q/K and BF16/FP16 V")
    if any(
        not scale.is_contiguous() or scale.shape != tensor.shape[:3] or not tensor.is_contiguous()
        for tensor, scale in ((query, query_scale), (key, key_scale))
    ):
        raise ValueError("INT8 spatial attention: unexpected Q/K or scales")
    return _launch(
        query.transpose(1, 2), key.transpose(1, 2), value, spec, dtype, query_scale, key_scale
    )


@triton.jit(do_not_specialize=["KEY_FRAMES", "HEIGHT", "WIDTH"])
def _tile_forward(
    Q, Q_SCALE, K, K_SCALE, V, OUT, v_token_stride, v_head_stride,
    KEY_FRAMES, HEIGHT, WIDTH,
    WH: tl.constexpr, WW: tl.constexpr, HEADS: tl.constexpr, DIM: tl.constexpr,
    BH: tl.constexpr, BW: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
):
    """One query frame; every query of a tile attends to the same window."""
    n = HEIGHT * WIDTH
    head = tl.program_id(2)
    tile_y, tile_x = tl.program_id(0) * BH, tl.program_id(1) * BW
    index = tl.arange(0, BM)
    qy, qx = tile_y + index // BW, tile_x + index % BW
    valid_q = (qy < HEIGHT) & (qx < WIDTH)
    qi = tl.where(valid_q, qy * WIDTH + qx, 0)
    # Around the tile's centre, inside the frame.
    top = tl.minimum(tl.maximum(tile_y + BH // 2 - WH // 2, 0), HEIGHT - WH)
    left = tl.minimum(tl.maximum(tile_x + BW // 2 - WW // 2, 0), WIDTH - WW)
    d = tl.arange(0, DIM)
    q = tl.load(Q + (head * n + qi[:, None]) * DIM + d[None, :], valid_q[:, None], 0)
    softmax_scale: tl.constexpr = DIM**-0.5 * 1.4426950408889634  # for exp2
    q_scale = tl.load(Q_SCALE + head * n + qi, valid_q, 0.0) * softmax_scale
    acc = tl.full((BM, DIM), 0, tl.float32)
    maximum = tl.full((BM,), -float("inf"), tl.float32)
    denominator = tl.full((BM,), 0, tl.float32)
    for frame in range(0, KEY_FRAMES):
        for block in range(0, tl.cdiv(WH * WW, BN)):
            p = block * BN + tl.arange(0, BN)
            valid_k = p < WH * WW
            token = frame * n + (top + p // WW) * WIDTH + left + p % WW
            token = tl.where(valid_k, token, 0)
            ki = head * KEY_FRAMES * n + token
            k = tl.load(K + ki[None, :] * DIM + d[:, None], valid_k[None, :], 0)
            k_scale = tl.load(K_SCALE + ki, valid_k, 0.0)
            # One scale per token: the integer dot products are exact.
            scores = tl.dot(q, k).to(tl.float32) * (q_scale[:, None] * k_scale[None, :])
            scores = tl.where(valid_k[None, :], scores, -float("inf"))
            new_max = tl.maximum(maximum, tl.max(scores, 1))
            probabilities = tl.exp2(scores - new_max[:, None])
            correction = tl.exp2(maximum - new_max)
            v = tl.load(
                V + token[:, None] * v_token_stride + head * v_head_stride + d[None, :],
                valid_k[:, None],
                0,
            )
            # FP16 sums within a block of keys, FP32 across blocks.
            acc = acc * correction[:, None] + tl.dot(
                probabilities.to(tl.float16), v.to(tl.float16), out_dtype=tl.float16
            ).to(tl.float32)
            denominator = denominator * correction + tl.sum(probabilities, 1)
            maximum = new_max
    tl.store(
        OUT + (qi[:, None] * HEADS + head) * DIM + d[None, :],
        acc / denominator[:, None],
        valid_q[:, None],
    )


def tile_attention_int8(query, query_scale, key, key_scale, value, spec, dtype):
    """spatial_attention_int8 with one window per tile of 4 x 16 queries, centred on the
    tile instead of on every query: as many keys per query, but a program reads those of
    one window rather than the union of 64 (22 x 40 tokens per frame instead of 25 x 64).
    A query sees up to 2 rows and 8 columns less on one side, and more on the other.
    One compiled kernel serves every frame size of at least one window."""
    b, heads, n, dim = query.shape
    height, width, frames = spec.height, spec.width, spec.key_frames
    if (
        b != 1
        or n != height * width
        or key.shape != (b, heads, frames * n, dim)
        or value.shape != (b, frames * n, heads, dim)
        or value.stride(-1) != 1
        or query.dtype != torch.int8
        or key.dtype != torch.int8
        or value.dtype not in (torch.bfloat16, torch.float16)
        or spec.temporal_window < frames
        or not all(
            t.is_cuda and t.is_contiguous() for t in (query, query_scale, key, key_scale)
        )
    ):
        raise ValueError("INT8 tile attention: unexpected tensors.")
    output = torch.empty((b, n, heads, dim), dtype=dtype, device=query.device)
    bh, bw, bn = 4, 16, 64
    grid = (triton.cdiv(height, bh), triton.cdiv(width, bw), heads)
    with torch.cuda.device(query.device):
        _tile_forward[grid](
            query, query_scale, key, key_scale, value, output, value.stride(1), value.stride(2),
            frames, height, width,
            WH=min(spec.window_height, height), WW=min(spec.window_width, width),
            HEADS=heads, DIM=dim, BH=bh, BW=bw, BM=bh * bw, BN=bn,
            num_warps=4, num_stages=2,
        )
    return output


def _launch(query, key, value, spec, dtype, query_scale=None, key_scale=None):
    if (
        key.shape != value.shape
        or query.shape[0] != key.shape[0]
        or query.shape[2:] != key.shape[2:]
        or query.dtype != key.dtype
        or query.device != key.device
        or key.device != value.device
    ):
        raise ValueError("Spatial attention requires matching batch, heads, dtype and device")
    key_frames = spec.frames if spec.key_frames is None else spec.key_frames
    if key.shape[1] != key_frames * spec.height * spec.width:
        raise ValueError("Spatial attention K/V length disagrees with key_frames")
    first_q = spec.query_frame_offset - spec.key_frame_offset
    if first_q < 0 or first_q + spec.frames > key_frames:
        raise ValueError("Every query must have a corresponding key frame")
    b, n, heads, dim = query.shape
    if n != spec.frames * spec.height * spec.width or dim not in (32, 64, 128):
        raise ValueError("Unsupported spatial attention shape")
    if any(t.stride(-1) != 1 for t in (query, key, value)):
        raise ValueError("Spatial attention requires contiguous head dimensions")
    wh, ww = min(spec.window_height, spec.height), min(spec.window_width, spec.width)
    if min(wh, ww, spec.temporal_window) <= 0:
        raise ValueError("Spatial and temporal windows must be positive")
    output = torch.empty(query.shape, dtype=dtype, device=query.device)
    bh, bw, bn = 4, 16, 64
    bm = bh * bw
    cols = triton.next_power_of_2(ww + bw - 1)
    rows = min(spec.height, wh + bh - 1)
    _spatial_forward[
        (
            spec.frames * triton.cdiv(spec.height, bh),
            triton.cdiv(spec.width, bw),
            b * heads,
        )
    ](
        query,
        key,
        value,
        output,
        query_scale,
        key_scale,
        *query.stride()[:3],
        *key.stride()[:3],
        *value.stride()[:3],
        spec.frames,
        key_frames,
        spec.query_frame_offset,
        spec.key_frame_offset,
        spec.height,
        spec.width,
        wh,
        ww,
        spec.temporal_window,
        heads,
        dim,
        dim**-0.5 * 1.4426950408889634,
        bh,
        bw,
        bm,
        bn,
        cols,
        rows,
        query_scale is not None,
        num_warps=4,
        num_stages=2,
    )
    return output
