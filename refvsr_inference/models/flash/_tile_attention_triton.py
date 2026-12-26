# Adapted from https://github.com/qlmq/RelayVSR (Apache-2.0).
"""INT8 local attention with one key area per query tile (--flash-attention-range tile),
and the kernel that prepares its queries, keys and values.

_local_attention_triton centres a window on every query. A program computes a tile of
8 x 16 queries, so it reads the union of their windows and masks what each query may not
see: with 24 x 24 windows that is 31 x 40 keys for 576 used. Here every query of a tile
attends to the whole area read for the tile, the tile itself and REACH tokens around it:

- keyframes: 8 tokens around the tile (24 x 32 keys, no mask). A query sees 8 to 23
  tokens to each side, inside the 24 of the trained window;
- video frames: 4 tokens around the tile (16 x 24 keys), masked to the trained 24 x 24
  window, which the tile's corners would exceed.

More keys per query than the narrow range in three quarters of its time. Every second layer
moves the tiles by half their size, so that their edges do not add up in the output.

The width is a constant of the kernel (faster than as an argument, but compiled once per
width); everything else about the frame is an argument.
"""

import torch
import triton
import triton.language as tl

TILE = (8, 16)  # queries per program (rows, columns)
CONDITION_REACH = (8, 8)
VIDEO_REACH = (4, 4)
_KEYS = 64  # per step


# One compiled kernel for every height, shift and history: without do_not_specialize
# Triton compiles again for arguments that are 1 or a multiple of 16.
@triton.jit(do_not_specialize=["HEIGHT", "SHIFT", "HAS_PREVIOUS"])
def _tile_attention(
    Q, Q_SCALE, K, K_SCALE, V, K2, K2_SCALE, V2, OUT, OUT_SCALE,
    HEIGHT, SHIFT, HAS_PREVIOUS,
    WIDTH: tl.constexpr, HQ: tl.constexpr, HK: tl.constexpr, D: tl.constexpr,
    ROWS: tl.constexpr, COLS: tl.constexpr, REACH_Y: tl.constexpr, REACH_X: tl.constexpr,
    HALF_Y: tl.constexpr, HALF_X: tl.constexpr,
    BH: tl.constexpr, BW: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
    INT8_OUT: tl.constexpr,
):
    """Four KV planes: the keyframes (K, V) and the previous and current frame (K2, V2)."""
    n = HEIGHT * WIDTH
    head = tl.program_id(2)
    kv_head = head // (HQ // HK)
    # In half tiles (SHIFT is 0 or 1): the compiler then knows the origin's alignment,
    # and the kernel is 8% faster than with an offset in tokens.
    tile_y = (2 * tl.program_id(0) - SHIFT) * (BH // 2)
    tile_x = (2 * tl.program_id(1) - SHIFT) * (BW // 2)
    index = tl.arange(0, BM)
    qy, qx = tile_y + index // BW, tile_x + index % BW
    valid_q = (qy >= 0) & (qy < HEIGHT) & (qx >= 0) & (qx < WIDTH)
    qi = tl.where(valid_q, qy * WIDTH + qx, 0)
    d = tl.arange(0, D)
    q = tl.load(Q + (head * n + qi[:, None]) * D + d[None, :], valid_q[:, None], 0)
    softmax_scale: tl.constexpr = D**-0.5 * 1.4426950408889634  # for exp2
    q_scale = tl.load(Q_SCALE + head * n + qi, valid_q, 0.0) * softmax_scale
    acc = tl.full((BM, D), 0, tl.float32)
    maximum = tl.full((BM,), -float("inf"), tl.float32)
    denominator = tl.full((BM,), 0, tl.float32)
    for plane in tl.static_range(4):
        if plane >= 2:
            k_base, s_base, v_base = K2, K2_SCALE, V2
        else:
            k_base, s_base, v_base = K, K_SCALE, V
        first_token = (kv_head * 2 + plane % 2) * n
        rows = ROWS[plane]
        cols = COLS[plane]
        top, left = tile_y - REACH_Y[plane], tile_x - REACH_X[plane]
        # Only the blocks with rows inside the frame.
        first_block = (tl.maximum(-top, 0) * cols) // BN
        last_block = tl.cdiv(tl.minimum(rows, HEIGHT - top) * cols, BN)
        if plane == 2:
            last_block = last_block * HAS_PREVIOUS
        for block in range(first_block, last_block):
            p = block * BN + tl.arange(0, BN)
            ky, kx = top + p // cols, left + p % cols
            valid_k = (p < rows * cols) & (ky >= 0) & (ky < HEIGHT) & (kx >= 0) & (kx < WIDTH)
            ki = tl.where(valid_k, first_token + ky * WIDTH + kx, 0)
            k = tl.load(k_base + ki[None, :] * D + d[:, None], valid_k[None, :], 0)
            k_scale = tl.load(s_base + ki, valid_k, 0.0)
            # One scale per token: the integer dot products are exact.
            scores = tl.dot(q, k).to(tl.float32) * (q_scale[:, None] * k_scale[None, :])
            allowed = valid_k[None, :]
            if plane >= 2:
                allowed = (
                    allowed
                    & (ky[None, :] >= qy[:, None] - HALF_Y)
                    & (ky[None, :] < qy[:, None] + HALF_Y)
                    & (kx[None, :] >= qx[:, None] - HALF_X)
                    & (kx[None, :] < qx[:, None] + HALF_X)
                )
            scores = tl.where(allowed, scores, -float("inf"))
            new_max = tl.maximum(maximum, tl.max(scores, 1))
            safe_max = tl.where(new_max == -float("inf"), 0.0, new_max)
            probabilities = tl.exp2(scores - safe_max[:, None])
            correction = tl.exp2(maximum - safe_max)
            v = tl.load(v_base + ki[:, None] * D + d[None, :], valid_k[:, None], 0)
            # FP16 sums within a block of keys, FP32 across blocks.
            acc = acc * correction[:, None] + tl.dot(
                probabilities.to(tl.float16), v, out_dtype=tl.float16
            ).to(tl.float32)
            denominator = denominator * correction + tl.sum(probabilities, 1)
            maximum = new_max
    result = acc / tl.where(denominator > 0, denominator, 1.0)[:, None]
    target = OUT + (head * n + qi[:, None]) * D + d[None, :]
    if INT8_OUT:
        scale = tl.maximum(tl.max(tl.abs(result), 1), 1e-12) / 127.0
        result = result * (1.0 / scale)[:, None]
        result = tl.where(result >= 0, result + 0.5, result - 0.5)  # half away from zero
        tl.store(OUT_SCALE + head * n + qi, scale, valid_q)
        tl.store(target, result.to(tl.int8), valid_q[:, None])
    else:
        tl.store(target, result, valid_q[:, None])


def tile_attention_int8(
    query, query_scale, key, key_scale, value, video_key, video_key_scale, video_value,
    height, width, *, video_window, shifted=False, has_previous=True,
):
    """(INT8 [1, Hq, H*W, 64], FP32 scales [1, Hq, H*W]): the attention's result, with a
    scale per token and head (see _int8_linear.Chunked).

    query, key, video_key: INT8 [1, heads, planes * H*W, 64] with FP32 scales per token,
    value, video_value: FP16; each of key and video_key holds two planes. The previous
    frame's plane is skipped unless ``has_previous``. ``shifted``: tiles moved by half.
    """
    n = height * width
    if (
        query.shape[0] != 1
        or query.shape[2] != n
        or query.shape[3] != 64
        or key.shape != value.shape
        or video_key.shape != value.shape
        or video_value.shape != value.shape
        or value.shape[2] != 2 * n
        or any(t.dtype != torch.int8 for t in (query, key, video_key))
        or any(t.dtype != torch.float16 for t in (value, video_value))
        or not all(
            t.is_cuda and t.is_contiguous()
            for t in (
                query, query_scale, key, key_scale, value,
                video_key, video_key_scale, video_value,
            )
        )
    ):
        raise ValueError("INT8 tile attention: unexpected tensors.")
    heads, kv_heads = query.shape[1], key.shape[1]
    output = torch.empty(query.shape, device=query.device, dtype=torch.int8)
    output_scale = torch.empty(query.shape[:3], device=query.device, dtype=torch.float32)
    bh, bw = TILE
    offset_y, offset_x = (bh // 2, bw // 2) if shifted else (0, 0)
    reach = (CONDITION_REACH,) * 2 + (VIDEO_REACH,) * 2
    with torch.cuda.device(query.device):
        _tile_attention[
            (triton.cdiv(height + offset_y, bh), triton.cdiv(width + offset_x, bw), heads)
        ](
            query, query_scale, key, key_scale, value,
            video_key, video_key_scale, video_value, output, output_scale,
            height, int(shifted), int(has_previous),
            WIDTH=width, HQ=heads, HK=kv_heads, D=query.shape[3],
            ROWS=tuple(bh + 2 * y for y, _ in reach), COLS=tuple(bw + 2 * x for _, x in reach),
            REACH_Y=tuple(y for y, _ in reach), REACH_X=tuple(x for _, x in reach),
            HALF_Y=video_window[0] // 2, HALF_X=video_window[1] // 2,
            BH=bh, BW=bw, BM=bh * bw, BN=_KEYS, INT8_OUT=True,
            num_warps=4, num_stages=2,
        )
    return output, output_scale


@triton.jit
def _load_pairs(pointer, valid, BT: tl.constexpr, HALF: tl.constexpr):
    """[BT, 2 * HALF] values as FP32 (even, odd) channels."""
    x = tl.load(pointer + tl.arange(0, 2 * HALF)[None, :], valid[:, None], 0.0).to(tl.float32)
    return tl.split(tl.reshape(x, (BT, HALF, 2)))


@triton.jit
def _rotate_store(
    even, odd, cosine, sine, OUT, OUT_SCALE, t, valid, BT: tl.constexpr, HALF: tl.constexpr,
    SHIFT, HAS_SHIFT: tl.constexpr,
):
    """RoPE, minus an optional vector, stored in INT8 with a scale per token."""
    x = even * cosine - odd * sine
    y = even * sine + odd * cosine
    if HAS_SHIFT:
        i = tl.arange(0, HALF)
        x -= tl.load(SHIFT + 2 * i)[None, :]
        y -= tl.load(SHIFT + 2 * i + 1)[None, :]
    largest = tl.maximum(tl.max(tl.abs(x), 1), tl.max(tl.abs(y), 1))
    scale = tl.maximum(largest, 1e-12) / 127.0
    values = tl.reshape(tl.join(x, y), (BT, 2 * HALF)) * (1.0 / scale)[:, None]
    values = tl.where(values >= 0, values + 0.5, values - 0.5)  # half away from zero
    tl.store(
        OUT + t[:, None] * (2 * HALF) + tl.arange(0, 2 * HALF)[None, :],
        values.to(tl.int8), valid[:, None],
    )
    tl.store(OUT_SCALE + t, scale, valid)


@triton.jit
def _normalize(even, odd, WEIGHT, eps, HALF: tl.constexpr):
    """RMSNorm of the channels."""
    i = tl.arange(0, HALF)
    mean = (tl.sum(even * even, 1) + tl.sum(odd * odd, 1)) / (2 * HALF)
    inverse = tl.rsqrt(mean + eps)[:, None]
    return (
        even * inverse * tl.load(WEIGHT + 2 * i).to(tl.float32)[None, :],
        odd * inverse * tl.load(WEIGHT + 2 * i + 1).to(tl.float32)[None, :],
    )


@triton.jit(do_not_specialize=["T", "HAS_PREVIOUS"])
def _prepare_qkv(
    P, PREVIOUS_K, PREVIOUS_V, COS, SIN, PREVIOUS_COS, PREVIOUS_SIN, SHIFT, K_WEIGHT, V_WEIGHT,
    Q, Q_SCALE, K, K_SCALE, V, CACHE_K,
    T, previous_k_stride, previous_v_stride, k_eps, v_eps, HAS_PREVIOUS,
    HQ: tl.constexpr, HK: tl.constexpr, HALF: tl.constexpr, BT: tl.constexpr,
):
    D: tl.constexpr = 2 * HALF
    CHANNELS: tl.constexpr = (HQ + 2 * HK) * D
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    valid = t < T
    i = tl.arange(0, HALF)
    d = tl.arange(0, D)
    # The tables hold every value twice, for the two channels of a pair.
    pairs = t[:, None] * D + 2 * i[None, :]
    cosine = tl.load(COS + pairs, valid[:, None], 0.0).to(tl.float32)
    sine = tl.load(SIN + pairs, valid[:, None], 0.0).to(tl.float32)
    row = P + t[:, None] * CHANNELS
    for head in tl.static_range(HQ):
        even, odd = _load_pairs(row + head * D, valid, BT, HALF)
        _rotate_store(
            even, odd, cosine, sine, Q + head * T * D, Q_SCALE + head * T, t, valid, BT, HALF,
            SHIFT, False,
        )
    for group in tl.static_range(HK):
        # The key: normalized, cached unrotated in BF16 for the next frame, rotated.
        even, odd = _load_pairs(row + (HQ + group) * D, valid, BT, HALF)
        even, odd = _normalize(even, odd, K_WEIGHT, k_eps, HALF)
        even, odd = even.to(CACHE_K.dtype.element_ty), odd.to(CACHE_K.dtype.element_ty)
        tl.store(
            CACHE_K + (group * T + t[:, None]) * D + d[None, :],
            tl.reshape(tl.join(even, odd), (BT, D)), valid[:, None],
        )
        plane = (group * 2 + 1) * T
        shift = SHIFT + group * D
        _rotate_store(
            even.to(tl.float32), odd.to(tl.float32), cosine, sine, K + plane * D, K_SCALE + plane,
            t, valid, BT, HALF, shift, True,
        )
        even, odd = _load_pairs(row + (HQ + HK + group) * D, valid, BT, HALF)
        even, odd = _normalize(even, odd, V_WEIGHT, v_eps, HALF)
        tl.store(
            V + (plane + t[:, None]) * D + d[None, :],
            tl.reshape(tl.join(even, odd), (BT, D)).to(tl.float16), valid[:, None],
        )
    if HAS_PREVIOUS:
        cosine = tl.load(PREVIOUS_COS + pairs, valid[:, None], 0.0).to(tl.float32)
        sine = tl.load(PREVIOUS_SIN + pairs, valid[:, None], 0.0).to(tl.float32)
        for group in tl.static_range(HK):
            plane = group * 2 * T
            source = PREVIOUS_K + group * previous_k_stride + t[:, None] * D
            even, odd = _load_pairs(source, valid, BT, HALF)
            _rotate_store(
                even, odd, cosine, sine, K + plane * D, K_SCALE + plane, t, valid, BT, HALF,
                SHIFT + group * D, True,
            )
            value = tl.load(
                PREVIOUS_V + group * previous_v_stride + t[:, None] * D + d[None, :],
                valid[:, None], 0.0,
            )
            tl.store(V + (plane + t[:, None]) * D + d[None, :], value, valid[:, None])


def prepare_qkv(projected, previous, rope, previous_rope, shift, key_norm, value_norm, heads):
    """Queries, keys and values for the INT8 attention from the fused QKV projection
    ``projected`` [T, (heads + 2 * groups) * 64] of a frame, in one pass over the tokens:

    (INT8 queries [1, heads, T, 64], scales, INT8 keys of the previous and current frame
    [1, groups, 2 * T, 64], scales, FP16 values of both, BF16 keys to cache [1, groups, T, 64]).

    previous: (key, value) of the previous frame as cached, or None: its planes are then
    left unset. Keys and values are normalized (RMSNorm), queries and keys rotated by
    ``rope`` (the previous frame's by ``previous_rope``), ``shift`` [1, groups, 64] is
    subtracted from the keys, and both get one INT8 scale per token.
    """
    tokens, channels = projected.shape
    dim = shift.shape[-1]
    groups = shift.shape[1]
    if channels != (heads + 2 * groups) * dim or not projected.is_contiguous():
        raise ValueError("Unexpected QKV projection.")
    device, planes = projected.device, 2 * tokens
    query = torch.empty((1, heads, tokens, dim), dtype=torch.int8, device=device)
    query_scale = torch.empty((1, heads, tokens), dtype=torch.float32, device=device)
    key = torch.empty((1, groups, planes, dim), dtype=torch.int8, device=device)
    key_scale = torch.empty((1, groups, planes), dtype=torch.float32, device=device)
    value = torch.empty((1, groups, planes, dim), dtype=torch.float16, device=device)
    cache_key = torch.empty((1, groups, tokens, dim), dtype=projected.dtype, device=device)
    if previous is None:
        previous_key, previous_value, previous_rope = cache_key, value, rope
    else:
        previous_key, previous_value = previous
        if (
            previous_key.shape != cache_key.shape
            or previous_value.shape != cache_key.shape
            or previous_value.dtype != torch.float16
            or previous_key.stride(2) != dim
            or previous_value.stride(2) != dim
        ):
            raise ValueError("Unexpected cached keys or values.")
    block = 64
    with torch.cuda.device(device):
        _prepare_qkv[(triton.cdiv(tokens, block),)](
            projected, previous_key, previous_value,
            *(table.contiguous() for table in (*rope, *previous_rope)),
            shift.contiguous(), key_norm.weight, value_norm.weight,
            query, query_scale, key, key_scale, value, cache_key,
            tokens, previous_key.stride(1), previous_value.stride(1),
            key_norm.eps, value_norm.eps, int(previous is not None),
            HQ=heads, HK=groups, HALF=dim // 2, BT=block, num_warps=4,
        )
    return query, query_scale, key, key_scale, value, cache_key
