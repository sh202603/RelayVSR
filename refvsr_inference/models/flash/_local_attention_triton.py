# The INT8 kernel and the split K/V planes are adapted from
# https://github.com/qlmq/RelayVSR (Apache-2.0).
"""Fused query-centred local attention for inference (forward only)."""

import torch
import triton
import triton.language as tl


@triton.jit
def _rotate_relative(x, COSINE, SINE, lag, TD: tl.constexpr, INVERSE: tl.constexpr = False):
    """Rotate adjacent temporal channel pairs of an [N,D] tile."""
    d = tl.arange(0, x.shape[1])
    cosine = tl.load(COSINE + lag * TD + d, d < TD, 1).to(tl.float32)
    sine = tl.load(SINE + lag * TD + d, d < TD, 0).to(tl.float32)
    if INVERSE:
        sine = -sine
    paired = tl.gather(x, tl.broadcast_to((d ^ 1)[None, :], x.shape), axis=1)
    sign = tl.where(d % 2 == 0, -1.0, 1.0)
    # Match eager RoPE's multiply-then-add rounding for BF16/FP16 keys.
    direct = (x.to(tl.float32) * cosine[None, :]).to(x.dtype).to(tl.float32)
    cross = (paired.to(tl.float32) * sine[None, :]).to(x.dtype).to(tl.float32)
    return (direct + cross * sign[None, :]).to(x.dtype)


@triton.jit
def _forward(
    Q,
    K,
    V,
    K2,
    V2,
    QS,
    KS,
    KS2,
    OUT,
    LSE,
    PLANE_MASK,
    REL_COS,
    REL_SIN,
    TD: tl.constexpr,
    HAS_PLANE_MASK: tl.constexpr,
    HEIGHT: tl.constexpr,
    WIDTH: tl.constexpr,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    D: tl.constexpr,
    WHS: tl.constexpr,
    WWS: tl.constexpr,
    COLS: tl.constexpr,
    QF: tl.constexpr,
    NF: tl.constexpr,
    CP: tl.constexpr,
    TW: tl.constexpr,
    CAUSAL: tl.constexpr,
    P1: tl.constexpr,
    BH: tl.constexpr,
    BW: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    INT8: tl.constexpr = False,
):
    n: tl.constexpr = HEIGHT * WIDTH
    tile_y, tile_x, bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    qt = tile_y // triton.cdiv(HEIGHT, BH)
    tile_y = tile_y % triton.cdiv(HEIGHT, BH)
    batch, head = bh // HQ, bh % HQ
    kv_head = head // (HQ // HK)
    row = tl.arange(0, BM)
    qy, qx = tile_y * BH + row // BW, tile_x * BW + row % BW
    qi = qt * n + qy * WIDTH + qx
    valid_q = (qy < HEIGHT) & (qx < WIDTH)
    d = tl.arange(0, D)
    q = tl.load(
        Q + ((batch * HQ + head) * QF * n + qi[:, None]) * D + d[None, :],
        valid_q[:, None],
        0,
    )
    if INT8:
        query_scale = tl.load(QS + (batch * HQ + head) * QF * n + qi, valid_q, 0)
    acc = tl.full((BM, D), 0, tl.float32)
    maximum = tl.full((BM,), -float("inf"), tl.float32)
    denominator = tl.full((BM,), 0, tl.float32)
    scale: tl.constexpr = D**-0.5 * 1.4426950408889634
    for source in tl.static_range(len(WHS)):
        if CAUSAL and source >= CP:
            plane = CP + qt - TW + 1 + source - CP
            valid_plane = plane >= CP
        else:
            plane = source
            valid_plane = True
        if HAS_PLANE_MASK:
            # Dynamo's Triton mutation analysis may represent bool pointers as
            # uint8. Load masks must remain i1 in both tracing and execution.
            valid_plane = valid_plane & tl.load(
                PLANE_MASK + batch * NF + plane, mask=valid_plane, other=0
            ).to(tl.int1)
        # Planes [0, P1) are in K/V, the rest in K2/V2 (P1 == NF: all in K/V).
        # The split is static: CAUSAL planes (computed at run time) are not split.
        if source >= P1:
            k_base, v_base, s_base, local_plane, planes = K2, V2, KS2, plane - P1, NF - P1
        else:
            k_base, v_base, s_base, local_plane, planes = K, V, KS, plane, P1
        wh = WHS[source]
        ww = WWS[source]
        cols = COLS[source]
        rows = wh + BH - 1
        top, left = tile_y * BH - wh // 2, tile_x * BW - ww // 2
        # Blocks whose rows all lie outside the frame are fully masked: they
        # leave the running max, sum and accumulator unchanged, so skipping
        # them gives bit-identical results.
        first_block = (tl.maximum(-top, 0) * cols) // BN
        last_block = tl.cdiv(tl.minimum(rows, HEIGHT - top) * cols, BN)
        for offset in range(first_block, last_block):
            p = offset * BN + tl.arange(0, BN)
            ky, kx = top + p // cols, left + p % cols
            valid_k = (p < rows * cols) & (ky >= 0) & (ky < HEIGHT) & (kx >= 0) & (kx < WIDTH)
            valid_k = valid_k & valid_plane
            ki = local_plane * n + ky * WIDTH + kx
            k = tl.load(
                k_base + ((batch * HK + kv_head) * planes * n + ki[None, :]) * D + d[:, None],
                valid_k[None, :],
                0,
            )
            if TD and source >= CP:
                k = tl.trans(_rotate_relative(tl.trans(k), REL_COS, REL_SIN, qt + CP - plane, TD))
            if INT8:
                # INT8 Q and K with one scale per token: exact integer dot
                # products, then the scales.
                key_scale = tl.load(
                    s_base + (batch * HK + kv_head) * planes * n + ki, valid_k, 0
                )
                scores = (
                    tl.dot(q, k).to(tl.float32)
                    * (query_scale[:, None] * key_scale[None, :])
                    * scale
                )
            else:
                scores = tl.dot(q, k).to(tl.float32) * scale
            allowed = (
                valid_k[None, :]
                & (ky[None, :] >= qy[:, None] - wh // 2)
                & (ky[None, :] < qy[:, None] + wh // 2)
                & (kx[None, :] >= qx[:, None] - ww // 2)
                & (kx[None, :] < qx[:, None] + ww // 2)
            )
            scores = tl.where(allowed, scores, -float("inf"))
            new_max = tl.maximum(maximum, tl.max(scores, 1))
            safe_max = tl.where(new_max == -float("inf"), 0.0, new_max)
            probabilities = tl.exp2(scores - safe_max[:, None])
            correction = tl.exp2(maximum - safe_max)
            v = tl.load(
                v_base + ((batch * HK + kv_head) * planes * n + ki[:, None]) * D + d[None, :],
                valid_k[:, None],
                0,
            )
            if INT8:
                # FP16 P and V with FP16 accumulation within the block (twice
                # the tensor core rate of FP32 accumulation on GeForce GPUs).
                acc = acc * correction[:, None] + tl.dot(
                    probabilities.to(tl.float16), v, out_dtype=tl.float16
                ).to(tl.float32)
            else:
                acc = acc * correction[:, None] + tl.dot(probabilities.to(v.dtype), v)
            denominator = denominator * correction + tl.sum(probabilities, 1)
            maximum = new_max
    if HAS_PLANE_MASK:
        result = acc / tl.where(denominator > 0, denominator, 1.0)[:, None]
    else:
        result = acc / denominator[:, None]
    tl.store(
        OUT + ((batch * HQ + head) * QF * n + qi[:, None]) * D + d[None, :],
        result,
        valid_q[:, None],
    )
    tl.store(LSE + (batch * HQ + head) * QF * n + qi, maximum + tl.log2(denominator), valid_q)


@torch.no_grad()
def triton_local_attention(
    query,
    key,
    value,
    height,
    width,
    windows,
    query_frames=1,
    condition_planes=None,
    temporal_window=1,
    kv_plane_mask=None,
    relative_rope=None,
    video_key=None,
    video_value=None,
):
    """With video_key / video_value, key / value hold only the leading planes
    and the rest follow in video_key / video_value (not with condition_planes)."""
    with torch.cuda.device(query.device):
        return _run(
            query,
            key,
            value,
            height,
            width,
            windows,
            query_frames,
            condition_planes,
            temporal_window,
            kv_plane_mask,
            relative_rope,
            video_key,
            video_value,
        )


def _run(
    query,
    key,
    value,
    height,
    width,
    windows,
    query_frames,
    condition_planes,
    temporal_window,
    kv_plane_mask,
    relative_rope,
    video_key,
    video_value,
):
    q, k, v = query.contiguous(), key.contiguous(), value.contiguous()
    n = height * width
    if video_key is not None:
        if condition_planes is not None:
            raise ValueError("Split KV is not supported with condition_planes.")
        k2, v2 = video_key.contiguous(), video_value.contiguous()
        first_planes = k.shape[2] // n
    else:
        k2, v2, first_planes = k, v, len(windows)
    plane_mask = kv_plane_mask.contiguous() if kv_plane_mask is not None else None
    relative_cos, relative_sin = (
        tuple(table.contiguous() for table in relative_rope)
        if relative_rope is not None
        else (None, None)
    )
    temporal_dim = relative_cos.shape[-1] if relative_cos is not None else 0
    b, hq, tokens, d = q.shape
    hk = k.shape[1]
    output = torch.empty_like(q)
    lse = torch.empty((b, hq, tokens), device=q.device, dtype=torch.float32)
    causal = condition_planes is not None
    cp = condition_planes if causal else 0
    selected_windows = windows[:cp] + (windows[cp],) * temporal_window if causal else windows
    whs, wws = (
        tuple(w[0] for w in selected_windows),
        tuple(w[1] for w in selected_windows),
    )
    bh, bw, bn, warps, stages = 4, 16, 64, 4, 2
    grid = (query_frames * triton.cdiv(height, bh), triton.cdiv(width, bw), b * hq)
    _forward[grid](
        q,
        k,
        v,
        k2,
        v2,
        None,
        None,
        None,
        output,
        lse,
        plane_mask,
        relative_cos,
        relative_sin,
        temporal_dim,
        plane_mask is not None,
        height,
        width,
        hq,
        hk,
        d,
        whs,
        wws,
        tuple(triton.next_power_of_2(ww + bw - 1) for ww in wws),
        query_frames,
        len(windows),
        cp,
        temporal_window,
        causal,
        first_planes,
        bh,
        bw,
        bh * bw,
        bn,
        num_warps=warps,
        num_stages=stages,
        enable_fp_fusion=temporal_dim == 0,
    )
    return output


@torch.no_grad()
def triton_local_attention_int8(
    query,
    query_scale,
    key,
    key_scale,
    value,
    video_key,
    video_key_scale,
    video_value,
    height,
    width,
    windows,
    kv_plane_mask=None,
    out_dtype=torch.bfloat16,
):
    """Single-frame local attention with INT8 Q/K and FP16 V (see rope_quantize).

    query [B,Hq,H*W,D] INT8 with query_scale [B,Hq,H*W] FP32; key / value the
    leading KV planes and video_key / video_value the rest, keys INT8 with
    per-token FP32 scales, values FP16. Not bit-identical to the BF16 kernel:
    it also uses a larger query tile, which changes the order of the sums.
    """
    n = height * width
    tensors = (query, key, value, video_key, video_value)
    if (
        query.dtype != torch.int8
        or key.dtype != torch.int8
        or video_key.dtype != torch.int8
        or value.dtype != torch.float16
        or video_value.dtype != torch.float16
        or query.shape[-1] != 64
        or not all(t.is_cuda and t.is_contiguous() for t in tensors)
        or query.shape[2] != n
        or key.shape[2] % n
        or key.shape[2] + video_key.shape[2] != len(windows) * n
        or query_scale.shape != query.shape[:3]
        or key_scale.shape != key.shape[:3]
        or video_key_scale.shape != video_key.shape[:3]
    ):
        raise ValueError("INT8 local attention: unexpected tensors.")
    plane_mask = kv_plane_mask.contiguous() if kv_plane_mask is not None else None
    b, hq, tokens, d = query.shape
    hk = key.shape[1]
    output = torch.empty(query.shape, device=query.device, dtype=out_dtype)
    lse = torch.empty((b, hq, tokens), device=query.device, dtype=torch.float32)
    whs, wws = tuple(w[0] for w in windows), tuple(w[1] for w in windows)
    # Fastest on an RTX 4070 Ti Super at 1080p and 4K output (8 x 16 query
    # tiles: 1.55-1.6x the BF16 kernel with its 4 x 16).
    bh, bw, bn, warps, stages = 8, 16, 64, 4, 2
    with torch.cuda.device(query.device):
        _forward[(triton.cdiv(height, bh), triton.cdiv(width, bw), b * hq)](
            query,
            key,
            value,
            video_key,
            video_value,
            query_scale.contiguous(),
            key_scale.contiguous(),
            video_key_scale.contiguous(),
            output,
            lse,
            plane_mask,
            None,
            None,
            0,
            plane_mask is not None,
            height,
            width,
            hq,
            hk,
            d,
            whs,
            wws,
            # Multiples of 8, not powers of two: 40 instead of 64 columns for a
            # 24-wide window (22% faster), the same for the trained ones.
            tuple(-(-(ww + bw - 1) // 8) * 8 for ww in wws),
            1,
            len(windows),
            0,
            1,
            False,
            key.shape[2] // n,
            bh,
            bw,
            bh * bw,
            bn,
            True,
            num_warps=warps,
            num_stages=stages,
        )
    return output
