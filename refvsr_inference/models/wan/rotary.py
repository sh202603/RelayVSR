"""Rotary position embedding of Wan queries and keys.

The eager form is the reference. On CUDA a fused kernel computes the same values
in one pass over the tensor instead of several strided ones.
"""

import torch
import triton
import triton.language as tl


def apply_wan_rotary_eager(hidden_states, rotary_emb):
    freqs_cos, freqs_sin = rotary_emb
    x1, x2 = hidden_states.unflatten(-1, (-1, 2)).unbind(-1)
    cos, sin = freqs_cos[..., 0::2], freqs_sin[..., 1::2]
    out = torch.empty_like(hidden_states)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x1 * sin + x2 * cos
    return out


@triton.jit
def _rotate(
    X,
    COS,
    SIN,
    OUT,
    ROWS,
    ZERO,
    TOKENS: tl.constexpr,
    HEADS: tl.constexpr,
    D: tl.constexpr,
    BR: tl.constexpr,
):
    row = tl.program_id(0) * BR + tl.arange(0, BR)
    valid = row < ROWS
    token = (row // HEADS) % TOKENS
    d = tl.arange(0, D)
    x = tl.load(X + row[:, None] * D + d[None, :], valid[:, None], 0)
    pair = tl.load(X + row[:, None] * D + (d ^ 1)[None, :], valid[:, None], 0)
    # Channel pair (2i, 2i+1) uses the cosine at 2i and the sine at 2i+1, as the eager form.
    cos = tl.load(COS + token[:, None] * D + (d & -2)[None, :], valid[:, None], 0)
    sin = tl.load(SIN + token[:, None] * D + (d | 1)[None, :], valid[:, None], 0)
    # The eager form rounds both fp32 products before adding them. The compiler contracts
    # the multiply and the add into an FMA even with enable_fp_fusion=False, which is off by
    # one ulp for about one element in 1e5. XOR with a zero it cannot see keeps them apart.
    direct = (x.to(tl.float32) * cos).to(tl.int32, bitcast=True) ^ ZERO
    cross = (pair.to(tl.float32) * sin).to(tl.int32, bitcast=True) ^ ZERO
    direct = direct.to(tl.float32, bitcast=True)
    cross = cross.to(tl.float32, bitcast=True)
    even = (d % 2 == 0)[None, :]
    result = tl.where(even, direct - cross, cross + direct)
    tl.store(OUT + row[:, None] * D + d[None, :], result.to(x.dtype), valid[:, None])


def _fused_supported(hidden_states, freqs_cos, freqs_sin):
    if hidden_states.ndim != 4:
        return False
    _, tokens, _, dim = hidden_states.shape
    return (
        hidden_states.is_cuda
        and hidden_states.dtype in (torch.bfloat16, torch.float16)
        and hidden_states.is_contiguous()
        and hidden_states.numel() > 0
        and dim % 2 == 0
        # The kernel reproduces the promotion of a half-precision tensor with fp32 tables.
        and freqs_cos.dtype == torch.float32
        and freqs_sin.dtype == torch.float32
        and tuple(freqs_cos.shape) == (1, tokens, 1, dim)
        and tuple(freqs_sin.shape) == (1, tokens, 1, dim)
        and freqs_cos.device == hidden_states.device
        and freqs_sin.device == hidden_states.device
        and not hidden_states.requires_grad
    )


def apply_wan_rotary(hidden_states, rotary_emb):
    """Rotate [B,tokens,heads,dim] by per-token tables [1,tokens,1,dim]."""
    freqs_cos, freqs_sin = rotary_emb
    if not _fused_supported(hidden_states, freqs_cos, freqs_sin):
        return apply_wan_rotary_eager(hidden_states, rotary_emb)
    batch, tokens, heads, dim = hidden_states.shape
    out = torch.empty_like(hidden_states)
    rows = batch * tokens * heads
    block_rows = 32
    with torch.cuda.device(hidden_states.device):
        _rotate[(triton.cdiv(rows, block_rows),)](
            hidden_states,
            freqs_cos.contiguous(),
            freqs_sin.contiguous(),
            out,
            rows,
            0,
            tokens,
            heads,
            dim,
            block_rows,
            enable_fp_fusion=False,
        )
    return out


# Adapted from https://github.com/qlmq/RelayVSR (Apache-2.0).
@triton.jit(do_not_specialize=["T"])
def _rotate_quantize(
    X, COS, SIN, OUT, SCALE, T, H, x_batch_stride, x_token_stride, x_head_stride, table_stride,
    HALF: tl.constexpr, BT: tl.constexpr,
):
    batch = tl.program_id(1).to(tl.int64)
    rows = (tl.program_id(0) * BT + tl.arange(0, BT)).to(tl.int64)
    tokens = rows[:, None]
    pairs = 2 * tl.arange(0, HALF)[None, :]
    valid = tokens < T
    cosine = tl.load(COS + tokens * table_stride + pairs, valid, 0.0)
    sine = tl.load(SIN + tokens * table_stride + pairs + 1, valid, 0.0)
    source = X + batch * x_batch_stride + tokens * x_token_stride + pairs
    target = OUT + (batch * H * T + tokens) * (2 * HALF) + pairs
    target_scale = SCALE + batch * H * T + rows
    for _ in range(0, H):
        first = tl.load(source, valid, 0.0).to(tl.float32)
        second = tl.load(source + 1, valid, 0.0).to(tl.float32)
        even = first * cosine - second * sine
        odd = first * sine + second * cosine
        largest = tl.maximum(tl.max(tl.abs(even), 1), tl.max(tl.abs(odd), 1))
        scale = tl.maximum(largest, 1e-12) / 127.0
        inverse = (1.0 / scale)[:, None]
        even = even * inverse
        odd = odd * inverse
        # Round half away from zero (the conversion truncates).
        even = tl.where(even >= 0, even + 0.5, even - 0.5)
        odd = tl.where(odd >= 0, odd + 0.5, odd - 0.5)
        tl.store(target, even.to(tl.int8), valid)
        tl.store(target + 1, odd.to(tl.int8), valid)
        tl.store(target_scale, scale, rows < T)
        source += x_head_stride
        target += T * (2 * HALF)
        target_scale += T


def rotate_quantize(tensor, rotary_emb):
    """tensor [B,T,H,D] rotated and quantized: (INT8 [B,H,T,D], FP32 scales [B,H,T])."""
    cosines, sines = (table.contiguous() for table in rotary_emb)
    batch, tokens, heads, dim = tensor.shape
    if (
        batch != 1
        or not tensor.is_cuda
        or tensor.dtype not in (torch.bfloat16, torch.float16)
        or tensor.stride(-1) != 1
        or dim & (dim - 1)
        or cosines.dtype != torch.float32
        or tuple(cosines.shape) != (1, tokens, 1, dim)
        or cosines.shape != sines.shape
    ):
        raise ValueError("INT8 Wan attention: unexpected queries, keys or rotary tables.")
    output = torch.empty((batch, heads, tokens, dim), dtype=torch.int8, device=tensor.device)
    block_tokens = 16
    scales = torch.empty((batch, heads, tokens), dtype=torch.float32, device=tensor.device)
    with torch.cuda.device(tensor.device):
        _rotate_quantize[(triton.cdiv(tokens, block_tokens), batch)](
            tensor, cosines, sines, output, scales, tokens, heads,
            tensor.stride(0), tensor.stride(1), tensor.stride(2), dim,
            dim // 2, block_tokens, num_warps=4,
        )
    return output, scales
