# Adapted from https://github.com/qlmq/RelayVSR (Apache-2.0); the block conversion is this fork's.
"""INT8 linear layers (``--wan-weights int8``, ``--flash-weights int8``).

Weights are quantized once per output channel and activations per token
(row), both symmetric to [-127, 127]; the matrix product accumulates in
INT32, which GeForce Ada GPUs run at twice the rate of BF16 with an FP32
accumulator. One Triton kernel quantizes the activations (optionally after
an RMSNorm or a modulated LayerNorm), another multiplies and applies the two scales
and the bias (and GELU, or a residual to add) before writing BF16, so no INT32
product reaches memory.

Between two layers of Flash the activations need not go through memory in BF16:
Int8SwiGLU applies SwiGLU and quantizes in the product's own program, which sees
128 hidden columns at a time, so each token gets a scale per 128 columns (Chunked).
The next product then converts its INT32 sum to FP32 after every such group. (Wan's
feed-forward is 14,336 wide: there those conversions cost more than they save.)

``convert_block_int8`` replaces the linears of a Wan block that run for every keyframe;
self-attention's Q, K and V are fused, so their input is quantized once. Flash
(models.flash.model) builds its own from Int8Linear and quantize.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
import triton
import triton.language as tl

# Block sizes of the product (BM, BN, BK, warps, stages), the fastest on an
# RTX 4070 Ti Super: for Wan's shapes at 1080p and 4K (2,040 and 8,160 rows,
# K 3,072 or 14,336) as fast as cuBLAS's INT8 product (torch._int_mm) without
# its INT32 output, and for Flash's (8,160 and 32,640 rows, K 512 or 1,408).
_LARGE = (256, 128, 128, 8, 3)
_SMALL = (128, 128, 64, 4, 4)  # K up to 512
_SWIGLU = (128, 256, 64, 8, 3)  # 256 gate and up columns -> 128 hidden ones
_CHUNKED = {128: (128, 64, 128, 4, 3), 64: (128, 128, 64, 4, 3)}  # by columns per scale
_GROUP = 8


def _config(depth):
    return _SMALL if depth <= 512 else _LARGE


@triton.jit(do_not_specialize=["M"])
def _quantize(
    X, Q, S, NORM, ADD, M, K, x_row_stride, x_head_stride, eps,
    HEAD_DIM: tl.constexpr, HAS_NORM: tl.constexpr, LAYER_NORM: tl.constexpr,
    ROWS: tl.constexpr, BK: tl.constexpr,
):
    """Q[m] = round(x[m] / s[m]), s[m] = max|x[m]| / 127, ROWS rows at a time.

    Column c of row m is read at m * x_row_stride + (c // HEAD_DIM) *
    x_head_stride + c % HEAD_DIM (heads of an attention output in place).
    HAS_NORM: x = RMSNorm(x) * NORM.
    LAYER_NORM: x = LayerNorm(x) * NORM + ADD.
    """
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    columns = tl.arange(0, BK)
    row_valid = rows < M
    mask = row_valid[:, None] & (columns < K)[None, :]
    row_offsets = rows.to(tl.int64)[:, None] * x_row_stride
    offsets = (columns // HEAD_DIM) * x_head_stride + columns % HEAD_DIM
    x = tl.load(X + row_offsets + offsets[None, :], mask=mask, other=0.0).to(tl.float32)
    if HAS_NORM:
        rms = tl.rsqrt(tl.sum(x * x, axis=1) / K + eps)
        weight = tl.load(NORM + columns, mask=columns < K, other=0.0).to(tl.float32)
        x = x * rms[:, None] * weight[None, :]
    if LAYER_NORM:
        x = tl.where(mask, x - (tl.sum(x, axis=1) / K)[:, None], 0.0)
        inverse = tl.rsqrt(tl.sum(x * x, axis=1) / K + eps)
        factor = tl.load(NORM + columns, mask=columns < K, other=0.0)
        add = tl.load(ADD + columns, mask=columns < K, other=0.0)
        x = x * inverse[:, None] * factor[None, :] + add[None, :]
    scale = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-12) / 127.0
    y = x * (1.0 / scale)[:, None]
    y = tl.where(y >= 0, tl.floor(y + 0.5), tl.ceil(y - 0.5))  # half away from zero
    output = Q + rows.to(tl.int64)[:, None] * K + columns[None, :]
    tl.store(output, y.to(tl.int8), mask=mask)
    tl.store(S + rows, scale, mask=row_valid)


@triton.jit(do_not_specialize=["M", "scale_row_stride", "scale_chunk_stride"])
def _matmul(
    A, B, C, A_SCALE, B_SCALE, C_SCALE, BIAS, RESIDUAL, M, N, K,
    a_row_stride, a_chunk_stride, scale_row_stride, scale_chunk_stride,
    HAS_BIAS: tl.constexpr, GELU: tl.constexpr, HAS_RESIDUAL: tl.constexpr,
    CHUNKED: tl.constexpr, SWIGLU: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP: tl.constexpr,
):
    """C[M, N] = (A[M, K] @ B[N, K]^T) * a_scale[:, None] * b_scale + bias,
    then GELU, or + RESIDUAL[M, N].
    CHUNKED: A has a scale per row and BK columns.
    SWIGLU: B's rows alternate between gate and up; C is INT8 [M, N / 2] with a scale
    per row and BN / 2 columns."""
    pid = tl.program_id(0)
    tiles_m = tl.cdiv(M, BM)
    tiles_n = tl.cdiv(N, BN)
    per_group = GROUP * tiles_n
    first_m = (pid // per_group) * GROUP
    group_m = min(tiles_m - first_m, GROUP)
    tile_m = first_m + (pid % per_group) % group_m
    tile_n = (pid % per_group) // group_m
    rows = tile_m * BM + tl.arange(0, BM)
    columns = tile_n * BN + tl.arange(0, BN)
    depth = tl.arange(0, BK)
    row_valid = rows < M
    safe_rows = tl.where(row_valid, rows, 0).to(tl.int64)
    a_pointer = A + safe_rows[:, None] * a_row_stride + depth[None, :]
    # B's rows are read along K (contiguous) and transposed: 15% faster than
    # reading [BK, BN] tiles directly.
    b_pointer = B + columns.to(tl.int64)[:, None] * K + depth[None, :]
    b_scale = tl.load(B_SCALE + columns)
    if CHUNKED:
        y = tl.zeros([BM, BN], dtype=tl.float32)
        scale_pointer = A_SCALE + safe_rows * scale_row_stride
        for _ in range(0, K, BK):
            part = tl.dot(tl.load(a_pointer), tl.trans(tl.load(b_pointer)), out_dtype=tl.int32)
            y += part.to(tl.float32) * tl.load(scale_pointer)[:, None]
            a_pointer += a_chunk_stride
            b_pointer += BK
            scale_pointer += scale_chunk_stride
        y = y * b_scale[None, :]
    else:
        accumulator = tl.zeros([BM, BN], dtype=tl.int32)
        for _ in range(0, K, BK):
            # Triton 3.6 does not take the type of the result from the accumulator.
            accumulator = tl.dot(
                tl.load(a_pointer), tl.trans(tl.load(b_pointer)), accumulator, out_dtype=tl.int32
            )
            a_pointer += BK
            b_pointer += BK
        a_scale = tl.load(A_SCALE + rows, mask=row_valid, other=0.0)
        y = accumulator.to(tl.float32) * a_scale[:, None] * b_scale[None, :]
    if HAS_BIAS:
        y += tl.load(BIAS + columns).to(tl.float32)[None, :]
    if GELU:  # tanh approximation, as diffusers' GELU(approximate="tanh")
        inner = 0.7978845608028654 * (y + 0.044715 * y * y * y)
        y = 0.5 * y * (1.0 + tl.extra.cuda.libdevice.tanh(inner))
    if SWIGLU:
        HIDDEN: tl.constexpr = BN // 2
        gate, up = tl.split(tl.reshape(y, (BM, HIDDEN, 2)))
        y = gate * tl.sigmoid(gate) * up
        scale = tl.maximum(tl.max(tl.abs(y), axis=1), 1e-12) / 127.0
        y = y * (1.0 / scale)[:, None]
        y = tl.where(y >= 0, y + 0.5, y - 0.5)  # half away from zero
        offsets = rows.to(tl.int64)[:, None] * (N // 2) + tile_n * HIDDEN
        offsets = offsets + tl.arange(0, HIDDEN)[None, :]
        tl.store(C + offsets, y.to(tl.int8), mask=row_valid[:, None])
        tl.store(C_SCALE + rows * tiles_n + tile_n, scale, mask=row_valid)
    else:
        offsets = rows.to(tl.int64)[:, None] * N + columns[None, :]
        if HAS_RESIDUAL:
            y += tl.load(RESIDUAL + offsets, mask=row_valid[:, None], other=0.0).to(tl.float32)
        tl.store(C + offsets, y.to(C.dtype.element_ty), mask=row_valid[:, None])


class Quantized(NamedTuple):
    """An already quantized input that Int8Linear takes in place of a tensor."""

    values: torch.Tensor
    scales: torch.Tensor
    shape: torch.Size  # of the tensor it stands for
    dtype: torch.dtype


class Chunked(NamedTuple):
    """INT8 rows with one FP32 scale per row and ``columns`` columns, for
    Int8Linear.multiply. The strides are in elements, from one row to the next and from
    one group of columns to the next."""

    values: torch.Tensor
    scales: torch.Tensor
    rows: int
    columns: int
    row_stride: int
    chunk_stride: int
    scale_row_stride: int
    scale_chunk_stride: int

    @classmethod
    def heads(cls, values, scales):
        """An attention output [1, H, T, D] with scales [1, H, T], as rows of H * D."""
        _, _, tokens, dim = values.shape
        return cls(values, scales, tokens, dim, dim, tokens * dim, 1, tokens)


def quantize_layer_norm(tensor, eps, factor, add):
    """quantize(LayerNorm(tensor) * factor + add) for [1, T, K] and FP32 [K]."""
    values, scales = quantize(tensor, layer_norm=(eps, factor, add))
    return Quantized(values, scales, tensor.shape, tensor.dtype)


def quantize(tensor, *, norm=None, layer_norm=None):
    """(INT8 [rows, K], FP32 scales [rows]) of a CUDA tensor.

    tensor: [..., K] with a contiguous last dimension; or an attention
    output [B, H, T, D] (B = 1), read in place as rows [T, H * D].
    norm: an nn.RMSNorm over K applied first; layer_norm: (eps, factor, add)
    of a LayerNorm over K, with contiguous FP32 factor and add [K].
    """
    if tensor.dim() == 4:  # [1, H, T, D]
        if tensor.shape[0] != 1 or tensor.stride(3) != 1:
            raise ValueError("Expected an attention output [1, H, T, D].")
        _, heads, count, head_dim = tensor.shape
        depth, row_stride, head_stride = heads * head_dim, tensor.stride(2), tensor.stride(1)
        rows = tensor
    else:
        rows = tensor.reshape(-1, tensor.shape[-1])
        if rows.stride(-1) != 1:
            rows = rows.contiguous()
        count, depth = rows.shape
        head_dim, row_stride, head_stride = depth, rows.stride(0), 0
    quantized = torch.empty((count, depth), device=rows.device, dtype=torch.int8)
    scales = torch.empty((count,), device=rows.device, dtype=torch.float32)
    if count:
        width = triton.next_power_of_2(depth)
        per_program = max(1, 8192 // width)
        eps, factor, add = 0.0, scales, scales
        if layer_norm is not None:
            eps, factor, add = layer_norm
        if norm is not None:
            factor = norm.weight
            eps = norm.eps if norm.eps is not None else torch.finfo(tensor.dtype).eps
        with torch.cuda.device(rows.device):
            _quantize[(triton.cdiv(count, per_program),)](
                rows, quantized, scales, factor, add,
                count, depth, row_stride, head_stride, eps,
                HEAD_DIM=head_dim, HAS_NORM=norm is not None,
                LAYER_NORM=layer_norm is not None,
                ROWS=per_program, BK=width, num_warps=8 if per_program * width >= 8192 else 4,
            )
    return quantized, scales


class Int8Linear(torch.nn.Module):
    """A CUDA linear layer with an INT8 weight [N, K] (per-row FP32 scales)
    and INT8 activations; ``gelu`` applies GELU (tanh) to the output."""

    def __init__(self, weight, bias=None, gelu=False):
        super().__init__()
        out_features, in_features = weight.shape
        if not weight.is_cuda:
            raise ValueError("INT8 linear layers need a CUDA device.")
        block_m, block_n, block_k, *_ = _config(in_features)
        if in_features % block_k or out_features % block_n:
            raise ValueError(f"Unsupported INT8 linear shape {tuple(weight.shape)}.")
        quantized, scales = quantize(weight)
        self.register_buffer("weight", quantized)
        self.register_buffer("weight_scale", scales)
        self.register_buffer("bias", None if bias is None else bias.detach().clone())
        self.in_features, self.out_features, self.gelu = in_features, out_features, gelu

    def forward(self, hidden_states):
        if isinstance(hidden_states, Quantized):
            quantized, scales = hidden_states.values, hidden_states.scales
        else:
            quantized, scales = quantize(hidden_states)
        output = self.multiply(quantized, scales, dtype=hidden_states.dtype)
        return output.view(*hidden_states.shape[:-1], self.out_features)

    def multiply(self, quantized, scales=None, *, dtype=torch.bfloat16, residual=None):
        """[rows, N] from quantize()'s output, or from a Chunked (``scales`` None); plus
        ``residual`` ([..., N], contiguous) if given."""
        config = _config(self.in_features)
        chunked = isinstance(quantized, Chunked)
        if chunked:
            quantized, scales, rows, columns, *strides = quantized
            config = _CHUNKED[columns]
            if self.in_features % columns or self.out_features % config[1]:
                raise ValueError("The input's groups of columns do not fit this layer.")
        else:
            rows, strides = quantized.shape[0], (self.in_features, 0, 0, 0)
        output = torch.empty((rows, self.out_features), device=quantized.device, dtype=dtype)
        if residual is not None and (
            residual.numel() != output.numel() or not residual.is_contiguous()
        ):
            raise ValueError("The residual must be contiguous and match the output.")
        if rows:
            block_m, block_n, block_k, warps, stages = config
            grid = (triton.cdiv(rows, block_m) * (self.out_features // block_n),)
            with torch.cuda.device(quantized.device):
                _matmul[grid](
                    quantized, self.weight, output, scales, self.weight_scale, scales,
                    self.weight_scale if self.bias is None else self.bias,
                    output if residual is None else residual,
                    rows, self.out_features, self.in_features, *strides,
                    HAS_BIAS=self.bias is not None, GELU=self.gelu,
                    HAS_RESIDUAL=residual is not None, CHUNKED=chunked, SWIGLU=False,
                    BM=block_m, BN=block_n, BK=block_k, GROUP=_GROUP,
                    num_warps=warps, num_stages=stages,
                )
        return output

    def extra_repr(self):
        gelu = ", gelu" if self.gelu else ""
        return f"in_features={self.in_features}, out_features={self.out_features}, int8{gelu}"


class Int8SwiGLU(torch.nn.Module):
    """SwiGLU's gate and up projections in INT8 (``layer``: an nn.Linear without bias to
    [gate, up]), with silu(gate) * up quantized for the next layer in the same kernel."""

    def __init__(self, layer):
        super().__init__()
        outputs, self.in_features = layer.weight.shape
        _, block_n, block_k, *_ = _SWIGLU
        if layer.bias is not None or outputs % block_n or self.in_features % block_k:
            raise ValueError(f"Unsupported SwiGLU projection {tuple(layer.weight.shape)}.")
        gate, up = layer.weight.chunk(2)
        weight, scale = quantize(torch.stack((gate, up), dim=1).flatten(0, 1))
        self.register_buffer("weight", weight)
        self.register_buffer("weight_scale", scale)
        self.hidden_features = outputs // 2

    def multiply(self, quantized, scales):
        """The Chunked hidden layer from quantize()'s output."""
        rows, device = quantized.shape[0], quantized.device
        block_m, block_n, block_k, warps, stages = _SWIGLU
        columns = block_n // 2
        chunks = self.hidden_features // columns
        output = torch.empty((rows, self.hidden_features), device=device, dtype=torch.int8)
        output_scales = torch.empty((rows, chunks), device=device, dtype=torch.float32)
        with torch.cuda.device(device):
            _matmul[(triton.cdiv(rows, block_m) * chunks,)](
                quantized, self.weight, output, scales, self.weight_scale, output_scales,
                self.weight_scale, output,
                rows, 2 * self.hidden_features, self.in_features, self.in_features, 0, 0, 0,
                HAS_BIAS=False, GELU=False, HAS_RESIDUAL=False, CHUNKED=False, SWIGLU=True,
                BM=block_m, BN=block_n, BK=block_k, GROUP=_GROUP,
                num_warps=warps, num_stages=stages,
            )
        return Chunked(
            output, output_scales, rows, columns, self.hidden_features, columns, chunks, 1
        )


def fused(*layers, gelu=False):
    """One Int8Linear computing nn.Linear ``layers`` (same input) side by side."""
    weight = torch.cat([layer.weight for layer in layers])
    bias = None
    if layers[0].bias is not None:
        bias = torch.cat([layer.bias for layer in layers])
    return Int8Linear(weight, bias, gelu=gelu)


@torch.no_grad()
def convert_block_int8(block) -> None:
    """Replace the per-keyframe linears of one Wan block on the GPU in place.

    The cross-attention K/V projections are skipped: they only build the static text
    cache, which is computed before the conversion.
    """
    attention, cross, feed_forward = block.attn1, block.attn2, block.ffn.net
    if feed_forward[0].approximate != "tanh":
        raise ValueError("Expected Wan's tanh-approximated GELU.")
    attention.to_qkv = fused(attention.to_q, attention.to_k, attention.to_v)
    attention.fused_projections = True
    del attention.to_q, attention.to_k, attention.to_v
    attention.to_out[0] = fused(attention.to_out[0])
    cross.to_q = fused(cross.to_q)
    cross.to_out[0] = fused(cross.to_out[0])
    feed_forward[0] = fused(feed_forward[0].proj, gelu=True)
    feed_forward[2] = fused(feed_forward[2])
    block.int8_linear = True


def convert_wan_int8(wan) -> None:
    """Convert every block of a loaded CUDA model; call it after the last cast."""
    for block in wan.blocks:
        convert_block_int8(block)
    torch.cuda.empty_cache()
