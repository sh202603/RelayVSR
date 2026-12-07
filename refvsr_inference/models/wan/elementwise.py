"""Element-wise steps of a Wan block around its fp32 layer norms.

The eager forms are the reference. Each takes three or four passes over fp32 temporaries
of the whole token grid; on CUDA a fused kernel computes the same values in one pass.
"""

import warnings

import torch
import triton
import triton.language as tl


def modulate_eager(normed, factor, shift, like):
    return (normed * factor + shift).type_as(like)


def gated_residual_eager(hidden_states, update, gate):
    return (hidden_states.float() + update * gate).type_as(hidden_states)


@triton.jit
def _guarded(product, ZERO):
    # The eager forms round the fp32 product before the addition. The compiler contracts
    # the two into an FMA even with enable_fp_fusion=False, which is off by one ulp for
    # about one element in 1e5. XOR with a zero it cannot see keeps them apart.
    return (product.to(tl.int32, bitcast=True) ^ ZERO).to(tl.float32, bitcast=True)


@triton.jit
def _modulate(
    X,
    FACTOR,
    SHIFT,
    OUT,
    ROWS,
    TOKENS,
    ZERO,
    D: tl.constexpr,
    BR: tl.constexpr,
    BC: tl.constexpr,
):
    row = tl.program_id(0) * BR + tl.arange(0, BR)
    col = tl.program_id(1) * BC + tl.arange(0, BC)
    valid = (row < ROWS)[:, None] & (col < D)[None, :]
    offset = row[:, None] * D + col[None, :]
    vector = (row // TOKENS)[:, None] * D + col[None, :]
    x = tl.load(X + offset, valid, 0.0)
    factor = tl.load(FACTOR + vector, valid, 0.0)
    shift = tl.load(SHIFT + vector, valid, 0.0)
    result = _guarded(x * factor, ZERO) + shift
    tl.store(OUT + offset, result.to(OUT.dtype.element_ty), valid)


@triton.jit
def _gated_residual(
    H,
    U,
    GATE,
    OUT,
    ROWS,
    TOKENS,
    ZERO,
    D: tl.constexpr,
    BR: tl.constexpr,
    BC: tl.constexpr,
):
    row = tl.program_id(0) * BR + tl.arange(0, BR)
    col = tl.program_id(1) * BC + tl.arange(0, BC)
    valid = (row < ROWS)[:, None] & (col < D)[None, :]
    offset = row[:, None] * D + col[None, :]
    vector = (row // TOKENS)[:, None] * D + col[None, :]
    # Half precision converts to fp32 exactly, as the type promotion of the eager form.
    hidden = tl.load(H + offset, valid, 0.0).to(tl.float32)
    update = tl.load(U + offset, valid, 0.0).to(tl.float32)
    gate = tl.load(GATE + vector, valid, 0.0)
    result = hidden + _guarded(update * gate, ZERO)
    tl.store(OUT + offset, result.to(OUT.dtype.element_ty), valid)


def _launch(kernel, tensors, vectors, out):
    batch, tokens, dim = out.shape
    rows = batch * tokens
    block_rows, block_cols = 4, 1024
    with torch.cuda.device(out.device):
        kernel[(triton.cdiv(rows, block_rows), triton.cdiv(dim, block_cols))](
            *tensors,
            *vectors,
            out,
            rows,
            tokens,
            0,
            dim,
            block_rows,
            block_cols,
            enable_fp_fusion=False,
        )
    return out


def _modulate_fused(normed, factor, shift, like):
    out = torch.empty(normed.shape, dtype=like.dtype, device=normed.device)
    return _launch(_modulate, (normed,), (factor, shift), out)


def _gated_residual_fused(hidden_states, update, gate):
    return _launch(
        _gated_residual, (hidden_states, update), (gate,), torch.empty_like(hidden_states)
    )


def _vector(tensor, batch, dim):
    """A per-batch fp32 vector [B,1,D] as contiguous [B,D]; None for anything else."""
    if tensor.dtype != torch.float32 or tuple(tensor.shape) != (batch, 1, dim):
        return None
    return tensor.reshape(batch, dim).contiguous()


_fused_checked: dict[tuple, bool] = {}


def _fused_usable(tensors, dtype, vectors) -> bool:
    """Whether the fused kernels may replace the eager forms for this call."""
    first = tensors[0]
    if not (
        dtype in (torch.bfloat16, torch.float16)
        and all(vector is not None for vector in vectors)
        and first.is_cuda
        and 0 < first.numel() < 2**31
        and all(
            tensor.shape == first.shape
            and tensor.device == first.device
            and tensor.is_contiguous()
            and not tensor.requires_grad
            for tensor in tensors
        )
        and all(vector.device == first.device for vector in vectors)
    ):
        return False
    key = (first.device, dtype, first.shape[-1])
    usable = _fused_checked.get(key)
    if usable is None:
        usable = _fused_checked[key] = _fused_matches_eager(*key)
    return usable


def _fused_matches_eager(device: torch.device, dtype: torch.dtype, dim: int) -> bool:
    """Compare the fused kernels with the eager forms once per device, dtype and width.

    The rounding of a kernel depends on how it is compiled, and the fused pass is only an
    optimization: where it is not bit-identical, the eager forms stay in use.
    """
    generator = torch.Generator().manual_seed(0)
    # Enough elements for a contracted multiply-add to show: about 1e-5 of them differ.
    tokens = max(1, 2**23 // dim)

    def randn(*shape, scale=1.0):
        return torch.randn(*shape, generator=generator).mul_(scale).to(device)

    normed = randn(1, tokens, dim)
    hidden = randn(1, tokens, dim, scale=4).to(dtype)
    update = randn(1, tokens, dim, scale=4).to(dtype)
    factor, shift, gate = 1 + randn(1, 1, dim, scale=0.5), randn(1, 1, dim), randn(1, 1, dim)
    flat = [vector.reshape(1, dim) for vector in (factor, shift, gate)]
    matches = torch.equal(
        _modulate_fused(normed, flat[0], flat[1], hidden),
        modulate_eager(normed, factor, shift, hidden),
    ) and torch.equal(
        _gated_residual_fused(hidden, update, flat[2]),
        gated_residual_eager(hidden, update, gate),
    )
    if not matches:
        warnings.warn(
            "The fused Wan element-wise kernels do not reproduce the eager forms on this "
            "platform; using the eager forms.",
            stacklevel=2,
        )
    return matches


def modulate(normed, factor, shift, like):
    """``(normed * factor + shift).type_as(like)`` for fp32 ``normed`` [B,tokens,D].

    ``factor`` and ``shift`` are fp32 [B,1,D] on the fused path; anything else, such as a
    modulation per token, takes the eager form.
    """
    if normed.ndim == 3 and normed.dtype == torch.float32:
        batch, _, dim = normed.shape
        vectors = (_vector(factor, batch, dim), _vector(shift, batch, dim))
        if _fused_usable((normed,), like.dtype, vectors):
            return _modulate_fused(normed, *vectors, like)
    return modulate_eager(normed, factor, shift, like)


def gated_residual(hidden_states, update, gate):
    """``(hidden_states.float() + update * gate).type_as(hidden_states)`` for [B,tokens,D]."""
    if hidden_states.ndim == 3 and update.dtype == hidden_states.dtype:
        batch, _, dim = hidden_states.shape
        vectors = (_vector(gate, batch, dim),)
        if _fused_usable((hidden_states, update), hidden_states.dtype, vectors):
            return _gated_residual_fused(hidden_states, update, *vectors)
    return gated_residual_eager(hidden_states, update, gate)
