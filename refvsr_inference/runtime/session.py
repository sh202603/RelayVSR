"""Build a ready stream from two checkpoints; shared by the CLI and embedding callers."""

from __future__ import annotations

import torch

from ..checkpoints import load_checkpoints
from ..models.int8_linear import convert_block_int8
from ..models.wan.fp8 import (
    convert_block_fp8,
    convert_wan_fp8,
    fp8_available,
    release_cross_attention_kv,
)
from ..models.wan.offload import WanBlockStreamer, blocks_from_checkpoint
from ..models.wan.sampling import WanVSRPipeline
from .streaming import CollaborativeFrameStream

DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


@torch.no_grad()
def build_stream(
    wan_checkpoint,
    flash_checkpoint,
    *,
    device="cuda",
    dtype="bf16",
    window_size=16,
    seed=42,
    kv_cache="auto",
    kv_cache_dtype="native",
    wan_weights="bf16",
    wan_offload=False,
    wan_attention="native",
    wan_attention_range="full",
    flash_weights="native",
    flash_attention="native",
    flash_attention_range="full",
    flash_overlap="decode",
) -> CollaborativeFrameStream:
    """Load both models and return a stream whose ``frames()`` can be called per video.

    The options mean what the CLI options of the same names mean. ``stream.scale``
    is the factor of the checkpoints (4 or 2) and ``stream.wan_weights`` the
    weights in use: ``bf16`` when FP8 was requested but is unavailable.
    ``wan_offload`` keeps the Wan block weights in host memory and streams them to the
    GPU block by block (``stream.wan.block_streamer``); the output is unchanged.
    """
    if wan_weights not in ("bf16", "fp8", "int8"):
        raise ValueError("wan_weights must be bf16, fp8 or int8.")
    for name, value, choices in (
        ("wan_attention", wan_attention, ("native", "int8")),
        ("wan_attention_range", wan_attention_range, ("full", "tile")),
        ("flash_weights", flash_weights, ("native", "int8")),
        ("flash_attention", flash_attention, ("native", "int8")),
        ("flash_attention_range", flash_attention_range, ("full", "tile")),
        ("flash_overlap", flash_overlap, ("decode", "reuse")),
    ):
        if value not in choices:
            raise ValueError(f"{name} must be {' or '.join(choices)}.")
    if wan_attention_range == "tile" and wan_attention != "int8":
        raise ValueError("--wan-attention-range tile requires --wan-attention int8.")
    if flash_attention_range == "tile" and "native" in (flash_weights, flash_attention):
        raise ValueError(
            "--flash-attention-range tile requires --flash-weights int8 and --flash-attention int8."
        )
    if wan_weights == "fp8" and dtype != "bf16":
        raise ValueError("--wan-weights fp8 requires --dtype bf16.")
    device = torch.device(device)
    if "int8" in (wan_weights, wan_attention, flash_weights, flash_attention) and (
        dtype != "bf16" or device.type != "cuda"
    ):
        raise ValueError("The INT8 weights and attention require a CUDA device and --dtype bf16.")
    if wan_offload and device.type != "cuda":
        raise ValueError("--wan-offload requires a CUDA device.")
    compute_dtype = DTYPES[dtype]
    # FP8 and INT8 blocks are half the size of the BF16 ones they are made from. Converting
    # each block as it is read keeps the whole BF16 model from ever being on the GPU, where
    # it would be the peak of the run.
    block_by_block = wan_offload or (wan_weights != "bf16" and device.type == "cuda")
    wan, flash = load_checkpoints(
        wan_checkpoint,
        flash_checkpoint,
        device=device,
        dtype=compute_dtype,
        defer_wan_blocks=block_by_block,
    )
    sampler = WanVSRPipeline(
        scheduler_config={"num_train_timesteps": 1000, "shift": 5.0},
        sampling={
            "execution_mode": "streaming",
            "num_inference_steps": 1,
            "timesteps": [1000],
            "guidance_scale": 1.0,
            "seed": seed,
            "kv_cache_window_size": wan.temporal_context_frames,
        },
    )
    if block_by_block:
        # One pass over the blocks: each is read from the file, builds its part of the text
        # cache and becomes FP8 or INT8 if asked (still last, with no cast after it). With
        # ``wan_offload`` it is then packed into host memory, so that a single block is ever
        # outside the locked host buffer; without, it stays on the GPU, with a single block
        # there in BF16.
        fp8 = wan_weights == "fp8" and fp8_available(wan)
        streamer = None
        if wan_offload:
            streamer = WanBlockStreamer(
                device, skip=lambda block: (block.attn2.to_k, block.attn2.to_v)
            )

        def finish(block):
            # The text K/V are cached now, so their projections can leave the GPU.
            block.attn2.to_k.to("cpu")
            block.attn2.to_v.to("cpu")
            if fp8:
                convert_block_fp8(block)
            elif wan_weights == "int8":
                convert_block_int8(block)
            if streamer is not None:
                streamer.pack(block)

        reader = wan.block_reader
        with blocks_from_checkpoint(wan.blocks, reader, device, compute_dtype, finish):
            sampler.prepare_streaming(
                model=wan,
                prompt_embeds=wan.prompt_embeds,
                device=device,
                compute_dtype=compute_dtype,
            )
        reader.close()
        del wan.block_reader
        if streamer is not None:
            streamer.start(wan.blocks)
            wan.block_streamer = streamer
        else:
            # What the BF16 blocks took and their conversions did not need again.
            torch.cuda.empty_cache()
        resolved_weights = "bf16" if wan_weights == "fp8" and not fp8 else wan_weights
    else:
        # BF16 weights, or FP8 asked for away from a GPU, which warns and stays BF16.
        sampler.prepare_streaming(
            model=wan, prompt_embeds=wan.prompt_embeds, device=device, compute_dtype=compute_dtype
        )
        # The text K/V are cached now, so their projections can leave the GPU.
        release_cross_attention_kv(wan)
        resolved_weights = wan_weights
        if wan_weights == "fp8" and not convert_wan_fp8(wan):
            resolved_weights = "bf16"
    if wan_attention == "int8":
        wan.use_int8_attention(tiles=wan_attention_range == "tile")
    if flash_weights == "int8":
        flash.use_int8_linear()
    if flash_attention == "int8":
        flash.use_int8_attention()
        if flash_attention_range == "tile":
            flash.use_tile_attention()
        # Last: it records the kernels chosen above.
        flash.use_frame_graph()
    stream = CollaborativeFrameStream(
        wan_model=wan,
        flash_model=flash,
        wan_pipeline=sampler,
        prompt_embeds=wan.prompt_embeds,
        device=device,
        compute_dtype=compute_dtype,
        window_size=window_size,
        seed=seed,
        wan_kv_cache=kv_cache,
        wan_kv_cache_dtype=kv_cache_dtype,
        reuse_history=flash_overlap == "reuse",
    )
    stream.wan_weights = resolved_weights
    return stream


def to_uint8(rgb: torch.Tensor) -> torch.Tensor:
    """An ``OutputFrame.rgb`` ([1,3,H,W] in [-1,1]) as uint8 [H,W,3] on its device."""
    chw = rgb[0]
    # The first operation reads CHW and writes HWC: the same values as converting first
    # and transposing after, without a transposing copy of the whole frame.
    hwc = chw.new_empty((*chw.shape[1:], chw.shape[0]))
    torch.add(chw.permute(1, 2, 0), 1, out=hwc)
    return hwc.mul_(127.5).clamp_(0, 255).to(torch.uint8)
