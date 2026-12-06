"""Load separate Wan and Flash safetensors checkpoints."""

import json
import struct

import torch
from accelerate import init_empty_weights
from safetensors import safe_open
from safetensors.torch import load_file

from .host_memory import locked_empty
from .models.flash.model import FlashVSRConditionNet
from .models.wan.transformer import WanTransformer3DModel

# Metadata ``format`` of each checkpoint to its upscaling factor. The 2x pair is
# lightx2v/RelayVSR_X2; both files of a pair must have the same factor.
WAN_FORMATS = {"refvsr-wan-v1": 4, "relayvsr-wan-x2-v1": 2}
FLASH_FORMATS = {"refvsr-flash-v1": 4, "relayvsr-flash-x2-v1": 2}
_DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}


class WanBlockReader:
    """The Wan blocks of a checkpoint, read one block at a time with plain file reads.

    ``load_file`` maps the whole file, and every page a block has touched stays in the
    process until the last tensor of the file is gone. Reading through one reused buffer
    keeps a single tensor of the blocks in process memory; the OS may still cache the
    file, but that cache is not the process's and is reclaimed under pressure.
    """

    def __init__(self, path):
        self.path = str(path)
        with open(self.path, "rb") as file:
            (size,) = struct.unpack("<Q", file.read(8))
            header = json.loads(file.read(size))
        header.pop("__metadata__", None)
        self.blocks: dict[int, list] = {}
        for name, entry in header.items():
            if not name.startswith("blocks."):
                continue
            _, index, rest = name.split(".", 2)
            if entry["dtype"] not in _DTYPES:
                raise ValueError(f"Unsupported dtype {entry['dtype']} in {name}.")
            first, last = (8 + size + offset for offset in entry["data_offsets"])
            self.blocks.setdefault(int(index), []).append(
                (rest, _DTYPES[entry["dtype"]], tuple(entry["shape"]), first, last)
            )
        self.keys = {f"blocks.{i}.{rest}" for i, items in self.blocks.items() for rest, *_ in items}
        self._buffer = None

    def _staging(self, size):
        if self._buffer is None or self._buffer.numel() < size:
            try:
                self._buffer = locked_empty((size,), torch.uint8)
            except (RuntimeError, OSError):
                self._buffer = torch.empty(size, dtype=torch.uint8)
        return self._buffer

    def read(self, index, device, dtype) -> dict[str, torch.Tensor]:
        """Block ``index`` as tensors on ``device`` in ``dtype``, keyed as in the block."""
        items = self.blocks[index]
        staging = self._staging(max(last - first for *_, first, last in items))
        view = memoryview(staging.numpy())
        tensors = {}
        with open(self.path, "rb", buffering=0) as file:
            for name, stored, shape, first, last in items:
                file.seek(first)
                if file.readinto(view[: last - first]) != last - first:
                    raise ValueError(f"Truncated checkpoint: {self.path}")
                # One allocation per tensor, as when the whole model is moved to the GPU,
                # so that kernels see the same alignment.
                tensor = torch.empty(shape, dtype=stored, device=device)
                tensor.reshape(-1).view(torch.uint8).copy_(staging[: last - first])
                tensors[name] = tensor.to(dtype)
        return tensors

    def close(self):
        self._buffer = None


@torch.no_grad()
def load_checkpoints(
    wan_path, flash_path, *, device="cuda", dtype=torch.bfloat16, wan_blocks_on_host=False
):
    """Wan includes its prompt; both files include their architecture metadata.

    The factor (4x or 2x) follows from the files; ``flash.upscale_factor`` holds it.
    With ``wan_blocks_on_host`` only the rest of Wan is loaded, to ``device``; the blocks
    stay empty and ``wan.block_reader`` reads them from the file one at a time.
    """
    with safe_open(str(wan_path), framework="pt", device="cpu") as handle:
        metadata = handle.metadata() or {}
        wan_scale = WAN_FORMATS.get(metadata.get("format"))
        if wan_scale is None:
            raise ValueError("Expected a RelayVSR Wan safetensors checkpoint.")
        wan_config = json.loads(metadata["config"])
        # The 2x checkpoint repeats its factor in the config; the model does not take it.
        if wan_config.pop("upscale_factor", wan_scale) != wan_scale:
            raise ValueError("Wan checkpoint format and upscale_factor disagree.")
        prompt_shape = handle.get_slice("prompt_embeds").get_shape()
        if (
            len(prompt_shape) != 3
            or prompt_shape[0] != 1
            or prompt_shape[1] < 1
            or prompt_shape[2] != wan_config["text_dim"]
        ):
            raise ValueError("Checkpoint prompt shape does not match the Wan model.")
    with safe_open(str(flash_path), framework="pt", device="cpu") as handle:
        metadata = handle.metadata() or {}
        flash_scale = FLASH_FORMATS.get(metadata.get("format"))
        if flash_scale is None:
            raise ValueError("Expected a RelayVSR Flash safetensors checkpoint.")
        flash_config = json.loads(metadata["config"])
    if (
        flash_config.get("condition_mode") != "endpoints"
        or flash_config.get("temporal_rope_policy") != "current_relative"
    ):
        raise ValueError("Flash checkpoint must use endpoints and current_relative RoPE.")
    if flash_config.setdefault("upscale_factor", flash_scale) != flash_scale:
        raise ValueError("Flash checkpoint format and upscale_factor disagree.")
    if wan_scale != flash_scale:
        raise ValueError(
            f"The checkpoints are for different factors: {wan_path} is {wan_scale}x, "
            f"{flash_path} is {flash_scale}x."
        )
    variant = flash_config.pop("variant", "S")
    with init_empty_weights():
        wan = WanTransformer3DModel.from_config(wan_config)
        wan.lq_proj = wan.build_lq_proj(wan_scale)
        wan.register_buffer("prompt_embeds", torch.empty(prompt_shape))
        flash = FlashVSRConditionNet.from_variant(variant, **flash_config)
    if wan_blocks_on_host:
        # The blocks stay empty here; WanBlockReader fills them one at a time later.
        reader = WanBlockReader(wan_path)
        with safe_open(str(wan_path), framework="pt", device="cpu") as handle:
            rest = {k: handle.get_tensor(k) for k in handle.keys() if not k.startswith("blocks.")}
        if set(rest) | reader.keys != set(wan.state_dict()):
            raise ValueError("Wan checkpoint tensors do not match the model.")
        wan.load_state_dict(rest, strict=False, assign=True)
        wan.block_reader = reader
    else:
        wan.load_state_dict(load_file(str(wan_path), device="cpu"), strict=True, assign=True)
    flash.load_state_dict(load_file(str(flash_path), device="cpu"), strict=True, assign=True)
    if wan_blocks_on_host:
        wan = wan.to(dtype=dtype).eval().requires_grad_(False)
        for child in wan.children():
            if child is not wan.blocks:
                child.to(device)
        for parameter in wan.parameters(recurse=False):
            parameter.data = parameter.data.to(device)
        # Replace buffers rather than their .data: a buffer may be a view whose base, a
        # tensor of the mapped checkpoint, would keep the whole file resident.
        for name, buffer in wan.named_buffers(recurse=False):
            wan.register_buffer(name, buffer.to(device))
    else:
        wan = wan.to(device=device, dtype=dtype).eval().requires_grad_(False)
    flash = flash.to(device=device, dtype=dtype).eval().requires_grad_(False)
    return wan, flash
