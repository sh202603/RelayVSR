<h1 align="center">RelayVSR</h1>

<h3 align="center">Large-Small Model Collaboration for Efficient Real-World Video Super-Resolution</h3>

<p align="center">
  Xijun Wang · Xin Li · Zirui Lang · Suhang Yao · Haoran Li · Zhibo Chen
</p>

<p align="center">
  <a href="https://kopperx.github.io/RelayVSR/">Project Page</a> ·
  <a href="https://arxiv.org/abs/2609.37850">Paper</a> ·
  <a href="https://huggingface.co/kopper/RelayVSR">Model Weights</a>
</p>

RelayVSR performs collaborative streaming 4× video super-resolution with sparse
Wan references and a compact conditional decoder. This repository contains
inference code and the [project website source](docs/).

## About this fork

This is a fork of [kopperx/RelayVSR](https://github.com/kopperx/RelayVSR) that
runs on Windows and fits 4K output into 16 GB of VRAM. With the default options
the frames are identical to upstream.

- **Windows 11 support**: the same setup and commands as on Linux.
- **960×540 → 3840×2160 on a 16 GB GPU**: the Wan K/V cache can live in host
  memory, which upstream keeps on the GPU (about 25 GB in total at this size).
  See [Memory](#memory).
- **Optional FP8 weights and int8 cache**: FP8 weights make the keyframes
  faster and both use less memory, with a slightly different output.
- **Optional INT8 inference**: `--fast` runs both models in INT8 with shared
  attention windows, about 3 times as fast before encoding, with a slightly
  different output. See [Speed](#speed).
- **Optional weight streaming**: `--wan-offload` keeps the Wan weights in host
  memory, which brings the peak VRAM at 4K output from about 11.3 GiB to
  3.7 GiB. The output is unchanged.
- **2× checkpoints**: the 2× model of the LightX2V team runs with the same
  command. See [2× upscaling](#2-upscaling).
- **Audio pass-through**: the input audio is copied without re-encoding.
- **Resume**: an interrupted run continues from the last finished part. See
  [Long videos](#long-videos).
- **Multi-threaded encoding** with `--encode-threads`, and per-stage timings
  and peak VRAM printed after every run.
- **Optional GPU encoding**: `--video-codec h264_nvenc` or `hevc_nvenc` takes
  the encoder out of the way of the models.
- **Non-blocking I/O**: the input is decoded ahead on its own thread, and the
  models do not wait for a frame to reach or leave the GPU. The output is
  unchanged.

On an RTX 5080, 960×540 → 4K runs at about 11.4 fps with
`--fast --window-size 32 --encode-threads 0`, including decoding and encoding.

![RelayVSR overview from the paper](assets/intro-figure.png)

## Demo

The input starts on the left and the 4× output on the right. The divider moves
from right to left until the output fills the frame.
The watermark strip is cropped from both views. The output area is not resized;
the MP4 is 3544×1832 at 24 fps with all 265 frames.

https://github.com/user-attachments/assets/937a6084-3a59-4ccb-9a9c-6f0462693186

[Download the MP4](assets/demo/relayvsr-comparison.mp4)

## Setup

Linux or Windows 11, an NVIDIA GPU, Git and [uv](https://docs.astral.sh/uv/).
uv installs Python (3.11–3.13) itself when it is missing.

### 1. Clone this fork

```bash
git clone https://github.com/sh202603/RelayVSR
cd RelayVSR
```

The default branch, `windows-support`, is the one with this fork's changes.

### 2. Install

```bash
uv sync --locked --extra cu128
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
```

This creates `.venv` with PyTorch for CUDA 12.8 and installs the `relayvsr`
command into it. On Windows the Triton kernels come from `triton-windows`,
which is installed automatically.

### 3. Download the checkpoints

Each factor has its own pair of checkpoints. Download the pair you need, or
both, into `weights/` in the repository root:

```bash
# 4×, the original model (about 10.2 GB)
uvx hf download kopper/RelayVSR wan.safetensors flash.safetensors --local-dir weights

# 2×, trained from the 4× model by the LightX2V team (about 10.3 GB)
uvx hf download lightx2v/RelayVSR_X2 wan_x2.safetensors flash_x2.safetensors --local-dir weights
```

| Factor | Files in `weights/` | Source |
|---|---|---|
| 4× | `wan.safetensors`, `flash.safetensors` | [kopper/RelayVSR](https://huggingface.co/kopper/RelayVSR) |
| 2× | `wan_x2.safetensors`, `flash_x2.safetensors` | [lightx2v/RelayVSR_X2](https://huggingface.co/lightx2v/RelayVSR_X2) |

## Inference

Without checkpoint options the 4× pair is used, and the bundled
`assets/demo/input.mp4` when `--input` is omitted:

```bash
relayvsr --output output_x4.mp4
```

The `relayvsr` command works from any directory while the environment is
active. `python inference.py` in the repository root is equivalent.

Pass `--input path/to/video.mp4` to process another video, or provide an
ordered image directory together with `--fps`.

The default Flash checkpoint is **S, step 60000, EMA**, trained with a two-frame
video attention window (current frame and one predecessor) and current-relative
temporal RoPE. Override either path with `--wan-checkpoint` or `--flash-checkpoint`.

- `--window-size 16`: generate reference endpoints every 15 frames. Increase
  this value to let the small model process more intermediate frames.
- `--fps 24`: override the input FPS; required for image directories.
- `--max-frames 100`: process at most 100 frames.
- `--dtype bf16`: inference precision; `fp16` and `fp32` are also supported.
- `--encode-threads 0`: x264 threads; 0 lets the encoder choose. The default
  of 1 is the slowest but matches upstream; at 4K output, more threads make
  the run 1.5 to 2 times as fast. The encoded bitstream depends on the thread
  count.
- `--video-codec h264_nvenc`: encode on the GPU instead of with x264. With
  `--fast`, a 4K output ran 1.5 times as fast as with `--encode-threads 0`,
  and a 2496×1440 one 1.2 times. `hevc_nvenc` makes smaller files and is the
  one for outputs wider than 4096 pixels. Both are constant quality, set to
  match x264 in PSNR, and take about 0.6 GiB of VRAM at 4K. They need an
  NVIDIA GPU with NVENC.
- `--color-matrix bt709`: write BT.709 video. By default the pixel values are
  upstream's, which use the BT.601 matrix, and the output now says so in its
  colour tags (upstream leaves them out, and players then take HD video for
  BT.709 and shift the colours). Players that ignore the tags need this
  option; it changes the encoded pixels.
- `--overwrite`: replace an existing output.
- `--no-audio`: do not copy the input audio.

Video FPS is preserved. Output resolution is exactly 4× the input (2× with the
2× checkpoints). The input
audio is copied without re-encoding. Each model loads its own safetensors directly, without runtime adapter
merging. Both files contain their model configuration; the Wan file also contains
the prompt embeddings.

### 2× upscaling

The 2× model is a separate pair of checkpoints, not an option of the 4× ones.
Pass the pair downloaded in [Setup](#3-download-the-checkpoints):

```bash
relayvsr --wan-checkpoint weights/wan_x2.safetensors \
    --flash-checkpoint weights/flash_x2.safetensors --output output_x2.mp4
```

The factor is read from the checkpoints, so there is no option for it; the run
prints it when it starts. The two files must be of the same factor. Every other
option works as with the 4× model. Memory follows the output size: 1920×1080 →
3840×2160 at 2× needs what 960×540 → 3840×2160 needs at 4×.

## Speed

`--fast` turns on all of the following. Each one changes the output slightly, so
they are off by default, and they can be combined freely except where noted.
They need a CUDA device and `--dtype bf16`.

- `--wan-weights int8`, `--flash-weights int8`: INT8 linear layers. The Wan
  weights take about half the VRAM, as with `fp8`.
- `--wan-attention int8`, `--flash-attention int8`: INT8 queries and keys in the
  spatial attention.
- `--wan-attention-range tile`, `--flash-attention-range tile`: nearby tokens
  share one attention window instead of having one each. The first needs
  `--wan-attention int8`, the second both Flash INT8 options.
- `--flash-overlap reuse`: the last frame of a window is also the first of the
  next; do not decode it twice.

Model speed on an RTX 5080 from a 720×480 input, `--window-size 16`, without video
decoding and encoding and after the kernels are compiled:

| Options | 2× (1440×960) | 4× (2880×1920) |
|---|---|---|
| default | 32 fps | 9.0 fps |
| INT8 weights and attention | 53 fps | 16 fps |
| `--fast` | 85 fps | 27 fps |

Against the ground truth of one 450-frame test clip (720×480 output), `--fast`
scored 31.96 dB PSNR and 80.2 VMAF at 2× (default: 31.96 and 79.7), and 33.23 dB
and 77.2 at 4× (default: 33.38 and 78.0).

The first run compiles the kernels, which takes several seconds. The options work
with `--kv-cache`, `--wan-offload` and `--resume`.

## Memory

A 16 GB GPU can produce 3840×2160 from 960×540. The run prints per-stage
timings and peak VRAM when it ends.

- `--kv-cache auto|gpu|cpu`: where the Wan K/V cache lives. `cpu` keeps it in
  host memory (about 12 GB of RAM at 4K output) and moves one layer at a time to
  the GPU. The output is identical; each keyframe takes longer. `auto`, the
  default, uses the GPU only when the cache fits.
- `--wan-offload`: keep the Wan block weights in host memory and copy each
  block to the GPU just before it is used. The output is identical and the
  speed about the same. It page-locks about 8 GiB of RAM (4 GiB with
  `--wan-weights fp8`) and needs a CUDA device. With the cache in host memory,
  peak VRAM at 4K output goes from 11.3 to 3.7 GiB (from 7.3 to 3.5 GiB with
  FP8). The freed VRAM can make `auto` place the K/V cache on the GPU; pass
  `--kv-cache cpu` to keep VRAM low. If the RAM cannot be locked, a warning is
  printed and each keyframe takes about half a second longer (a quarter of a
  second with FP8).
- `--kv-cache-dtype int8`: store the cache as int8, halving it.
- `--wan-weights fp8`: run the Wan block linears in FP8, roughly halving the
  weights on the GPU and speeding up each keyframe. Needs an RTX 40 series or
  newer GPU and `--dtype bf16`; otherwise it falls back to bf16 with a warning.

The last two change the output slightly, so they are off by default. `--fast`
(see [Speed](#speed)) replaces `--wan-weights fp8` and needs about as much VRAM:
7.2 GiB at 4K output, or 3.4 GiB with `--kv-cache cpu --wan-offload`. Without the
INT8 options, `--wan-weights fp8` is the fastest on a 16 GB GPU at 4K output; adding
`--kv-cache gpu --kv-cache-dtype int8` uses 5 GiB more VRAM for about the same
speed. `--wan-weights fp8 --kv-cache cpu --wan-offload` uses the least VRAM.
The FP8 and INT8 weights are converted block by block while loading, so
loading takes about 5 GiB of VRAM rather than the 9.6 GiB of the whole BF16
model.

## Long videos

`--resume` writes the video as parts into `<output>.parts/` and saves the model
state after each part. If the run is interrupted, repeat the same command: the
finished parts are reused and the result has the same frames as an
uninterrupted `--resume` run. `--resume-interval 600` sets the approximate part
length in frames. Each saved state is as large as the Wan K/V cache (about
12 GB at 4K output, half with `--kv-cache-dtype int8`); only the latest is kept.
Changing the input, the checkpoints or an option that affects the pixels
discards the saved parts.

## Citation

```bibtex
@misc{wang2026relayvsr,
  title={RelayVSR: Large-Small Model Collaboration for Efficient Real-World Video Super-Resolution},
  author={Xijun Wang and Xin Li and Zirui Lang and Suhang Yao and Haoran Li and Zhibo Chen},
  year={2026},
  eprint={2609.37850},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2609.37850}
}
```

## License

Apache-2.0. The Wan implementation retains its upstream copyright notice.
Acknowledgments: [Diffusers](https://github.com/huggingface/diffusers),
[Wan](https://github.com/Wan-Video/Wan2.2),
[FlashVSR](https://github.com/OpenImagingLab/FlashVSR) and
[flashvsr-sm89-ops](https://github.com/aireet/flashvsr-sm89-ops) (FP8 kernels),
[qlmq/RelayVSR](https://github.com/qlmq/RelayVSR) (INT8 kernels, tile attention, CUDA graph
replay and history reuse).
