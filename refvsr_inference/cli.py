"""Command line interface: `relayvsr`, or `python inference.py` from the repository."""

import argparse
import sys
import time
from collections import deque
from pathlib import Path

import torch

from refvsr_inference.media import (
    COLOR_MATRICES,
    VIDEO_CODECS,
    VideoWriter,
    check_encoder,
    encoder_gpu_bytes,
    frame_count,
    has_audio,
    input_fps,
    iter_frames,
    publish_video,
)
from refvsr_inference.runtime.progress import Progress
from refvsr_inference.runtime.resume import SegmentStore, file_fingerprint
from refvsr_inference.runtime.session import build_stream, to_uint8
from refvsr_inference.runtime.streaming import InputFrame

# What --fast stands for. Each option changes the output slightly.
FAST = {
    "wan_weights": "int8",
    "wan_attention": "int8",
    "wan_attention_range": "tile",
    "flash_weights": "int8",
    "flash_attention": "int8",
    "flash_attention_range": "tile",
    "flash_overlap": "reuse",
}
# Input frames decoded ahead of the models on a worker thread.
PREFETCH_FRAMES = 8


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        prog="relayvsr",
        description="RelayVSR video super-resolution: 4x, or 2x with the 2x checkpoints",
    )
    # The repository root: default weights and the demo input live next to the package.
    project_root = Path(__file__).resolve().parents[1]
    parser.add_argument(
        "--input", type=Path, default=project_root / "assets" / "demo" / "input.mp4",
        help="Video or ordered frame directory (default: assets/demo/input.mp4)",
    )
    parser.add_argument("--output", type=Path, required=True, help="Output MP4")
    weights = project_root / "weights"
    parser.add_argument(
        "--wan-checkpoint", type=Path, default=weights / "wan.safetensors",
        help="Wan checkpoint (default: weights/wan.safetensors)",
    )
    parser.add_argument(
        "--flash-checkpoint", type=Path, default=weights / "flash.safetensors",
        help="Flash checkpoint (default: weights/flash.safetensors, S step-60000 EMA)",
    )
    parser.add_argument("--window-size", type=int, default=16, help="Reference interval + 1")
    parser.add_argument("--fps", help="Override FPS; required for frame directories")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument(
        "--kv-cache", choices=["auto", "gpu", "cpu"], default="auto",
        help="Where the Wan K/V cache lives; cpu trades speed for VRAM (default: auto)",
    )
    parser.add_argument(
        "--kv-cache-dtype", choices=["native", "int8"], default="native",
        help="int8 halves the Wan K/V cache but changes the output slightly",
    )
    parser.add_argument(
        "--wan-weights", choices=["bf16", "fp8", "int8"], default="bf16",
        help="fp8 and int8 halve the Wan block weights on the GPU but change the output slightly",
    )
    parser.add_argument(
        "--wan-attention", choices=["native", "int8"], default="native",
        help="int8 speeds up the keyframes but changes the output slightly",
    )
    parser.add_argument(
        "--wan-attention-range", choices=["full", "tile"], default="full",
        help="tile: nearby tokens share one window; faster, needs --wan-attention int8",
    )
    parser.add_argument(
        "--flash-weights", choices=["native", "int8"], default="native",
        help="int8 speeds up every frame but changes the output slightly",
    )
    parser.add_argument(
        "--flash-attention", choices=["native", "int8"], default="native",
        help="int8 speeds up every frame but changes the output slightly",
    )
    parser.add_argument(
        "--flash-attention-range", choices=["full", "tile"], default="full",
        help="tile: nearby tokens share one window; faster, needs both Flash int8 options",
    )
    parser.add_argument(
        "--flash-overlap", choices=["decode", "reuse"], default="decode",
        help="reuse: do not decode the frame two windows share twice; changes the output slightly",
    )
    parser.add_argument(
        "--fast", action="store_true",
        help="All INT8 and tile options above and --flash-overlap reuse",
    )
    parser.add_argument(
        "--wan-offload", action="store_true",
        help="Keep the Wan block weights in host memory and stream them to the GPU",
    )
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu-threads", type=int, default=8)
    parser.add_argument(
        "--encode-threads", type=int, default=1,
        help="x264 threads; 0 lets the encoder choose (default: 1)",
    )
    parser.add_argument(
        "--video-codec", choices=VIDEO_CODECS, default="libx264",
        help="h264_nvenc and hevc_nvenc encode on the GPU, much faster (default: libx264)",
    )
    parser.add_argument(
        "--color-matrix", choices=COLOR_MATRICES, default="bt601",
        help="bt709: write BT.709 video, as players expect of HD, instead of upstream's "
        "BT.601; changes the encoded pixels (default: bt601)",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-audio", action="store_true", help="Do not copy the input audio")
    parser.add_argument(
        "--resume", action="store_true",
        help="Write restartable parts to <output>.parts and continue an interrupted run",
    )
    parser.add_argument(
        "--resume-interval", type=int, default=600,
        help="Approximate frames per restartable part (default: 600)",
    )
    args = parser.parse_args(argv)
    if args.fast:
        for name, value in FAST.items():
            setattr(args, name, value)
    return args


@torch.no_grad()
def run(args):
    if args.window_size < 2 or args.cpu_threads < 1:
        raise ValueError("Require window-size >= 2 and cpu-threads >= 1.")
    if args.resume_interval < 1:
        raise ValueError("Require resume-interval >= 1.")
    if args.encode_threads < 0:
        raise ValueError("Require encode-threads >= 0.")
    if args.output.suffix.lower() != ".mp4":
        raise ValueError("Output must end with .mp4.")
    if args.output.resolve() == args.input.resolve():
        raise ValueError("Input and output must differ.")
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists: {args.output}; use --overwrite to replace it.")
    for checkpoint in (args.wan_checkpoint, args.flash_checkpoint):
        if checkpoint.suffix != ".safetensors" or not checkpoint.is_file():
            raise FileNotFoundError(f"RelayVSR checkpoint not found: {checkpoint}")
    torch.set_num_threads(args.cpu_threads)
    fps = input_fps(args.input, args.fps)
    device = torch.device(args.device)
    # NVENC encodes on the GPU the models run on.
    encoder_gpu = device.index if device.type == "cuda" else None
    if args.video_codec != "libx264":
        check_encoder(args.video_codec, fps, gpu=encoder_gpu)
    int8_options = {name: getattr(args, name) for name in FAST if name != "wan_weights"}
    stream = build_stream(
        args.wan_checkpoint,
        args.flash_checkpoint,
        device=device,
        dtype=args.dtype,
        window_size=args.window_size,
        seed=args.seed,
        kv_cache=args.kv_cache,
        kv_cache_dtype=args.kv_cache_dtype,
        wan_weights=args.wan_weights,
        wan_offload=args.wan_offload,
        **int8_options,
    )
    # What the encoder will take of the GPU counts when the K/V cache is placed.
    stream.external_gpu_bytes = lambda height, width: encoder_gpu_bytes(
        args.video_codec, height, width
    )
    wan, wan_weights = stream.wan, stream.wan_weights
    if args.wan_offload:
        streamer = wan.block_streamer
        print(
            f"Wan blocks streamed from {'pinned' if streamer.pinned else 'pageable'} host memory: "
            f"{streamer.host_bytes / 2**30:.2f} GiB on the host, "
            f"{streamer.slot_bytes / 2**30:.2f} GiB of GPU slots"
        )
    store = checkpoint = None
    if args.resume:
        # Parts must end on keyframes, which are window_size - 1 frames apart.
        step = args.window_size - 1
        segment_frames = max(1, round(args.resume_interval / step)) * step
        store = SegmentStore(
            args.output.with_name(args.output.name + ".parts"),
            {
                "input": file_fingerprint(args.input),
                "wan": file_fingerprint(args.wan_checkpoint),
                "flash": file_fingerprint(args.flash_checkpoint),
                "window_size": args.window_size,
                "seed": args.seed,
                "dtype": args.dtype,
                "wan_weights": wan_weights,
                "kv_cache_dtype": args.kv_cache_dtype,
                "start_frame": args.start_frame,
                "max_frames": args.max_frames,
                "fps": str(fps),
                "encode_threads": args.encode_threads,
                # Only what differs from the defaults, so that older parts stay valid.
                **({} if args.video_codec == "libx264" else {"video_codec": args.video_codec}),
                **({} if args.color_matrix == "bt601" else {"color_matrix": args.color_matrix}),
                **{
                    name: value
                    for name, value in int8_options.items()
                    if value not in ("native", "full", "decode")
                },
            },
            segment_frames,
        )
        checkpoint = store.load_checkpoint()
    # A resumed stream consumes the checkpointed frame again without emitting it.
    first = store.boundary if checkpoint is not None else 0
    done = first + 1 if checkpoint is not None else 0
    if done:
        print(f"Resuming after frame {first} ({len(store.segments)} finished parts)")
    # Decoded ahead into page-locked memory: the models do not wait for the next frame, and
    # its upload does not wait for the GPU.
    frames = iter_frames(
        args.input,
        max_frames=None if args.max_frames is None else args.max_frames - first,
        start_frame=args.start_frame + first,
        pin_memory=device.type == "cuda",
        prefetch=PREFETCH_FRAMES,
    )
    packets = (
        InputFrame(i, rgb, source_time=i / float(fps)) for i, rgb in enumerate(frames, first)
    )
    config = wan.config
    print(
        f"Wan: {config.num_layers} layers, "
        f"dim {config.num_attention_heads * config.attention_head_dim}, "
        f"{wan.temporal_context_frames} cached keyframes; window size {args.window_size}; "
        f"{stream.scale}x upscaling"
    )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    stage_ms, stage_calls = {}, {}
    spans = deque()

    def settle_spans(wait):
        """Add up the spans the GPU has finished; with ``wait``, all of them."""
        while spans and (wait or spans[0][1].done()):
            name, span = spans.popleft()
            stage_ms[name] = stage_ms.get(name, 0.0) + span.milliseconds()
            stage_calls[name] = stage_calls.get(name, 0) + 1

    # Frames of the whole run, counting the ones an earlier run already finished.
    expected = frame_count(args.input)
    if expected is not None:
        expected = max(0, expected - args.start_frame)
        if args.max_frames is not None:
            expected = min(expected, args.max_frames)
    started = time.perf_counter()
    progress = Progress(expected or None, done)
    writer, new_frames = None, 0
    try:
        for result in stream.frames(packets, resume=checkpoint):
            if writer is None:
                writer = VideoWriter(
                    args.output if store is None else store.tail_path,
                    fps,
                    threads=args.encode_threads,
                    codec=args.video_codec,
                    gpu=encoder_gpu,
                    matrix=args.color_matrix,
                )
                writer.__enter__()
            # Queued for the encoder thread, which also waits for the frame to leave the GPU:
            # the stream waits neither for the copy nor for x264.
            writer.write(to_uint8(result.rgb))
            new_frames += 1
            progress.update()
            # Waiting for a span here would make the stream wait for the GPU after all.
            spans.extend(result.timings)
            settle_spans(wait=False)
            if (
                store is not None
                and result.index == result.window_end
                and result.index % store.segment_frames == 0
                and result.index > 0
            ):
                writer.__exit__(None, None, None)
                writer = None
                segment = store.next_segment_path()
                store.tail_path.replace(segment)
                store.commit(segment, stream.checkpoint())
        if writer is not None:
            finished, writer = writer, None
            finished.__exit__(None, None, None)
        settle_spans(wait=True)
    except BaseException:
        if writer is not None:
            writer.__exit__(*sys.exc_info())
        raise
    finally:
        progress.close()
        packets.close()
        frames.close()
    audio_from = None if args.no_audio or not has_audio(args.input) else args.input
    audio_start = float(args.start_frame / fps)
    copied_audio = False
    if store is not None:
        parts = store.parts + ([store.tail_path] if store.tail_path.is_file() else [])
        copied_audio = publish_video(
            parts, args.output, fps, audio_from=audio_from, audio_start=audio_start
        )
        store.remove()
    elif audio_from is not None:
        copied_audio = publish_video(
            [args.output], args.output, fps, audio_from=audio_from, audio_start=audio_start
        )
    processing = progress.last_draw - progress.started
    elapsed = time.perf_counter() - started
    total = done + new_frames
    print(f"Saved {total} frames to {args.output} ({elapsed:.2f}s)")
    print(f"Audio: {'copied' if copied_audio else 'none'}")
    if args.video_codec != "libx264":
        print(f"Video codec: {args.video_codec}")
    print(
        f"Wan weights: {wan_weights}; "
        f"K/V cache: {stream.resolved_wan_kv_cache}, {args.kv_cache_dtype}"
    )
    print(
        f"Throughput: {new_frames / processing:.2f} fps for {new_frames} frames in "
        f"{processing:.2f}s (decode, inference, encode and warm-up); "
        f"{new_frames / elapsed:.2f} fps including the final mux"
    )
    for name, total_ms in stage_ms.items():
        calls = stage_calls[name]
        print(
            f"  {name:<16}{total_ms / 1000:9.2f}s {calls:6d} calls {total_ms / calls:9.2f} ms/call"
        )
    if device.type == "cuda":
        allocated = torch.cuda.max_memory_allocated(device) / 2**30
        reserved = torch.cuda.max_memory_reserved(device) / 2**30
        print(f"Peak VRAM: {allocated:.2f} GiB allocated, {reserved:.2f} GiB reserved")

def main(argv=None):
    run(parse_args(argv))


if __name__ == "__main__":
    main()
