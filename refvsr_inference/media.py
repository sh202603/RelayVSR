"""Incremental RGB input and atomic MP4 output, with rational frame rates."""

from __future__ import annotations

import queue
import tempfile
import threading
import warnings
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import torch
from av.video.reformatter import Colorspace
from PIL import Image

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def _video_stream(container):
    if not container.streams.video:
        raise ValueError("Input has no video stream.")
    return container.streams.video[0]


def input_fps(path, override=None):
    if override is not None:
        fps = Fraction(str(override))
    else:
        path = Path(path)
        if path.is_dir() or path.suffix.lower() in IMAGE_SUFFIXES:
            raise ValueError("Image inputs require --fps, for example --fps 24.")
        with av.open(str(path)) as container:
            fps = _video_stream(container).average_rate
            if fps is None:
                raise ValueError("Video frame rate is unavailable; specify --fps.")
    if fps <= 0:
        raise ValueError("FPS must be positive.")
    return fps


def frame_count(path):
    """Return the number of input frames, or None when the container does not tell.

    Nothing is decoded: for a video this is the container's count, or else its
    duration times the frame rate, so it can be slightly off.
    """
    path = Path(path)
    if path.is_dir():
        return sum(1 for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    if path.suffix.lower() in IMAGE_SUFFIXES:
        return 1
    with av.open(str(path)) as container:
        stream = _video_stream(container)
        if stream.frames:
            return stream.frames
        rate = stream.average_rate
        if rate:
            if stream.duration is not None and stream.time_base is not None:
                return round(stream.duration * stream.time_base * rate) or None
            if container.duration is not None:
                return round(Fraction(container.duration, av.time_base) * rate) or None
    return None


def iter_frames(path, *, max_frames=None, start_frame=0, pin_memory=False, prefetch=0):
    """Yield the input as uint8 RGB [3,H,W] tensors.

    With ``pin_memory`` the frames are in page-locked memory, so that a ``non_blocking``
    copy to the GPU does not make the caller wait for it. With ``prefetch`` a worker
    thread decodes up to that many frames ahead of the caller. Neither changes the frames.
    """
    frames = _decode_frames(Path(path), max_frames, start_frame, pin_memory)
    return _prefetch(frames, prefetch) if prefetch > 0 else frames


def _decode_frames(path, max_frames, start_frame, pin_memory):
    if not path.exists():
        raise FileNotFoundError(path)
    if start_frame < 0 or (max_frames is not None and max_frames < 1):
        raise ValueError("Require start_frame >= 0 and max_frames >= 1.")

    def images():
        paths = (
            sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
            if path.is_dir()
            else [path]
        )
        for image_path in paths:
            with Image.open(image_path) as image:
                yield np.asarray(image.convert("RGB")).copy()

    def video():
        with av.open(str(path)) as container:
            stream = _video_stream(container)
            stream.codec_context.thread_count = 1
            for frame in container.decode(stream):
                yield frame.to_ndarray(format="rgb24")

    source = images() if path.is_dir() or path.suffix.lower() in IMAGE_SUFFIXES else video()
    count = 0
    try:
        for index, rgb in enumerate(source):
            if index < start_frame:
                continue
            chw = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1)
            frame = None
            if pin_memory:
                try:
                    frame = torch.empty(chw.shape, dtype=chw.dtype, pin_memory=True).copy_(chw)
                except RuntimeError as error:
                    warnings.warn(
                        f"Input frames are not page-locked ({error}); uploads will wait.",
                        stacklevel=2,
                    )
                    pin_memory = False
            yield chw.contiguous() if frame is None else frame
            count += 1
            if count == max_frames:
                break
    finally:
        source.close()
    if count == 0:
        raise ValueError("No frames were decoded from the requested input range.")


# Adapted from https://github.com/qlmq/RelayVSR (Apache-2.0).
def _prefetch(iterator, depth):
    """Run ``iterator`` on a worker thread, up to ``depth`` items ahead of the caller.

    Its errors are raised here, and closing this generator stops the thread. Every wait
    has a timeout, which keeps Ctrl+C responsive on Windows.
    """
    items = queue.Queue(maxsize=depth)
    stop = threading.Event()
    end = object()
    failure = []

    def put(item):
        while not stop.is_set():
            try:
                items.put(item, timeout=0.1)
                return True
            except queue.Full:
                pass
        return False

    def run():
        try:
            for item in iterator:
                if not put(item):
                    return
        except BaseException as error:  # noqa: BLE001 - raised in the caller's thread
            failure.append(error)
        finally:
            # A generator must be closed by the thread that runs it.
            iterator.close()
        put(end)

    thread = threading.Thread(target=run, name="relayvsr-decode", daemon=True)
    thread.start()
    try:
        while True:
            try:
                item = items.get(timeout=0.1)
            except queue.Empty:
                continue
            if item is end:
                if failure:
                    raise failure[0]
                return
            yield item
    finally:
        stop.set()
        while thread.is_alive():
            thread.join(0.1)


def _host_buffers(frame, count):
    """Host memory for ``count`` copies of ``frame``, page-locked if the system allows it."""
    buffers, pin = [], True
    while len(buffers) < count:
        try:
            buffers.append(torch.empty(frame.shape, dtype=frame.dtype, pin_memory=pin))
        except RuntimeError as error:
            if not pin:
                raise
            # A copy into pageable memory is not asynchronous: slower, but the same frames.
            warnings.warn(
                f"Output frames are not page-locked ({error}); each copy will wait for the GPU.",
                stacklevel=2,
            )
            pin = False
    return buffers


# Encoder settings by codec. libx264's are upstream's. NVENC is constant quality without a
# bitrate target. On whole 4K and 1440p outputs of this model, these CQ values gave a luma
# PSNR 0.5 to 1.0 dB above x264 at CRF 18, in files 0.84 to 0.92 times its size with H.264
# and 0.65 to 0.68 times with HEVC. Two steps higher, the PSNR at 1440p fell below x264.
_NVENC = {"preset": "p5", "tune": "hq", "rc": "vbr", "b": "0"}
ENCODERS = {
    "libx264": {"crf": "18", "preset": "fast"},
    "h264_nvenc": {**_NVENC, "cq": "21"},
    # Without a ceiling of its own, hevc_nvenc stops near 23 Mbit/s at 4K whatever the CQ.
    "hevc_nvenc": {**_NVENC, "cq": "22", "maxrate": "200M", "bufsize": "400M"},
}
VIDEO_CODECS = tuple(ENCODERS)
# How RGB becomes YUV. bt601 is what swscale does when it is told nothing, and so what
# upstream writes; players take HD video without a tag for BT.709 and show its colours shifted.
COLOR_MATRICES = ("bt601", "bt709")
# AVColorSpace / AVColorPrimaries / AVColorTransferCharacteristic / AVColorRange values.
# SMPTE 170M as a colour space is the BT.601 matrix.
_BT709, _SMPTE170M, _LIMITED_RANGE = 1, 6, 1
# The longest side each NVENC encoder opens.
NVENC_MAX_SIDE = {"h264_nvenc": 4096, "hevc_nvenc": 8192}


def encoder_gpu_bytes(codec, height, width):
    """GPU memory an encoder holds for frames of this size; 0 for the CPU encoder.

    Measured on an RTX 5080: 0.43 GiB at 2496x1440 and 0.62 GiB at 3840x2160, for both
    NVENC codecs. This is that line with some slack.
    """
    if codec not in NVENC_MAX_SIDE:
        return 0
    return int((0.35 + 0.045 * height * width / 1e6) * 2**30)


def check_encoder(codec, fps, gpu=None):
    """Encode one small frame, so that an encoder this system cannot open (no NVENC, an old
    driver, a PyAV build without it) fails before the models are loaded."""
    logs, level = [], av.logging.get_level()
    # FFmpeg says why in its log, which PyAV drops unless a level is set.
    av.logging.set_level(av.logging.ERROR)
    try:
        with av.logging.Capture() as logs:
            context = av.CodecContext.create(codec, "w")
            context.width = context.height = 256
            context.pix_fmt = "yuv420p"
            context.framerate = Fraction(fps)
            context.time_base = 1 / Fraction(fps)
            context.options = _encoder_options(codec, gpu)
            frame = av.VideoFrame(256, 256, "yuv420p")
            for plane in frame.planes:
                plane.update(bytes(plane.buffer_size))
            frame.pts = 0
            context.encode(frame)
            context.encode(None)
    except Exception as error:
        said = "; ".join(dict.fromkeys(" ".join(text.split()) for _, _, text in logs))
        raise RuntimeError(
            f"The encoder {codec} cannot be used on this system: {said or error}"
        ) from error
    finally:
        av.logging.set_level(level)


def _encoder_options(codec, gpu):
    options = dict(ENCODERS[codec])
    if codec in NVENC_MAX_SIDE and gpu is not None:
        options["gpu"] = str(gpu)
    return options


class VideoWriter:
    """Encode frames on a worker thread, in the order they were written.

    ``write`` only queues the frame, so the caller (the inference loop) does not
    wait for x264. The queue is bounded: when the encoder is the slower side,
    ``write`` blocks instead of buffering the video in memory. The encoder sees
    the same frames in the same order as a synchronous writer, so the bitstream
    is the same.

    A CUDA tensor is copied to host memory on a stream of its own, and it is the
    worker that waits for the copy: the caller can queue the next frame's work on
    the GPU while this one is still being computed. An array or a CPU tensor is
    not copied at all: the caller must not modify it afterwards.
    """

    QUEUE_FRAMES = 8

    def __init__(self, path, fps, threads=1, codec="libx264", gpu=None, matrix="bt601"):
        """``threads`` is for libx264. ``gpu`` is the index of the GPU an NVENC codec
        encodes on; None leaves the choice to the encoder.

        ``matrix`` bt601 keeps upstream's YUV values and says so in the stream; bt709
        converts with the matrix that players expect of HD video, which changes the values.
        """
        if threads < 0:
            raise ValueError("Encoder threads must be 0 (automatic) or positive.")
        if codec not in ENCODERS:
            raise ValueError(f"Video codec must be one of {', '.join(ENCODERS)}.")
        if matrix not in COLOR_MATRICES:
            raise ValueError(f"Color matrix must be one of {', '.join(COLOR_MATRICES)}.")
        self.path, self.fps, self.threads = Path(path), fps, threads
        self.codec, self.gpu, self.matrix = codec, gpu, matrix
        self.container = self.stream = None
        self.frames = 0
        self._shape = None
        self._queue = self._worker = self._error = None
        self._discard = False
        # For CUDA frames: page-locked buffers that go round between the caller and the worker.
        self._buffers = self._copy_stream = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = tempfile.NamedTemporaryFile(
            prefix=".refvsr-", suffix=".mp4", dir=self.path.parent, delete=False
        )
        self.temporary = Path(handle.name)
        handle.close()
        self.container = av.open(str(self.temporary), mode="w", format="mp4")
        self._queue = queue.Queue(self.QUEUE_FRAMES)
        self._worker = threading.Thread(target=self._run, name="relayvsr-encode", daemon=True)
        self._worker.start()
        return self

    def write(self, frame):
        """Queue uint8 RGB [H,W,3]: a NumPy array, or a CPU or CUDA tensor."""
        on_gpu = isinstance(frame, torch.Tensor) and frame.is_cuda
        rgb = frame.numpy() if isinstance(frame, torch.Tensor) and not on_gpu else frame
        uint8 = torch.uint8 if on_gpu else np.uint8
        if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != uint8:
            raise ValueError("Expected uint8 RGB [H,W,3].")
        if self._shape is None:
            self._shape = tuple(rgb.shape[:2])
        if tuple(rgb.shape[:2]) != self._shape:
            raise ValueError("Output dimensions changed.")
        self._put(self._copy_from_gpu(frame) if on_gpu else rgb)
        self.frames += 1

    def _put(self, item):
        # A timeout keeps Ctrl+C responsive on Windows, where a blocked put is not interruptible.
        while True:
            if self._error is not None:
                raise self._error
            try:
                self._queue.put(item, timeout=0.2)
                return
            except queue.Full:
                pass

    def _free_buffer(self):
        while True:
            if self._error is not None:
                raise self._error
            try:
                return self._buffers.get(timeout=0.2)
            except queue.Empty:
                pass

    def _copy_from_gpu(self, frame):
        """Start copying ``frame`` into a free buffer; return (buffer, copy-done event)."""
        if self._buffers is None:
            self._copy_stream = torch.cuda.Stream(frame.device)
            # One for each queued frame, the one being encoded and the one being copied.
            self._buffers = queue.Queue()
            for buffer in _host_buffers(frame, self.QUEUE_FRAMES + 2):
                self._buffers.put(buffer)
        # Waits here while the encoder is the slower side, as a full queue does.
        buffer = self._free_buffer()
        computed = torch.cuda.Event()
        computed.record(torch.cuda.current_stream(frame.device))
        with torch.cuda.stream(self._copy_stream):
            self._copy_stream.wait_event(computed)
            buffer.copy_(frame, non_blocking=True)
            # Blocking: the worker sleeps until the copy is done instead of spinning on a
            # core that the encoder could use.
            copied = torch.cuda.Event(blocking=True)
            copied.record(self._copy_stream)
        # The frame was allocated on the caller's stream: keep its memory until the copy is done.
        frame.record_stream(self._copy_stream)
        return buffer, copied

    def _run(self):
        while True:
            item = self._queue.get()
            if item is None:
                return
            buffer, copied = item if isinstance(item, tuple) else (None, None)
            try:
                # After an error, keep draining so that the producer never blocks.
                if self._error is None and not self._discard:
                    if buffer is not None:
                        copied.synchronize()
                        item = buffer.numpy()
                    self._encode(item)
            except BaseException as error:  # noqa: BLE001 - handed to the caller's thread
                self._error = error
            finally:
                if buffer is not None:
                    self._buffers.put(buffer)

    def _encode(self, rgb):
        if self.stream is None:
            h, w = rgb.shape[:2]
            limit = NVENC_MAX_SIDE.get(self.codec)
            if limit is not None and max(h, w) > limit:
                raise ValueError(
                    f"{self.codec} encodes up to {limit} pixels a side; the output is {w}x{h}."
                )
            self.stream = self.container.add_stream(self.codec, rate=self.fps)
            self.stream.height, self.stream.width = h, w
            self.stream.pix_fmt = "yuv420p" if h % 2 == w % 2 == 0 else "yuv444p"
            self.stream.options = _encoder_options(self.codec, self.gpu)
            if self.codec == "libx264":
                self.stream.codec_context.thread_count = self.threads
            elif self.codec == "hevc_nvenc":
                # The tag Apple's players ask of HEVC in MP4.
                self.stream.codec_context.codec_tag = "hvc1"
            # Tags only describe the frames; they do not change them. The RGB values are the
            # input's, taken for BT.709 primaries and transfer as HD sources have them. MP4
            # gets its own colour box only when all three are given.
            context = self.stream.codec_context
            context.color_range = _LIMITED_RANGE
            context.color_primaries = context.color_trc = _BT709
            context.colorspace = _BT709 if self.matrix == "bt709" else _SMPTE170M
        frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
        if self.matrix == "bt709":
            # Otherwise the encoder converts, with swscale's default matrix.
            frame = frame.reformat(format=self.stream.pix_fmt, dst_colorspace=Colorspace.ITU709)
        for packet in self.stream.encode(frame):
            self.container.mux(packet)

    def _join(self, discard):
        """Stop the worker; with ``discard`` the frames still queued are dropped."""
        worker, self._worker = self._worker, None
        if worker is None:
            return
        self._discard = discard
        while worker.is_alive():
            try:
                self._queue.put(None, timeout=0.2)
                break
            except queue.Full:
                pass
        while worker.is_alive():
            worker.join(0.2)

    def __exit__(self, exc_type, exc, traceback):
        try:
            self._join(discard=exc_type is not None)
            if exc_type is None:
                if self._error is not None:
                    raise self._error
                if self.stream is None:
                    raise ValueError("Cannot publish an empty video.")
                for packet in self.stream.encode():
                    self.container.mux(packet)
                self.container.close()
                self.container = None
                self.temporary.replace(self.path)
        finally:
            self._join(discard=True)
            if self.container is not None:
                self.container.close()
            self.temporary.unlink(missing_ok=True)
            if self._copy_stream is not None:
                # Copies of dropped frames may still be writing to the buffers.
                self._copy_stream.synchronize()
                self._buffers = self._copy_stream = None


def _audio_stream(container):
    return next(iter(container.streams.audio), None)


def has_audio(path) -> bool:
    path = Path(path)
    if path.is_dir() or path.suffix.lower() in IMAGE_SUFFIXES:
        return False
    with av.open(str(path)) as container:
        return _audio_stream(container) is not None


def _video_packets(parts, stream, frame_ticks):
    """Yield (seconds, packet) for the parts played back to back."""
    offset = 0
    for part in parts:
        with av.open(str(part)) as container:
            source = container.streams.video[0]
            frames = 0
            for packet in container.demux(source):
                if packet.dts is None:
                    continue
                frames += 1
                packet.pts += offset
                packet.dts += offset
                packet.stream = stream
                yield float(packet.dts * stream.time_base), packet
        offset += frames * frame_ticks


def _audio_packets(container, source, stream, start, duration):
    """Yield (seconds, packet) for the audio inside [start, start + duration)."""
    # From the very start, keep the timestamps as they are: the encoder priming
    # packet sits before zero and must stay there.
    first = int(start / source.time_base) + (source.start_time or 0) if start > 0 else 0
    last = first + int(duration / source.time_base)
    if start > 0:
        container.seek(first, stream=source, backward=True)
    for packet in container.demux(source):
        if packet.dts is None or packet.pts is None:
            continue
        if start > 0 and packet.pts < first:
            continue
        if packet.pts >= last:
            break
        packet.pts -= first
        packet.dts = packet.pts
        packet.stream = stream
        yield float(packet.pts * stream.time_base), packet


def publish_video(parts, output, fps, *, audio_from=None, audio_start=0.0):
    """Join encoded parts into ``output`` atomically, optionally with the source audio.

    Nothing is re-encoded: video packets are concatenated and audio packets are
    copied for the time range the video covers. Returns whether audio was written;
    audio that the MP4 container cannot carry is dropped with a warning.
    """
    import heapq

    output = Path(output)
    parts = [Path(part) for part in parts]
    if not parts:
        raise ValueError("Cannot publish an empty video.")
    handle = tempfile.NamedTemporaryFile(
        prefix=".refvsr-", suffix=".mp4", dir=output.parent, delete=False
    )
    temporary = Path(handle.name)
    handle.close()

    def write(with_audio):
        with av.open(str(parts[0])) as probe, av.open(str(temporary), "w", format="mp4") as out:
            template = probe.streams.video[0]
            video = out.add_stream_from_template(template)
            video.time_base = template.time_base
            if template.codec_context.name == "hevc":
                # As VideoWriter tags it; the copy would fall back to the muxer's hev1.
                video.codec_context.codec_tag = "hvc1"
            frame_ticks = int(1 / (Fraction(fps) * template.time_base))
            streams = [_video_packets(parts, video, frame_ticks)]
            source = None
            if with_audio:
                source = av.open(str(audio_from))
            try:
                frames = 0
                if source is not None:
                    for part in parts:
                        with av.open(str(part)) as container:
                            frames += container.streams.video[0].frames
                    audio_in = _audio_stream(source)
                    audio = out.add_stream_from_template(audio_in)
                    audio.time_base = audio_in.time_base
                    streams.append(
                        _audio_packets(source, audio_in, audio, audio_start, frames / Fraction(fps))
                    )
                for _, packet in heapq.merge(*streams, key=lambda item: item[0]):
                    out.mux(packet)
            finally:
                if source is not None:
                    source.close()

    try:
        wrote_audio = audio_from is not None and has_audio(audio_from)
        if wrote_audio:
            try:
                write(True)
            except (av.FFmpegError, ValueError) as error:
                warnings.warn(f"Audio was not copied ({error}).", stacklevel=2)
                wrote_audio = False
        if not wrote_audio:
            write(False)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return wrote_audio
