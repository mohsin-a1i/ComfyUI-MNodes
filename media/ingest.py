"""Spool incoming tensors and native video objects to the shared disk cache."""

from fractions import Fraction
import hashlib
from math import isfinite
import os
import shutil
import subprocess

import torch
from comfy_api.latest._input_impl.video_types import VideoFromComponents, VideoFromFile, VideoFromList

from .cache import FileKey, file_digest, get_cache, reusable_files
from .ffmpeg import bundled_ffmpeg
from .generation import write_segment
from .image import image_source
from .paths import resolve_media
from .processes import run_media_process
from .types import FrameRef, MediaRef


def _digest(tensor, metadata):
    digest = hashlib.sha256(repr((tuple(tensor.shape), str(tensor.dtype), metadata)).encode())
    for sample in tensor.detach():
        # Hash a frame at a time, staging at most 1M values on the CPU per transfer.
        flat = sample.contiguous().view(-1)
        for start in range(0, flat.numel(), 1024 * 1024):
            block = flat[start:start + 1024 * 1024].cpu()
            digest.update(block.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _encode(operation, key, suffix, args, blocks, target=None):
    def write(target):
        with get_cache().allocate("encoder-log", ".log").path.open("w+b") as errors:
            result = run_media_process([bundled_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", *args, str(target)],
                                       blocks=blocks(), stdout=subprocess.DEVNULL, stderr=errors)
            if result.returncode:
                errors.seek(0)
                raise ValueError(errors.read(65536).decode(errors="replace"))
    if target is not None:
        write(target)
        return target
    return get_cache().build(operation, suffix, write, content=key)


def ingest_audio(audio, *, target=None):
    waveform, rate = audio["waveform"], int(audio["sample_rate"])
    if waveform.ndim != 3 or waveform.shape[0] != 1 or not waveform.shape[1] or not waveform.shape[2] or rate <= 0:
        raise ValueError("Audio must have shape [1, channels, samples] and a positive sample rate.")
    channels = waveform.shape[1]
    key = _digest(waveform, rate) if target is None else None
    def blocks():
        for start in range(0, waveform.shape[-1], 65536):
            piece = waveform[0, :, start:start + 65536].detach().to(device="cpu", dtype=torch.float32)
            yield piece.T.contiguous().numpy().astype("<f4", copy=False).tobytes()
    return _encode("ingest-audio", key, ".wav", ["-f", "f32le", "-ar", str(rate), "-ac", str(channels),
                   "-i", "pipe:0", "-c:a", "pcm_f32le", "-rf64", "auto"], blocks, target)


def ingest_video_stream(stream):
    position = stream.tell()
    try:
        stream.seek(0)
        digest = hashlib.sha256()
        while block := stream.read(1024 * 1024):
            digest.update(block)
        def write(target):
            stream.seek(0)
            with target.open("wb") as output:
                shutil.copyfileobj(stream, output, 1024 * 1024)
        return get_cache().build("ingest-encoded-video", ".mkv", write, content=digest.hexdigest())
    finally:
        stream.seek(position)


def ingest_video_object(video):
    temporary = get_cache().allocate("encoded-source-video", ".mkv")
    video.save_to(str(temporary))
    return get_cache().build("ingest-encoded-video", ".mkv",
        lambda target: os.replace(temporary, target), content=file_digest(temporary))


def ingest_video(images, fps, *, target=None):
    if images.ndim != 4 or images.shape[-1] != 3 or not len(images) or fps <= 0:
        raise ValueError("Video frames must have shape [frames, height, width, 3] and a positive fps.")
    height, width = images.shape[1:3]
    key = _digest(images, float(fps)) if target is None else None
    def blocks():
        for image in images:
            frame = image.detach().to(device="cpu", dtype=torch.float32).clamp(0, 1)
            yield (frame.numpy() * 65535).round().astype("<u2").tobytes()
    return _encode("ingest-video-rgb16", key, ".mkv", ["-f", "rawvideo", "-pix_fmt", "rgb48le", "-s", f"{width}x{height}",
                   "-r", str(fps), "-i", "pipe:0", "-an", "-c:v", "ffv1", "-pix_fmt", "gbrp16le"], blocks, target)


def ingest_video_batch(images, fps, audio=None):
    if images.ndim != 4 or not all(images.shape) or images.shape[-1] != 3:
        raise ValueError("Video frames must have shape [frames, height, width, 3].")
    if not isfinite(fps) or fps <= 0:
        raise ValueError("Video fps must be finite and positive.")
    rate = Fraction(fps).limit_denominator(1_000_000)
    if not rate:
        raise ValueError("Video fps is too small to encode.")
    audio_key = None
    if audio is not None:
        waveform, sample_rate = audio["waveform"], int(audio["sample_rate"])
        if waveform.ndim != 3 or waveform.shape[0] != 1 or not all(waveform.shape) or sample_rate <= 0:
            raise ValueError("Audio must have shape [1, channels, samples] and a positive sample rate.")
        audio_key = _digest(waveform, sample_rate)
    return get_cache().build("tensor-batch-video", ".mkv", lambda target: write_segment(target, images, audio, rate),
                             content=_digest(images, (str(rate), audio_key)))


def ingest_mask(mask, *, target=None):
    if mask.ndim == 2:
        mask = mask.unsqueeze(0)
    if mask.ndim != 3 or not all(mask.shape):
        raise ValueError("A mask must have shape [frames, height, width].")
    key = _digest(mask, "mask") if target is None else None
    def pixels(frame):
        return (frame.detach().cpu().float().clamp(0, 1).numpy() * 65535).round().astype("<u2")
    if len(mask) == 1:
        return _encode("ingest-mask", key, ".png", ["-f", "rawvideo", "-pix_fmt", "gray16le",
            "-s", f"{mask.shape[2]}x{mask.shape[1]}", "-i", "pipe:0", "-frames:v", "1",
            "-c:v", "png", "-pix_fmt", "gray16be"], lambda: (pixels(mask[0]).tobytes(),),
            target)
    return _encode("ingest-mask", key, ".mkv", ["-f", "rawvideo", "-pix_fmt", "gray16le",
        "-s", f"{mask.shape[2]}x{mask.shape[1]}", "-r", "24", "-i", "pipe:0", "-an",
        "-c:v", "ffv1", "-pix_fmt", "gray16le"], lambda: (pixels(frame).tobytes() for frame in mask), target)


def file_backed(source, kind, requests=None, *, temporary=False):
    """Spill input tensors once; existing file-backed values keep their active window."""
    if source is None:
        return None
    if isinstance(source, FrameRef):
        return source
    if isinstance(source, MediaRef):
        resolve_media(source.path)
        return source
    if isinstance(source, FileKey):
        return source
    if isinstance(source, (str, os.PathLike)):
        return get_cache().identify(resolve_media(source))
    if isinstance(source, VideoFromFile):
        stream = source.get_stream_source()
        if isinstance(stream, (str, os.PathLike)):
            resolve_media(stream)
            return FrameRef(source, 0, 24) if kind == "image" else source
    if kind == "image" and isinstance(source, VideoFromComponents):
        source = source.get_components().images
    if kind == "audio":
        if isinstance(source, VideoFromComponents):
            source = source.get_components().audio
        elif isinstance(source, VideoFromList) and source.complete_audio is not None:
            source = source.complete_audio
        if source is None:
            raise ValueError("The reference video has no audio stream.")

    def target(suffix):
        return get_cache().allocate(f"{kind}-reference", suffix) if temporary else None

    with reusable_files(requests or {}):
        if kind == "audio" and isinstance(source, dict):
            return ingest_audio(source, target=target(".wav"))
        if isinstance(source, torch.Tensor):
            if kind == "image":
                return image_source(source[:1], target=target(".png"))
            if kind == "mask":
                suffix = ".png" if source.ndim == 2 or len(source) == 1 else ".mkv"
                return ingest_mask(source, target=target(suffix))
            return ingest_video(source[..., :3], 24, target=target(".mkv"))
        path = target(".mkv")
        if path is None:
            path = video_source(source, 24)
        else:
            source.save_to(str(path))
        return FrameRef(path, 0, 24) if kind == "image" else path


def video_source(source, fps):
    if isinstance(source, torch.Tensor):
        return ingest_video(source, fps)
    if isinstance(source, VideoFromList):
        return ingest_video_object(source)
    if isinstance(source, VideoFromComponents):
        components = source.get_components()
        identity = [_digest(components.images, str(components.frame_rate)),
                    _digest(components.audio["waveform"], components.audio["sample_rate"]) if components.audio is not None else None,
                    _digest(components.alpha, "alpha") if components.alpha is not None else None,
                    source.get_bit_depth(), source.get_color_space(), components.metadata]
        content = hashlib.sha256(repr(identity).encode()).hexdigest()
        return get_cache().build("ingest-native-video", ".mkv",
            lambda target: source.save_to(str(target)), content=content)
    if hasattr(source, "get_stream_source"):
        start, duration = source.get_active_trim_window()
        if start or duration:
            return ingest_video_object(source)
        source = source.get_stream_source()
        if not isinstance(source, (str, os.PathLike)):
            return ingest_video_stream(source)
    elif hasattr(source, "save_to"):
        return ingest_video_object(source)
    return source if isinstance(source, FileKey) else get_cache().identify(resolve_media(source))

