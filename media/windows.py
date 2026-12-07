"""Read bounded media windows without writing reference-window cache files."""

import math
import os
import av
import numpy as np
import torch
import torch.nn.functional as F
import comfy.audio

from .ffmpeg import run_ffmpeg
from .image import image_pixels
from .operations import resize
from .paths import resolve_media
from .types import FrameRef, MediaRef
from .video import inspect_source


def source_file(source):
    offset, duration = 0.0, 0.0
    if isinstance(source, MediaRef):
        source = source.path
    elif hasattr(source, "get_stream_source"):
        offset, duration = source.get_active_trim_window()
        source = source.get_stream_source()
    if not isinstance(source, (str, os.PathLike)):
        raise ValueError("Use an MNodes loader to provide file-backed video or audio.")
    return resolve_media(source), offset, duration


def video_info(source):
    path, offset, limit = source_file(source)
    info = inspect_source(path)
    info["duration"] = min(limit or math.inf, info["duration"] - offset)
    return info


def sound_info(source, stream_index=0):
    path, offset, limit = source_file(source)
    with av.open(str(path)) as container:
        if not container.streams.audio:
            raise ValueError("The source has no audio stream.")
        if not 0 <= stream_index < len(container.streams.audio):
            raise ValueError("The selected audio stream does not exist.")
        stream = container.streams.audio[stream_index]
        duration = float(stream.duration * stream.time_base) if stream.duration is not None else (container.duration or 0) / av.time_base
        if duration <= 0:
            raise ValueError("The audio has no known duration.")
        return {"duration": min(limit or math.inf, duration - offset), "sample_rate": stream.codec_context.sample_rate,
                "channels": stream.codec_context.channels}


def read_image(source, width=None, height=None, crop=None):
    if isinstance(source, FrameRef):
        return read_video_window(source.source, source.index, 1, width, height, fps=source.fps, crop=crop, rgb16=True)
    path, _, _ = source_file(source)
    image = torch.from_numpy(image_pixels(path)).unsqueeze(0)
    if crop is not None:
        x, y, w, h = crop
        image = image[:, y:y+h, x:x+w]
    return resize(image, width, height, cover=True, interpolation="bicubic").clamp(0, 1) if width else image


def read_video_window(source, start_frame, count, width=None, height=None, fps=24, grayscale=False, crop=None, rgb16=False):
    path, offset, _ = source_file(source)
    start = offset + start_frame / fps
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        target_width = width or (crop[2] if crop else stream.width)
        target_height = height or (crop[3] if crop else stream.height)
        images = torch.empty(count, target_height, target_width, 1 if grayscale else 3)
        origin = float((stream.start_time or 0) * stream.time_base)
        tolerance = max(1e-7, float(stream.time_base) / 2)
        container.seek(max(0, int((origin + start) / stream.time_base)), stream=stream)
        decoded = iter(container.decode(stream))
        current = next(decoded, None)
        if current is None:
            raise ValueError("The requested video window has no frames.")
        following = next(decoded, None)
        for index in range(count):
            timestamp = origin + start + index / fps
            while following is not None and following.time is not None and following.time <= timestamp + tolerance:
                current, following = following, next(decoded, None)
            pixel_format = "gray16le" if grayscale else ("rgb48le" if rgb16 else "rgb24")
            pixels = current.to_ndarray(format=pixel_format)
            if crop is not None:
                x, y, w, h = crop
                pixels = pixels[y:y+h, x:x+w]
            image = torch.from_numpy(pixels.copy()).float().div_(65535 if grayscale or rgb16 else 255)
            if grayscale:
                image = image.unsqueeze(-1)
            image = image.unsqueeze(0)
            if width and image.shape[1:3] != (height, width):
                image = resize(image, width, height, cover=True, interpolation="bicubic").clamp_(0, 1)
            images[index] = image[0]
    return images


def _decode_audio(path, start, duration, channels):
    args = ["-ss", str(start), "-i", str(path), "-map", "0:a:0"]
    if duration is not None:
        args.extend(["-t", str(duration)])
    data = run_ffmpeg([*args, "-f", "f32le", "-acodec", "pcm_f32le", "pipe:1"], capture=True)
    samples = np.frombuffer(data, dtype="<f4").copy().reshape(-1, channels).T
    return torch.from_numpy(samples).unsqueeze(0)


def read_audio(source):
    info = sound_info(source)
    path, offset, duration = source_file(source)
    wave = _decode_audio(path, offset, duration or None, info["channels"])
    return {"waveform": wave, "sample_rate": info["sample_rate"]}


def read_audio_window(source, start_frame, count, fps=24, *, info=None):
    info = sound_info(source) if info is None else info
    rate = info["sample_rate"]
    first, last = round(start_frame * rate / fps), round((start_frame + count) * rate / fps)
    path, offset, _ = source_file(source)
    wave = _decode_audio(path, offset + first / rate, (last - first) / rate, info["channels"])
    wave = F.pad(wave[..., :last-first], (0, max(0, last-first-wave.shape[-1])))
    return {"waveform": wave, "sample_rate": rate}


def read_mask_window(source, start_frame, count, width, height, crop=None, source_size=None):
    path, _, _ = source_file(source)
    if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}:
        mask = torch.from_numpy(image_pixels(path, grayscale=True))[None].expand(count, -1, -1)
    else:
        if math.ceil(video_info(source)["duration"] * 24 - 1e-5) < start_frame + count:
            raise ValueError("Temporal mask ends before the placed video.")
        mask = read_video_window(source, start_frame, count,
            source_size[0] if crop else width, source_size[1] if crop else height, grayscale=True)[..., 0]
    if crop is not None:
        mask = resize(mask[..., None], *source_size, interpolation="bilinear")[..., 0]
        x, y, w, h = crop
        mask = mask[:, y:y+h, x:x+w]
    return resize(mask[..., None], width, height, cover=True)[..., 0].clamp(0, 1)


def fit_audio(audio, sample_rate, channels=2):
    waveform = comfy.audio.resample(audio["waveform"], audio["sample_rate"], sample_rate)
    if waveform.shape[1] == 1:
        waveform = waveform.expand(-1, channels, -1)
    return waveform[:, :channels]
