"""Read bounded media windows without writing reference-window cache files."""

import math
from pathlib import Path
import av
import numpy as np
import torch
import torch.nn.functional as F
import comfy.audio

from .audio import audio_info
from .ffmpeg import run_ffmpeg
from .image import image_pixels, image_tensor
from .operations import resize
from .paths import resolve_media
from .types import MediaRef
from .video import inspect_source


def source_file(source):
    offset, duration = 0.0, 0.0
    if isinstance(source, MediaRef):
        source = source.path
    elif hasattr(source, "get_stream_source"):
        offset, duration = source.get_active_trim_window()
        source = source.get_stream_source()
    if not isinstance(source, (str, Path)):
        raise ValueError("Use an MNodes loader to provide file-backed video or audio.")
    return resolve_media(source), offset, duration


def video_info(source):
    path, offset, limit = source_file(source)
    info = inspect_source(path)
    info["duration"] = min(limit or math.inf, info["duration"] - offset)
    return info


def sound_info(source):
    if isinstance(source, dict):
        wave, rate = source["waveform"], source["sample_rate"]
        return {"duration": wave.shape[-1] / rate, "sample_rate": rate, "channels": wave.shape[1]}
    path, offset, limit = source_file(source)
    info = audio_info(path)
    info["duration"] = min(limit or math.inf, info["duration"] - offset)
    return info


def read_image(source, width=None, height=None, crop=None):
    if isinstance(source, torch.Tensor):
        image = source[:1, ..., :3].detach().cpu().float()
    else:
        path, _, _ = source_file(source)
        image = image_tensor(path)[0]
    if crop is not None:
        x, y, w, h = crop
        image = image[:, y:y+h, x:x+w]
    return resize(image, width, height, fit="cover", interpolation="bicubic").clamp(0, 1) if width else image


def read_video_window(source, start_frame, count, width=None, height=None, fps=24, grayscale=False, crop=None):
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
            pixels = current.to_ndarray(format="gray16le" if grayscale else "rgb24")
            if crop is not None:
                x, y, w, h = crop
                pixels = pixels[y:y+h, x:x+w]
            image = torch.from_numpy(pixels.copy()).float().div_(65535 if grayscale else 255)
            if grayscale:
                image = image.unsqueeze(-1)
            image = image.unsqueeze(0)
            if width and image.shape[1:3] != (height, width):
                image = resize(image, width, height, fit="cover", interpolation="bicubic").clamp_(0, 1)
            images[index] = image[0]
    return images


def read_audio_window(source, start_frame, count, fps=24):
    info = sound_info(source)
    rate = info["sample_rate"]
    first, last = round(start_frame * rate / fps), round((start_frame + count) * rate / fps)
    if isinstance(source, dict):
        wave = source["waveform"][:1, :, first:last].detach().cpu().float().clone()
    else:
        path, offset, _ = source_file(source)
        data = run_ffmpeg(["-ss", str(offset + first / rate), "-i", str(path), "-map", "0:a:0", "-t", str((last - first) / rate),
            "-f", "f32le", "-acodec", "pcm_f32le", "pipe:1"], capture=True)
        samples = np.frombuffer(data, dtype="<f4").copy().reshape(-1, info["channels"]).T
        wave = torch.from_numpy(samples).unsqueeze(0)
    wave = F.pad(wave[..., :last-first], (0, max(0, last-first-wave.shape[-1])))
    return {"waveform": wave, "sample_rate": rate}


def read_mask_window(source, start_frame, count, width, height, crop=None, source_size=None):
    if isinstance(source, torch.Tensor):
        mask = source.detach().cpu().float()
        if mask.ndim == 2:
            mask = mask.unsqueeze(0)
        if mask.shape[0] == 1:
            mask = mask.expand(count, -1, -1)
        else:
            mask = mask[start_frame:start_frame+count]
            if mask.shape[0] != count:
                raise ValueError("Temporal mask ends before the placed video.")
    else:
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
    return resize(mask[..., None], width, height, fit="cover", interpolation="bilinear")[..., 0].clamp(0, 1)


def fit_audio(audio, sample_rate, channels=2):
    waveform = comfy.audio.resample(audio["waveform"], audio["sample_rate"], sample_rate)
    if waveform.shape[1] == 1:
        waveform = waveform.expand(-1, channels, -1)
    return waveform[:, :channels]
