"""Pure operations on bounded image and audio tensors."""

import math

import torch
import torch.nn.functional as F


def crop(images, rectangle):
    x, y, width, height = rectangle
    if min(x, y, width, height) < 0 or x + width > 1 or y + height > 1 or not width or not height:
        raise ValueError("Crop must be a non-empty rectangle inside the image.")
    h, w = images.shape[-3:-1]
    left, top = round(x * w), round(y * h)
    right, bottom = round((x + width) * w), round((y + height) * h)
    if right <= left or bottom <= top:
        raise ValueError("Crop is smaller than one pixel.")
    return images[..., top:bottom, left:right, :].clone()


def resize(images, width, height, fit="stretch", interpolation="bilinear"):
    if width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be positive.")
    h, w = images.shape[-3:-1]
    if fit == "stretch":
        target_w, target_h = width, height
    elif fit in ("contain", "cover"):
        scale = (min if fit == "contain" else max)(width / w, height / h)
        target_w, target_h = max(1, round(w * scale)), max(1, round(h * scale))
    else:
        raise ValueError("Fit must be stretch, contain, or cover.")
    if (h, w) == (height, width):
        return images
    source = images.movedim(-1, 1)
    options = {"align_corners": False} if interpolation in ("bilinear", "bicubic") else {}
    result = F.interpolate(source, size=(target_h, target_w), mode=interpolation, **options).movedim(1, -1)
    if fit == "cover":
        left, top = (target_w - width) // 2, (target_h - height) // 2
        return result[:, top:top + height, left:left + width, :].clone()
    if fit == "contain":
        left, top = (width - target_w) // 2, (height - target_h) // 2
        return pad(result, left, top, width - target_w - left, height - target_h - top)
    return result


def pad(images, left, top, right, bottom, color=0):
    if min(left, top, right, bottom) < 0:
        raise ValueError("Padding must be non-negative.")
    result = torch.empty((images.shape[0], images.shape[1] + top + bottom,
                          images.shape[2] + left + right, images.shape[3]),
                         dtype=images.dtype, device=images.device)
    result[...] = torch.as_tensor(color, dtype=images.dtype, device=images.device)
    result[:, top:top + images.shape[1], left:left + images.shape[2], :] = images
    return result


def trim_audio(audio, start, end=None):
    rate = audio["sample_rate"]
    if not math.isfinite(start) or start < 0 or (end is not None and (not math.isfinite(end) or end <= start)):
        raise ValueError("Invalid audio interval.")
    wave = audio["waveform"]
    first = round(start * rate)
    if first >= wave.shape[-1]:
        raise ValueError("Audio start is beyond the end of the source.")
    last = round(end * rate) if end is not None else wave.shape[-1]
    return {"waveform": wave[..., first:last].clone(), "sample_rate": rate}


def pad_audio(audio, before, after):
    if before < 0 or after < 0:
        raise ValueError("Audio padding must be non-negative.")
    rate = audio["sample_rate"]
    return {"waveform": F.pad(audio["waveform"], (round(before * rate), round(after * rate))), "sample_rate": rate}
