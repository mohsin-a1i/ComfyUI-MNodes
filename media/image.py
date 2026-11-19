"""Image ingestion, cached previews and cropping."""

import hashlib

import av
import numpy as np
import torch

from .cache import get_cache
from .geometry import geometry
from .ffmpeg import geometry_filters, run_ffmpeg
from .paths import resolve_media
from .types import MediaRef


def image_source(source):
    if isinstance(source, MediaRef):
        if source.kind != "image":
            raise ValueError("Expected an image reference.")
        source = source.path
    if isinstance(source, torch.Tensor):
        if source.ndim != 4 or source.shape[0] != 1 or source.shape[-1] not in (3, 4):
            raise ValueError("Image input must contain one RGB or RGBA image.")
        image = source[0].detach().to(device="cpu", dtype=torch.float32).clamp(0, 1)
        pixels = (image.numpy() * 255).round().astype(np.uint8)
        key = hashlib.sha256(pixels.tobytes() + repr(pixels.shape).encode()).hexdigest()
        return get_cache().build("ingest-image", ".png",
            lambda target, workspace: run_ffmpeg(["-f", "rawvideo", "-pix_fmt", "rgba" if pixels.shape[-1] == 4 else "rgb24",
                "-s", f"{pixels.shape[1]}x{pixels.shape[0]}", "-i", "pipe:0", "-frames:v", "1", target],
                input_data=pixels.tobytes()), content=key)
    return resolve_media(source)


def image_info(source):
    with av.open(str(resolve_media(source))) as container:
        frame = next(container.decode(video=0))
        width, height = frame.width, frame.height
        if abs(frame.rotation) == 90:
            width, height = height, width
        return {"width": width, "height": height}


def image_preview(source):
    path = resolve_media(source)
    if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}:
        return path
    return get_cache().build("image-preview", ".png",
        lambda target, workspace: run_ffmpeg(["-i", path, "-frames:v", "1", "-pix_fmt", "rgba", target]), sources=[path])


def prepare_image(source, crop, megapixels=0, format="none"):
    path = image_source(source)
    info = image_info(path)
    size = geometry(info["width"], info["height"], crop, megapixels, format)
    if size["left"] == size["top"] == 0 and (size["width"], size["height"]) == (info["width"], info["height"]):
        return path, path
    def write(target, workspace):
        run_ffmpeg(["-i", path, "-frames:v", "1", "-vf", ",".join(geometry_filters(size)), "-pix_fmt", "rgba", target])
    return path, get_cache().build("image-crop", ".png", write, sources=[path], settings=size)


def image_pixels(path, grayscale=False):
    path = resolve_media(path)
    # PAM includes dimensions after FFmpeg's automatic EXIF orientation, avoiding a second decode.
    data = run_ffmpeg(["-i", path, "-frames:v", "1", "-f", "image2pipe", "-c:v", "pam",
        "-pix_fmt", "gray16be" if grayscale else "rgb24", "pipe:1"], capture=True)
    header, pixels = data.split(b"ENDHDR\n", 1)
    fields = dict(line.split(maxsplit=1) for line in header.splitlines()[1:])
    width, height = int(fields[b"WIDTH"]), int(fields[b"HEIGHT"])
    shape = (height, width) if grayscale else (height, width, 3)
    return np.frombuffer(pixels, dtype=">u2" if grayscale else "u1").reshape(shape).astype(np.float32) / (65535 if grayscale else 255)


def image_tensor(path):
    pixels = image_pixels(path)
    return torch.from_numpy(pixels).unsqueeze(0), pixels.shape[1], pixels.shape[0]
