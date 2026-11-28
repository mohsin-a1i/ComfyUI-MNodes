"""Bounded reference windows for native H3 conditioning."""

import math

import torch
import torch.nn.functional as F
from comfy_extras import nodes_minimax_h3 as h3

from ..media.windows import read_audio_window, read_image, read_video_window, sound_info, video_info
from .timeline import FPS


def reference_windows(images, video_sources, video_audios, audio_sources, *, chunk, local=()):
    count = chunk.end - chunk.start
    valid = chunk.emit_end - chunk.start
    videos, video_ends = {}, {}
    for name, source in video_sources.items():
        info = video_info(source)
        offset = 0 if name in local else chunk.start
        available = min(valid, round(info["duration"] * FPS) - offset)
        # Timeline references stop once they no longer cover newly emitted frames.
        if available <= 0:
            continue
        if name not in local and chunk.start + available <= chunk.emit_start:
            continue
        width, height = h3.adapt_canvas(info["width"], info["height"])
        if info["width"] * info["height"] < width * height:
            width = max(32, round(info["width"] / 32) * 32)
            height = max(32, round(info["height"] / 32) * 32)
        frames = read_video_window(source, offset, available, width, height)
        # Native Ref2VA trims down to this grid. Repeating the edge preserves the last real frames.
        padding = (5 - available) % 17
        if padding:
            frames = torch.cat((frames, frames[-1:].expand(padding, -1, -1, -1)))
        videos[name] = frames
        video_ends[name.rsplit("_", 1)[-1]] = chunk.start + available

    def audios(items, paired=False):
        result = {}
        for name, source in items.items():
            offset = 0 if name in local else chunk.start
            info = sound_info(source)
            length = min(valid, math.ceil(info["duration"] * FPS - 1e-5) - offset)
            if paired:
                length = min(length, video_ends.get(name.rsplit("_", 1)[-1], 0) - chunk.start)
            if length <= (0 if name in local else chunk.emit_start - chunk.start):
                continue
            audio = read_audio_window(source, offset, length, info=info)
            if length == valid and valid < count:
                rate = audio["sample_rate"]
                samples = round((offset + count) * rate / FPS) - round(offset * rate / FPS)
                audio["waveform"] = F.pad(audio["waveform"], (0, max(0, samples-audio["waveform"].shape[-1])))
            result[name] = audio
        return result
    return ({name: read_image(source) for name, source in images.items()}, videos,
            audios(video_audios, paired=True), audios(audio_sources))
