"""File-backed audio inspection, playback and trimming."""

import av
import numpy as np

from .cache import get_cache
from .ffmpeg import run_ffmpeg
from .paths import resolve_media


def audio_info(source, stream_index=0):
    path = resolve_media(source)
    with av.open(str(path)) as container:
        if stream_index < 0 or stream_index >= len(container.streams.audio):
            raise ValueError("The selected audio stream does not exist.")
        stream = container.streams.audio[stream_index]
        duration = float(stream.duration * stream.time_base) if stream.duration is not None else ((container.duration or 0) / av.time_base)
        if duration <= 0:
            raise ValueError("The audio has no known duration.")
        return {"duration": duration, "sample_rate": stream.codec_context.sample_rate,
                "channels": stream.codec_context.channels}


def audio_file(source, start=0, end=None, stream_index=0):
    path = resolve_media(source)
    info = audio_info(path, stream_index)
    if start < 0 or start >= info["duration"] or (end is not None and end <= start):
        raise ValueError("The end time must be after the start time within the audio duration.")
    if end is not None:
        end = min(end, info["duration"])
    if end is not None and end >= info["duration"]:
        end = None
    if stream_index == 0 and start == 0 and end is None and path.suffix.lower() in {".wav", ".mp3", ".flac", ".ogg", ".opus", ".m4a", ".aac"}:
        return path
    def write(target, workspace):
        args = ["-i", str(path),
                "-map", f"0:a:{stream_index}", "-vn", "-ss", str(start)]
        if end is not None:
            args += ["-t", str(end - start)]
        args += ["-c:a", "pcm_f32le", "-rf64", "auto"]
        run_ffmpeg([*args, target])
    return get_cache().build("audio-trim", ".wav", write,
        sources=[path], settings={"start": float(start), "end": float(end) if end is not None else None, "stream": stream_index})


def audio_waveform(source, stream_index=0, bins=512):
    path = resolve_media(source)
    info = audio_info(path, stream_index)
    peaks = np.zeros(bins, dtype=np.float32)
    rate = 8000
    offset = 0
    with av.open(str(path)) as container:
        stream = container.streams.audio[stream_index]
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=rate)
        def collect(frame):
            nonlocal offset
            samples = np.abs(frame.to_ndarray().reshape(-1))
            positions = np.minimum(bins - 1, ((np.arange(len(samples), dtype=np.float64) + offset) * bins / (info["duration"] * rate)).astype(np.int32))
            np.maximum.at(peaks, positions, samples)
            offset += len(samples)
        for frame in container.decode(stream):
            for sampled in resampler.resample(frame):
                collect(sampled)
        for sampled in resampler.resample(None):
            collect(sampled)
    return peaks.clip(0, 1).tolist()
