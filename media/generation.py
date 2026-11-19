"""Run-only generation files and movie assembly in input/cache; no reusable cache entries."""

from fractions import Fraction
import os
from pathlib import Path

import av
import numpy as np
from safetensors.torch import load_file, save_file
import torch

from .ffmpeg import run_ffmpeg


def save_overlap(workspace, video):
    target = workspace / "overlap.safetensors"
    pending = workspace / "overlap.pending"
    save_file({"video": video.detach().cpu().contiguous().clone()}, str(pending))
    os.replace(pending, target)


def load_overlap(workspace):
    return load_file(str(workspace / "overlap.safetensors"))["video"]


def write_preview(target, images):
    pending = target.with_suffix(".pending.mp4")
    with av.open(str(pending), "w", format="mp4", options={"movflags": "+faststart"}) as container:
        stream = container.add_stream("libx264", rate=Fraction(24))
        stream.width, stream.height = images.shape[2], images.shape[1]
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "28", "preset": "ultrafast"}
        for index, image in enumerate(images):
            pixels = (image.detach().cpu().float().clamp(0, 1).numpy() * 255).round().astype(np.uint8)
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            frame.pts, frame.time_base = index, Fraction(1, 24)
            container.mux(stream.encode(frame))
        container.mux(stream.encode(None))
    os.replace(pending, target)


def preview_segment(source, target):
    run_ffmpeg(["-i", source, "-vf", "scale='min(640,iw)':-2", "-c:v", "libx264",
                "-preset", "ultrafast", "-crf", "28", "-pix_fmt", "yuv420p", "-c:a", "aac",
                "-movflags", "+faststart", target])


def write_segment(target, images, audio, chunk, fps=24):
    first = chunk.emit_start - chunk.start
    count = chunk.emit_end - chunk.emit_start
    rate = int(audio["sample_rate"]) if audio is not None else 0
    audio_first = round(chunk.emit_start * rate / fps) - round(chunk.start * rate / fps)
    audio_count = round(chunk.emit_end * rate / fps) - round(chunk.emit_start * rate / fps)
    if images.shape[0] < first + count:
        raise ValueError("Video VAE decoded fewer frames than the chunk requires.")
    with av.open(str(target), "w", format="matroska") as container:
        video = container.add_stream("ffv1", rate=Fraction(fps))
        video.width, video.height = images.shape[2], images.shape[1]
        video.pix_fmt = "gbrp16le"
        if audio is not None:
            wave = audio["waveform"][0]
            sound = container.add_stream("pcm_f32le", rate=rate)
            sound.layout = av.AudioLayout(f"{wave.shape[0]}c")
        vi = ai = 0
        while vi < count or ai < audio_count:
            if vi < count and (ai >= audio_count or vi * rate <= ai * fps):
                pixels = images[first+vi, ..., :3].detach().cpu().float().clamp(0, 1)
                pixels = (pixels.numpy() * 65535).round().astype(np.uint16)
                frame = av.VideoFrame.from_ndarray(pixels, format="rgb48le")
                frame.pts, frame.time_base = vi, Fraction(1, fps)
                packets = video.encode(frame)
                vi += 1
            else:
                length = min(4096, audio_count-ai)
                samples = torch.zeros(wave.shape[0], length)
                piece = wave[:, audio_first+ai:audio_first+ai+length].detach().cpu().float()
                samples[:, :piece.shape[-1]] = piece
                frame = av.AudioFrame.from_ndarray(samples.T.contiguous().view(1, -1).numpy(), format="flt", layout=sound.layout.name)
                frame.sample_rate, frame.pts, frame.time_base = rate, ai, Fraction(1, rate)
                packets = sound.encode(frame)
                ai += length
            container.mux(packets)
        container.mux(video.encode(None))
        if audio is not None:
            container.mux(sound.encode(None))


def assemble_movie(workspace, segments, total_frames, fps=24, audio_source=None, audio_offset=0):
    manifest = workspace / "concat.txt"
    manifest.write_text("ffconcat version 1.0\n" + "".join(
        "file '" + Path(path).as_posix().replace("'", "'\\''") + "'\n" for path in segments), encoding="utf-8")
    pending = workspace / "movie.mp4"
    audio = ["-c:a", "aac"]
    if audio_source is not None:
        seek = ["-ss", str(audio_offset)] if audio_offset else []
        audio = [*seek, "-i", audio_source, "-map", "0:v:0", "-map", "1:a:0?", "-c:a", "copy"]
    run_ffmpeg(["-f", "concat", "-safe", "0", "-i", manifest, *audio,
                "-frames:v", total_frames, "-t", str(total_frames / fps),
                "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", pending])
    return pending
