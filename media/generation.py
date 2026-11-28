"""Run-only generation files and movie assembly in input/cache; no reusable cache entries."""

from dataclasses import dataclass
from fractions import Fraction
import os
from pathlib import Path

import av
import numpy as np
import torch

from .ffmpeg import run_ffmpeg
from .windows import source_file, video_info


@dataclass(frozen=True)
class VideoSegment:
    path: Path
    first: int
    count: int


def video_segment(video, limit, fps=24):
    path, offset, duration = source_file(video)
    if not duration:
        duration = video_info(video)["duration"]
    first, count = round(offset * fps), min(round(duration * fps), limit)
    if first < 0 or count < 1:
        raise ValueError("The selected video must contain at least one frame.")
    return VideoSegment(path, first, count)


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


def preview_segment(source, target, skip, count, fps):
    end = skip + count
    video = f"trim=start_frame={skip}:end_frame={end},setpts=N/({fps}*TB),scale='min(640,iw)':-2"
    audio = f"atrim=start={skip / fps}:end={end / fps},asetpts=N/SR/TB"
    run_ffmpeg(["-i", source, "-vf", video, "-af", audio, "-c:v", "libx264",
                "-preset", "ultrafast", "-crf", "28", "-pix_fmt", "yuv420p", "-c:a", "aac",
                "-movflags", "+faststart", target])


def write_segment(target, images, audio, fps=24):
    count = len(images)
    rate = int(audio["sample_rate"]) if audio is not None else 0
    audio_count = round(count * rate / fps)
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
                pixels = images[vi, ..., :3].detach().cpu().float().clamp(0, 1)
                pixels = (pixels.numpy() * 65535).round().astype(np.uint16)
                frame = av.VideoFrame.from_ndarray(pixels, format="rgb48le")
                frame.pts, frame.time_base = vi, Fraction(1, fps)
                packets = video.encode(frame)
                vi += 1
            else:
                length = min(4096, audio_count-ai)
                samples = torch.zeros(wave.shape[0], length)
                piece = wave[:, ai:ai+length].detach().cpu().float()
                samples[:, :piece.shape[-1]] = piece
                frame = av.AudioFrame.from_ndarray(samples.T.contiguous().view(1, -1).numpy(), format="flt", layout=sound.layout.name)
                frame.sample_rate, frame.pts, frame.time_base = rate, ai, Fraction(1, rate)
                packets = sound.encode(frame)
                ai += length
            container.mux(packets)
        container.mux(video.encode(None))
        if audio is not None:
            container.mux(sound.encode(None))


def assemble_movie(workspace, segments, fps=24):
    """Stitch file-backed selections one decoded frame or audio packet at a time."""
    output = workspace / "movie.mp4"
    with av.open(str(segments[0].path)) as first, av.open(str(output), "w", options={"movflags": "+faststart"}) as target:
        source_video = first.streams.video[0]
        video = target.add_stream("libx264", rate=Fraction(fps), options={"crf": "18"})
        video.width, video.height = source_video.width, source_video.height
        video.pix_fmt = "yuv420p"
        audio = None
        if first.streams.audio:
            source_audio = first.streams.audio[0]
            audio = target.add_stream("aac", rate=source_audio.rate)
            audio.layout = av.AudioLayout(f"{source_audio.channels}c")
        written = 0
        for segment in segments:
            first_frame, count = segment.first, segment.count
            with av.open(str(segment.path)) as source:
                streams = [source.streams.video[0]]
                if audio is not None:
                    streams.append(source.streams.audio[0])
                frame_index = sample_index = 0
                end_frame = first_frame + count
                if audio is not None:
                    audio_first = round(first_frame * audio.rate / fps)
                    audio_output = round(written * audio.rate / fps)
                    audio_end = audio_first + round((written + count) * audio.rate / fps) - audio_output
                for frame in source.decode(*streams):
                    if isinstance(frame, av.VideoFrame):
                        if first_frame <= frame_index < end_frame:
                            frame.pts = written + frame_index - first_frame
                            frame.time_base = Fraction(1, fps)
                            target.mux(video.encode(frame))
                        frame_index += 1
                    else:
                        # The selected interval may start or end inside a PCM packet.
                        start = max(0, audio_first - sample_index)
                        end = min(frame.samples, audio_end - sample_index)
                        if start < end:
                            channels = len(frame.layout.channels)
                            samples = frame.to_ndarray()[:, start * channels:end * channels].reshape(-1, channels).T.copy()
                            piece = av.AudioFrame.from_ndarray(samples, format="fltp", layout=audio.layout.name)
                            piece.sample_rate = audio.rate
                            piece.pts = audio_output + sample_index + start - audio_first
                            piece.time_base = Fraction(1, audio.rate)
                            target.mux(audio.encode(piece))
                        sample_index += frame.samples
                    if frame_index >= end_frame and (audio is None or sample_index >= audio_end):
                        break
            written += count
        target.mux(video.encode(None))
        if audio is not None:
            target.mux(audio.encode(None))
    return output
