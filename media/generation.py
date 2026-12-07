"""Video encoding, run-only H3 previews, and movie assembly."""

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import torch

from .processes import workflow_interrupt
from .windows import fit_audio, source_file, video_info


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
    with av.open(str(target), "w", format="mp4", options={"movflags": "+faststart"}) as container:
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


def retire_preview(path, loop):
    def discard(retries):
        # On Windows, a browser range request can still be serving the old file.
        if not path.store.discard(path) and retries:
            loop.call_later(1, discard, retries - 1)

    loop.call_soon_threadsafe(discard, 5)


def restore_protected_audio(audio, spans, frame_count, fps=24):
    """Restore the original protected samples on this chunk's output clock."""
    waveform, rate = audio["waveform"], audio["sample_rate"]
    sample_count = round(frame_count * rate / fps)
    restored = waveform.new_zeros((*waveform.shape[:-1], sample_count), device="cpu")
    generated = waveform.detach()[..., :sample_count]
    restored[..., :generated.shape[-1]] = generated
    for start, source_rate, original in spans:
        start = round(start * rate / source_rate)
        fitted = fit_audio({"waveform": original, "sample_rate": source_rate}, rate, channels=waveform.shape[1])
        length = min(fitted.shape[-1], sample_count - start)
        if length > 0:
            restored[:, :fitted.shape[1], start:start+length] = fitted[..., :length]
    return {**audio, "waveform": restored}


def write_segment(target, images, audio, fps=24):
    count = len(images)
    rate = int(audio["sample_rate"]) if audio is not None else 0
    audio_count = round(count * rate / fps)
    interrupt = workflow_interrupt.get()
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
            if interrupt is not None:
                interrupt()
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


class MovieWriter:
    """Write selected ranges once, with a growing MP4 that can also serve playback."""

    def __init__(self, path, fps=24):
        self.path = path
        self.fps = fps
        self.frames = 0
        self.container = self.video = self.audio = None

    def _start(self, source):
        self.container = av.open(str(self.path), "w", format="mp4", options={
            "movflags": "delay_moov+default_base_moof", "frag_duration": "100000",
            "flush_packets": "1", "avoid_negative_ts": "disabled",
        })
        self.video = self.container.add_stream("libx264", rate=self.fps, options={
            "crf": "18", "preset": "veryfast", "tune": "zerolatency",
        })
        stream = source.streams.video[0]
        self.video.width, self.video.height = stream.width, stream.height
        self.video.pix_fmt = "yuv420p"
        if source.streams.audio:
            sound = source.streams.audio[0]
            self.audio = self.container.add_stream("aac", rate=sound.rate)
            self.audio.layout = av.AudioLayout(f"{sound.codec_context.channels}c")

    def append(self, segment):
        first, count = segment.first, segment.count
        with av.open(str(segment.path)) as source:
            if self.container is None:
                self._start(source)
            streams = [source.streams.video[0]]
            if self.audio is not None:
                if not source.streams.audio or source.streams.audio[0].rate != self.audio.rate or (
                    source.streams.audio[0].codec_context.channels != len(self.audio.layout.channels)
                ):
                    raise ValueError("All movie chunks must use the same audio sample rate and channel count.")
                streams.append(source.streams.audio[0])
                rate = self.audio.rate
                resampler = av.AudioResampler(format="fltp", layout=self.audio.layout, rate=rate)
                audio_first = round(first * rate / self.fps)
                audio_output = round(self.frames * rate / self.fps)
                audio_end = audio_first + round((self.frames + count) * rate / self.fps) - audio_output
            frame_index = sample_index = 0
            end_frame = first + count
            for frame in source.decode(*streams):
                if isinstance(frame, av.VideoFrame):
                    if first <= frame_index < end_frame:
                        frame.pts = self.frames + frame_index - first
                        frame.time_base = Fraction(1, self.fps)
                        self.container.mux(self.video.encode(frame))
                    frame_index += 1
                else:
                    # The selected range can start or end inside an audio packet.
                    start = max(0, audio_first - sample_index)
                    end = min(frame.samples, audio_end - sample_index)
                    if start < end:
                        samples = resampler.resample(frame)[0].to_ndarray()
                        piece = av.AudioFrame.from_ndarray(samples[:, start:end].copy(), format="fltp",
                                                            layout=self.audio.layout.name)
                        piece.sample_rate = rate
                        piece.pts = audio_output + sample_index + start - audio_first
                        piece.time_base = Fraction(1, rate)
                        self._mux_audio(piece)
                    sample_index += frame.samples
                if frame_index >= end_frame and (self.audio is None or sample_index >= audio_end):
                    break
            if frame_index < end_frame:
                raise ValueError("The source ended before the selected movie range.")
        self.frames += count

    def _mux_audio(self, frame):
        # Keep the fragmented track on the same zero-based clock as the video.
        for packet in self.audio.encode(frame):
            if packet.pts >= 0:
                self.container.mux(packet)

    def close(self):
        if self.container is None:
            return
        try:
            self.container.mux(self.video.encode(None))
            if self.audio is not None:
                self._mux_audio(None)
        finally:
            container, self.container = self.container, None
            container.close()
