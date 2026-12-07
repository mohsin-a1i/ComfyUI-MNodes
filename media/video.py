"""File-backed video preparation and frame extraction."""

import math
import re

import av

from .cache import FileKey, get_cache
from .downloads import AUTO_SOURCE, inspect_url, select_source, stream_input
from .ffmpeg import geometry_filters, run_ffmpeg
from .geometry import geometry
from .paths import resolve_media


def parse_timestamp(value):
    """Accept native text timestamps and seconds from existing workflows."""
    try:
        text = value.strip() if isinstance(value, str) else value
        if isinstance(text, str) and ":" in text:
            if not re.fullmatch(r"(?:[0-9]+:){1,2}[0-9]+(?:\.[0-9]+)?", text):
                raise ValueError
            parts = [float(part) for part in text.split(":")]
            if any(part >= 60 for part in parts[1:]):
                raise ValueError
            seconds = 0
            for part in parts:
                seconds = seconds * 60 + part
        else:
            seconds = float(text)
        if math.isfinite(seconds) and seconds >= 0:
            return seconds
    except (TypeError, ValueError):
        pass
    raise ValueError("Use a nonnegative trim time in seconds, MM:SS, or HH:MM:SS.")


def _stream_sources(streams, describe):
    return [{"id": str(i), "label": " · ".join(filter(None, (
        f"Track {i + 1}", stream.metadata.get("title"), stream.metadata.get("language"), describe(stream),
    )))} for i, stream in enumerate(streams)]


def inspect_source(source, cookies_file="", video_source=AUTO_SOURCE):
    if str(source).lower().startswith(("http://", "https://")):
        return inspect_url(str(source), cookies_file, video_source)
    path = resolve_media(source)
    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError("The source has no video stream.")
        streams = container.streams.video
        index = select_source({str(i): i for i in range(len(streams))}, video_source, 0, "video")
        stream = streams[index]
        duration = float(stream.duration * stream.time_base) if stream.duration else float((container.duration or 0) / av.time_base)
        return {"path": str(path), "duration": duration, "fps": float(stream.average_rate or 30),
                "width": stream.width, "height": stream.height, "has_audio": bool(container.streams.audio),
                "video_index": index,
                "video_sources": _stream_sources(streams, lambda s: f"{s.width} x {s.height}"),
                "audio_sources": _stream_sources(container.streams.audio, lambda s: s.codec_context.name)}


def _boundary_frame(info, identity, start, end, size, fps, end_frame, cookies_file, cancelled, video_source):
    remote = info["path"].startswith(("http://", "https://"))
    def write(target):
        # Decode only a short tail for the last frame. Preserve the trim-relative FPS phase.
        seek = max(start, end - max(1, 2 / info["fps"])) if end_frame else start
        filters = [f"setpts=PTS+({seek-start})/TB", *geometry_filters(size), *([f"fps={fps}"] if fps is not None else [])]
        args = ["-threads", "2", "-filter_threads", "1", "-ss", str(seek), "-t", str(end-seek),
                *stream_input(info["path"], info.get("headers"), cookies_file, hls=info.get("hls_input", False)),
                "-i", info["path"], "-map", f"0:v:{info.get('video_index', 0)}", "-an",
                "-vf", ",".join(filters), "-fps_mode", "passthrough"]
        # Updating one pending PNG keeps memory bounded even for variable-rate sources.
        args += ["-update", "1"] if end_frame else ["-frames:v", "1"]
        run_ffmpeg([*args, target], cancelled=cancelled)
    sources = [] if remote else [resolve_media(info["path"])]
    return get_cache().build("video-frame", ".png", write, sources=sources,
        settings={"source": identity if remote else None, "start": float(start), "end": float(end),
                  "geometry": size, "fps": fps, "boundary": "last" if end_frame else "first",
                  **({"video_source": video_source} if video_source != AUTO_SOURCE else {})})


def prepare_video(source, start, end, crop, megapixels=0, format="none", *,
                  video_source=AUTO_SOURCE, audio_source=AUTO_SOURCE):
    path = resolve_media(source)
    if start < 0 or (end is not None and end <= start):
        raise ValueError("The end time must be after the start time.")
    details = inspect_source(path, video_source=video_source)
    audio_index = select_source({item["id"]: int(item["id"]) for item in details["audio_sources"]},
                                audio_source, 0, "audio")
    if start >= details["duration"]:
        raise ValueError("The start time must be within the video duration.")
    if end is not None and end >= details["duration"]:
        end = None
    size = geometry(details["width"], details["height"], crop, megapixels, format, video=True)
    target_fps = 24 if format == "minimax" else None
    change_fps = target_fps is not None and details["fps"] != target_fps
    filters = geometry_filters(size)
    if change_fps:
        filters.append(f"fps={target_fps}")
    unchanged = start == 0 and end is None and not change_fps and size["left"] == size["top"] == 0 and (
        size["width"], size["height"]) == (details["width"], details["height"])
    multiple_tracks = len(details["video_sources"]) > 1 or len(details["audio_sources"]) > 1
    if unchanged and not multiple_tracks:
        return source if isinstance(source, FileKey) else path
    def write(target):
        args = ["-ss", str(start), "-i", str(path)]
        if end is not None:
            args += ["-t", str(end - start)]
        args += ["-map", f"0:v:{details['video_index']}", "-map", f"0:a:{audio_index}?"]
        if unchanged:
            args += ["-c", "copy"]
        else:
            args += ["-vf", ",".join(filters), "-c:v", "ffv1", "-c:a", "flac", "-frame_size:a", "4096"]
        run_ffmpeg([*args, target])
    return get_cache().build("video-trim-crop", ".mkv", write, sources=[path],
        settings={"start": float(start), "end": float(end) if end is not None else None, "geometry": size,
                  "fps": target_fps,
                  **({"video_source": video_source, "audio_source": audio_source} if multiple_tracks else {})})


def output_frame_file(source, start, end, crop, megapixels=0, format="none", end_frame=False, cookies_file="", cancelled=None,
                      *, video_source=AUTO_SOURCE):
    identity = str(source)
    remote = identity.lower().startswith(("http://", "https://"))
    if remote:
        cached = get_cache().find_requested("video-frame", source=identity, boundary="last" if end_frame else "first")
        if cached:
            return cached
    else:
        cookies_file = ""
    info = inspect_source(source, cookies_file, video_source)
    if remote:
        rate = 24 if format == "minimax" else info["fps"]
        start = _rounded_frame_boundary(start, rate)
        if end is not None:
            end = _rounded_frame_boundary(end, rate)
    end = min(info["duration"], end if end is not None else info["duration"])
    if start < 0 or start >= end:
        raise ValueError("The end time must be after the start time.")
    size = geometry(info["width"], info["height"], crop, megapixels, format, video=True)
    fps = 24 if format == "minimax" and info["fps"] != 24 else None
    return _boundary_frame(info, identity, start, end, size, fps, end_frame, cookies_file, cancelled, video_source)


def _rounded_frame_boundary(seconds, fps):
    # Saved timestamps show milliseconds. Recover the exact frame boundary when within that precision.
    boundary = round(seconds * fps) / fps
    return boundary if abs(boundary - seconds) <= 0.000500001 else seconds


def video_details(path):
    path = resolve_media(path)
    with av.open(str(path)) as container:
        has_audio = bool(container.streams.audio)
        stream = container.streams.video[0]
        frame_count = stream.frames
        if not frame_count:
            # Our lossless intermediates have one FFV1 packet per frame. Count without decoding pixels.
            if stream.codec_context.name == "ffv1":
                frame_count = sum(1 for packet in container.demux(stream) if packet.size)
            else:
                frame_count = sum(1 for _ in container.decode(stream))
        return frame_count, stream.width, stream.height, has_audio

