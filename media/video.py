"""File-backed video preparation and frame extraction."""

import av

from .cache import get_cache
from .downloads import inspect_url, stream_input
from .ffmpeg import geometry_filters, run_ffmpeg
from .geometry import geometry
from .paths import resolve_media


def inspect_source(source, cookies_file=""):
    if str(source).lower().startswith(("http://", "https://")):
        return inspect_url(str(source), cookies_file)
    path = resolve_media(source)
    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError("The source has no video stream.")
        stream = container.streams.video[0]
        duration = float(stream.duration * stream.time_base) if stream.duration else float((container.duration or 0) / av.time_base)
        return {"path": str(path), "duration": duration, "fps": float(stream.average_rate or 30),
                "width": stream.width, "height": stream.height, "has_audio": bool(container.streams.audio)}


def _boundary_frame(info, identity, start, end, size, fps, end_frame, cookies_file, cancelled):
    remote = info["path"].startswith(("http://", "https://"))
    def write(target, workspace):
        # Decode only a short tail for the last frame. Preserve the trim-relative FPS phase.
        seek = max(start, end - max(1, 2 / info["fps"])) if end_frame else start
        filters = [f"setpts=PTS+({seek-start})/TB", *geometry_filters(size), *([f"fps={fps}"] if fps is not None else [])]
        args = ["-threads", "2", "-filter_threads", "1", "-ss", str(seek), "-t", str(end-seek),
                *stream_input(info["path"], info.get("headers"), cookies_file), "-i", info["path"], "-map", "0:v:0", "-an",
                "-vf", ",".join(filters), "-fps_mode", "passthrough"]
        # Updating one pending PNG keeps memory bounded even for variable-rate sources.
        args += ["-update", "1"] if end_frame else ["-frames:v", "1"]
        run_ffmpeg([*args, target], cancelled=cancelled)
    return get_cache().build("video-frame", ".png", write,
        sources=([resolve_media(cookies_file)] if cookies_file else []) + ([] if remote else [resolve_media(info["path"])]),
        settings={"source": identity if remote else None, "start": float(start), "end": float(end),
                  "geometry": size, "fps": fps, "boundary": "last" if end_frame else "first"})


def prepare_video(source, start, end, crop, megapixels=0, format="none"):
    path = resolve_media(source)
    if start < 0 or (end is not None and end <= start):
        raise ValueError("The end time must be after the start time.")
    details = inspect_source(path)
    if start >= details["duration"]:
        raise ValueError("The start time must be within the video duration.")
    if end is not None and end >= details["duration"]:
        end = None
    size = geometry(details["width"], details["height"], crop, megapixels, format, video=True)
    target_fps = 24 if format == "minimax" else None
    change_fps = target_fps is not None and details["fps"] != target_fps
    if start == 0 and end is None and not change_fps and size["left"] == size["top"] == 0 and (size["width"], size["height"]) == (details["width"], details["height"]):
        return path
    def write(target, workspace):
        args = ["-ss", str(start), "-i", str(path)]
        if end is not None:
            args += ["-t", str(end - start)]
        filters = geometry_filters(size)
        if change_fps:
            filters.append(f"fps={target_fps}")
        args += ["-vf", ",".join(filters), "-c:v", "ffv1", "-c:a", "flac", "-frame_size:a", "4096", target]
        run_ffmpeg(args)
    return get_cache().build("video-trim-crop", ".mkv", write, sources=[path],
        settings={"start": float(start), "end": float(end) if end is not None else None, "geometry": size,
                  "fps": target_fps})


def output_frame_file(source, start, end, crop, megapixels=0, format="none", end_frame=False, cookies_file="", cancelled=None):
    info = inspect_source(source, cookies_file)
    end = min(info["duration"], end if end is not None else info["duration"])
    if start < 0 or start >= end:
        raise ValueError("The end time must be after the start time.")
    size = geometry(info["width"], info["height"], crop, megapixels, format, video=True)
    fps = 24 if format == "minimax" and info["fps"] != 24 else None
    return _boundary_frame(info, str(source), start, end, size, fps, end_frame, cookies_file, cancelled)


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

