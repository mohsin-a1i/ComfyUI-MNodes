"""yt-dlp inspection and reusable section downloads."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time

import imageio_ffmpeg

from .cache import get_cache, source_record
from .paths import resolve_media


def _binary():
    bundled = Path(__file__).resolve().parents[1] / "bin" / "yt-dlp.exe"
    if os.name == "nt" and bundled.is_file():
        return str(bundled)
    binary = shutil.which("yt-dlp")
    if binary:
        return binary
    raise ValueError("Install yt-dlp to load URL videos.")


def _cookies(value, workspace):
    if not value:
        return []
    target = workspace / "cookies.txt"
    shutil.copyfile(resolve_media(value), target)
    return ["--cookies", str(target)]


_info = {}
_info_lock = threading.Lock()


def inspect_url(url, cookies_file=""):
    cookie = source_record(resolve_media(cookies_file)) if cookies_file else None
    key = (url, json.dumps(cookie, sort_keys=True))
    with _info_lock:
        if key in _info and time.monotonic() - _info[key][0] < 60:
            return _info[key][1].copy()
    with get_cache().scratch("url-inspection") as workspace:
        result = subprocess.run([_binary(), "--no-playlist", "--no-cache-dir", "--dump-single-json", "--skip-download",
                                 *_cookies(cookies_file, workspace), "--", url], capture_output=True, timeout=60)
    if result.returncode:
        raise ValueError(result.stderr.decode(errors="replace").strip() or "Could not inspect URL.")
    data = json.loads(result.stdout)
    formats = [item for item in data.get("formats", []) if item.get("url") and item.get("vcodec") not in (None, "none")]
    selected = formats[-1] if formats else {}
    direct = data.get("url") or selected.get("url")
    if not direct or not data.get("duration"):
        raise ValueError("This URL has no seekable video with a known duration.")
    info = {"path": direct, "duration": float(data["duration"]), "fps": float(data.get("fps") or 30),
            "width": data.get("width") or selected.get("width"), "height": data.get("height") or selected.get("height")}
    with _info_lock:
        _info[key] = (time.monotonic(), info)
        if len(_info) > 32:
            del _info[next(iter(_info))]
    return info.copy()


def download_video(url, start, end, cookies_file=""):
    if not url.lower().startswith(("http://", "https://")):
        raise ValueError("Use an HTTP or HTTPS video URL.")
    if start < 0 or (end is not None and end <= start):
        raise ValueError("The end time must be after the start time.")
    sources = [resolve_media(cookies_file)] if cookies_file else []
    def write(target, workspace):
        args = [_binary(), "--no-playlist", "--no-cache-dir", "--ffmpeg-location", imageio_ffmpeg.get_ffmpeg_exe(),
                "--merge-output-format", "mkv", "--remux-video", "mkv", "-o", str(workspace / "video.%(ext)s")]
        if start or end is not None:
            args += ["--download-sections", f"*{start}-{end if end is not None else 'inf'}", "--force-keyframes-at-cuts"]
        result = subprocess.run([*args, *_cookies(cookies_file, workspace), "--", url], capture_output=True)
        if result.returncode:
            raise ValueError(result.stderr.decode(errors="replace").strip() or "Video download failed.")
        files = list(workspace.glob("video.*"))
        if len(files) != 1:
            raise ValueError("Download did not produce one video file.")
        # yt-dlp already produced the requested container; publish it without another media copy.
        os.replace(files[0], target)
    return get_cache().build("download-video", ".mkv", write, sources=sources,
        settings={"url": url, "start": float(start), "end": float(end) if end is not None else None})
