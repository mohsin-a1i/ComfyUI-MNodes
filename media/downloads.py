"""Resolve remote video and download reusable sections at source quality."""

from http.cookiejar import MozillaCookieJar
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time
from urllib.parse import urlsplit

import av

from .cache import get_cache, source_record
from .ffmpeg import bundled_ffmpeg, run_ffmpeg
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

_USER_AGENT = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10.15; rv:160.0) Gecko/20100101 Firefox/160.0"
_HLS_PROTOCOLS = ("m3u8", "m3u8_native")
PREVIEW_MAX_HEIGHT = 720
DOWNLOAD_QUALITY = "highest-resolution"
_QUALITY_ARGS = ["--format-sort-force", "-S", "res,fps,tbr"]
_HLS_OPTIONS = {
    "protocol_whitelist": "http,https,tcp,tls,crypto",
    # Some hosts use .image for MPEG-TS segments.
    "allowed_segment_extensions": (
        "3gp,aac,avi,ac3,eac3,flac,mkv,m3u8,m4a,m4s,m4v,mpg,mov,mp2,mp3,mp4,mpeg,mpegts,"
        "ogg,ogv,oga,ts,vob,vtt,wav,webvtt,cmfv,cmfa,ec3,fmp4,html,image"
    ),
    "extension_picky": "0",
}


def _is_hls(url):
    return urlsplit(url).path.lower().endswith(".m3u8")


def _request_headers(url):
    parts = urlsplit(url)
    return {
        "user-agent": _USER_AGENT,
        "referer": f"{parts.scheme}://{parts.netloc.rsplit('@', 1)[-1]}",
        "accept": "*/*",
        "accept-language": "en-US,en;q=0.9",
        "sec-fetch-dest": "empty",
        "sec-fetch-mode": "cors",
        "sec-fetch-site": "same-origin",
    }


def _yt_dlp_headers(url):
    return [arg for name, value in _request_headers(url).items()
            for arg in ("--add-headers", f"{name}: {value}")]


def _stream_headers(data, selected):
    headers = {name.lower(): value for item in (data, selected)
               for name, value in (item.get("http_headers") or {}).items()}
    return {name: headers[name] for name in ("user-agent", "referer", "origin")
            if name in headers and not any(char in headers[name] for char in "\r\n")}


def _stream_options(url, headers=None, cookies_file=None):
    if urlsplit(url).scheme not in ("http", "https"):
        return {}
    headers = (headers or {}) | _request_headers(url) | {"accept-encoding": "gzip, deflate"}
    options = dict(_HLS_OPTIONS) if _is_hls(url) else {}
    options.update(rw_timeout="15000000", headers="".join(f"{name}: {value}\r\n" for name, value in headers.items()))
    if cookies_file:
        jar = MozillaCookieJar(str(resolve_media(cookies_file)))
        jar.load(ignore_discard=True)
        # Keep domain and path scoping when FFmpeg follows the playlist's segment URLs.
        cookies = "\n".join(f"{cookie.name}={cookie.value}; path={cookie.path}; domain={cookie.domain};"
                            + ("" if cookie.domain_specified else f" @hostonly={cookie.domain};")
                            + (" secure;" if cookie.secure else "") for cookie in jar)
        if cookies:
            options["cookies"] = cookies
    return options


def stream_input(url, headers=None, cookies_file=None):
    return [arg for name, value in _stream_options(url, headers, cookies_file).items()
            for arg in (f"-{name}", value)]


def _preview_rank(item):
    height = item.get("height") or 0
    # Prefer the largest rendition within the cap, or the smallest above it.
    return (0 < height <= PREVIEW_MAX_HEIGHT, bool(height),
            height if height <= PREVIEW_MAX_HEIGHT else -height,
            item.get("acodec") not in (None, "none"))


def _direct_preview(source, data, formats):
    # A plain video element needs a media file URL, not a streaming manifest.
    candidates = []
    base_referer = _request_headers(source)["referer"]
    for item in formats:
        url = item.get("url")
        if not url or item.get("protocol") not in ("http", "https") or item.get("vcodec") == "none":
            continue
        headers = _stream_headers(data, item)
        referer = headers.get("referer", "").rstrip("/")
        if "origin" in headers or referer not in ("", base_referer):
            continue
        codec = item.get("vcodec") or ""
        if not ((item.get("ext") == "mp4" and (not codec or codec.startswith(("avc1", "h264"))))
                or (item.get("ext") == "webm" and (not codec or codec.startswith(("vp8", "vp9", "vp09", "av01"))))):
            continue
        rank = (*_preview_rank(item), item.get("ext") == "mp4")
        candidates.append((rank, item))
    return max(candidates, key=lambda candidate: candidate[0])[1] if candidates else None


def inspect_url(url, cookies_file=""):
    cookie = source_record(resolve_media(cookies_file)) if cookies_file else None
    key = (url, json.dumps(cookie, sort_keys=True))
    with _info_lock:
        if key in _info and time.monotonic() - _info[key][0] < 60:
            return _info[key][1].copy()
    with get_cache().scratch("url-inspection") as workspace:
        result = subprocess.run([_binary(), "--no-playlist", "--no-cache-dir", "--dump-single-json", "--skip-download", *_QUALITY_ARGS,
                                 *_yt_dlp_headers(url), *_cookies(cookies_file, workspace), "--", url],
                                capture_output=True, timeout=60)
    if result.returncode:
        raise ValueError(_download_error(result.stderr.decode(errors="replace"), "Could not inspect URL."))
    data = json.loads(result.stdout)
    formats = [item for item in data.get("formats", []) if item.get("url") and item.get("vcodec") != "none"]
    if data.get("url") and data.get("vcodec") != "none":
        if not any(item["url"] == data["url"] for item in formats):
            formats.append(data)
    if not formats:
        raise ValueError("This URL has no video stream.")

    # yt-dlp gives us the rendition URLs. Probe only variants without declared dimensions.
    def probe(item):
        options = _stream_options(item["url"], _stream_headers(data, item), cookies_file)
        with av.open(item["url"], options=options, timeout=(15, 15)) as container:
            if not container.streams.video:
                raise ValueError("This URL has no video stream.")
            stream = container.streams.video[0]
            return dict(item, width=stream.width, height=stream.height, fps=float(stream.average_rate or 30),
                        duration=float(container.duration or 0) / av.time_base)

    if _is_hls(url) or all(item.get("protocol") in _HLS_PROTOCOLS for item in formats):
        formats = [probe(item) if not (item.get("width") and item.get("height")) else item for item in formats]
    selected = max(formats, key=lambda item: (
        (item.get("width") or 0) * (item.get("height") or 0), item.get("fps") or 0, item.get("tbr") or 0))
    if not all(selected.get(key) for key in ("width", "height", "fps")) or not (data.get("duration") or selected.get("duration")):
        selected = probe(selected)
    formats = [selected if item["url"] == selected["url"] else item for item in formats]
    duration = data.get("duration") or selected.get("duration")
    if not duration:
        raise ValueError("This URL has no seekable video with a known duration.")
    info = {"path": selected["url"],
            "duration": float(duration), "fps": selected["fps"],
            "width": selected["width"], "height": selected["height"], "headers": _stream_headers(data, selected)}
    info["fps"] = float(info["fps"])
    direct_preview = _direct_preview(url, data, formats)
    hls = [item for item in formats if item.get("protocol") in _HLS_PROTOCOLS]
    if hls:
        browser_stream = max(hls, key=_preview_rank)
        info["hls"] = browser_stream.get("manifest_url") or browser_stream["url"]
        info["hls_rendition"] = browser_stream["url"]
    if direct_preview and (not hls or _preview_rank(direct_preview) >= _preview_rank(browser_stream)):
        info["playback"] = direct_preview["url"]
    with _info_lock:
        _info[key] = (time.monotonic(), info)
        if len(_info) > 32:
            del _info[next(iter(_info))]
    return info.copy()


def _access_denied(error):
    return re.search(r"\bHTTP(?: Error)? (?:401|403)\b|\b(?:401 Unauthorized|403 Forbidden)\b",
                     error, re.IGNORECASE) is not None


def _download_error(error, default):
    if _access_denied(error):
        return ("The video host denied ComfyUI access (HTTP 401 or 403). "
                "Use a source the host authorizes for download, or load a local copy.")
    return error.strip() or default


def download_video(url, start, end, cookies_file=""):
    if not url.lower().startswith(("http://", "https://")):
        raise ValueError("Use an HTTP or HTTPS video URL.")
    if start < 0 or (end is not None and end <= start):
        raise ValueError("The end time must be after the start time.")
    sources = [resolve_media(cookies_file)] if cookies_file else []
    def write(target, workspace):
        if _is_hls(url):
            trimmed = bool(start or end is not None)
            duration = ["-t", str(end - start)] if end is not None else []
            codecs = ["-c:v", "ffv1", "-c:a", "flac"] if trimmed else ["-c", "copy"]
            try:
                # Keep the master playlist so FFmpeg can see its alternate audio.
                # Automatic stream selection chooses the largest video rendition.
                run_ffmpeg([*stream_input(url, cookies_file=cookies_file), "-ss", start, "-i", url,
                            *duration, "-sn", "-dn", *codecs, target])
            except ValueError as error:
                raise ValueError(_download_error(str(error), "Video download failed.")) from None
            return
        args = [_binary(), "--no-playlist", "--no-cache-dir", "--ffmpeg-location", bundled_ffmpeg(),
                *_QUALITY_ARGS, "-f", "bv*+ba/b",
                "--merge-output-format", "mkv", "--remux-video", "mkv", "-o", str(workspace / "video.%(ext)s")]
        if start or end is not None:
            args += ["--download-sections", f"*{start}-{end if end is not None else 'inf'}", "--force-keyframes-at-cuts"]
        result = subprocess.run([*args, *_yt_dlp_headers(url), *_cookies(cookies_file, workspace), "--", url],
                                capture_output=True)
        if result.returncode:
            raise ValueError(_download_error(result.stderr.decode(errors="replace"), "Video download failed."))
        files = list(workspace.glob("video.*"))
        if len(files) != 1:
            raise ValueError("Download did not produce one video file.")
        # yt-dlp already produced the requested container; publish it without another media copy.
        os.replace(files[0], target)
    return get_cache().build("download-video", ".mkv", write, sources=sources,
        settings={"url": url, "start": float(start), "end": float(end) if end is not None else None,
                  "quality": DOWNLOAD_QUALITY})
