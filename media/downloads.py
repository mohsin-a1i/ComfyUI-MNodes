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
AUTO_SOURCE = "auto"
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


def _stream_options(url, headers=None, cookies_file=None, *, hls=False):
    if urlsplit(url).scheme not in ("http", "https"):
        return {}
    headers = (headers or {}) | _request_headers(url) | {"accept-encoding": "gzip, deflate"}
    options = dict(_HLS_OPTIONS) if hls or _is_hls(url) else {}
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


def stream_input(url, headers=None, cookies_file=None, *, hls=False):
    return [arg for name, value in _stream_options(url, headers, cookies_file, hls=hls).items()
            for arg in (f"-{name}", value)]


def _preview_rank(item):
    height = item.get("height") or 0
    # Prefer the largest rendition within the cap, or the smallest above it.
    return (0 < height <= PREVIEW_MAX_HEIGHT, bool(height),
            height if height <= PREVIEW_MAX_HEIGHT else -height)


def _has_audio(item):
    return item.get("acodec") not in (None, "none") or bool(item.get("has_audio"))


def _direct_audio(item, separate):
    return _has_audio(item) or (item.get("acodec") == "none" and separate is not None)


def _browser_files(source, data, formats):
    referer = _request_headers(source)["referer"]
    for item in formats:
        if not item.get("url") or item.get("protocol") not in ("http", "https"):
            continue
        headers = _stream_headers(data, item)
        if "origin" not in headers and headers.get("referer", "").rstrip("/") in ("", referer):
            yield item


def _direct_preview(formats, separate):
    # A plain video element needs a media file URL, not a streaming manifest.
    candidates = []
    for item in formats:
        if item.get("vcodec") == "none":
            continue
        codec = item.get("vcodec") or ""
        if not ((item.get("ext") == "mp4" and (not codec or codec.startswith(("avc1", "h264"))))
                or (item.get("ext") == "webm" and (not codec or codec.startswith(("vp8", "vp9", "vp09", "av01"))))):
            continue
        rank = (_direct_audio(item, separate), *_preview_rank(item), _has_audio(item), item.get("ext") == "mp4")
        candidates.append((rank, item))
    return max(candidates, key=lambda candidate: candidate[0])[1] if candidates else None


def _direct_preview_audio(formats):
    def rank(item):
        return (item["ext"] == "m4a", item.get("abr") or item.get("tbr") or 0)
    candidates = [item for item in formats if item.get("vcodec") == "none" and (
        (item.get("ext") == "m4a" and (item.get("acodec") or "").startswith(("mp4a", "aac"))) or
        (item.get("ext") == "webm" and item.get("acodec") in ("opus", "vorbis")))]
    return max(candidates, key=rank, default=None)


def _preview_options(url, data, videos):
    audio_only = [item for item in data.get("formats", []) if item.get("vcodec") == "none"]
    browser_files = list(_browser_files(url, data, [*videos, *audio_only]))
    separate = _direct_preview_audio(browser_files)
    direct = _direct_preview(browser_files, separate)
    options = {}
    if direct:
        options["playback"] = direct["url"]
        if _has_audio(direct) or direct.get("acodec") == "none":
            options["playback_has_audio"] = _direct_audio(direct, separate)
        if separate and not _has_audio(direct) and direct.get("acodec") == "none":
            options["playback_audio"] = separate["url"]

    hls = [item for item in videos if item.get("protocol") in _HLS_PROTOCOLS]
    audio_manifests = {item["manifest_url"] for item in audio_only if item.get("protocol") in _HLS_PROTOCOLS
                       and item.get("manifest_url")}

    def hls_rank(item):
        return (_has_audio(item) or item.get("manifest_url") in audio_manifests, *_preview_rank(item))

    if hls:
        stream = max(hls, key=hls_rank)
        options["hls"] = stream.get("manifest_url") or stream["url"]
        options["hls_rendition"] = stream["url"]
        options["hls_has_audio"] = hls_rank(stream)[0]
        options["prefer_hls"] = not direct or hls_rank(stream) > (_direct_audio(direct, separate), *_preview_rank(direct))

    if any(_has_audio(item) for item in [*videos, *audio_only]) or audio_manifests:
        options["has_audio"] = True
    elif not hls and all(item.get("acodec") == "none" for item in videos):
        options["has_audio"] = False
    return options


def _probe_video(item, headers, cookies_file):
    options = _stream_options(item["url"], headers, cookies_file, hls=item.get("protocol") in _HLS_PROTOCOLS)
    with av.open(item["url"], options=options, timeout=(15, 15)) as container:
        if not container.streams.video:
            raise ValueError("This URL has no video stream.")
        stream = container.streams.video[0]
        return dict(item, width=stream.width, height=stream.height, fps=float(stream.average_rate or 30),
                    duration=float(container.duration or 0) / av.time_base, has_audio=bool(container.streams.audio))


def _video_rank(item):
    return ((item.get("width") or 0) * (item.get("height") or 0), item.get("fps") or 0, item.get("tbr") or 0)


def _audio_rank(item):
    return (item.get("abr") or item.get("tbr") or 0, item.get("asr") or 0)


def _available_sources(formats, label):
    return [{"id": key, "label": f"{label(item)} [{key}]"} for key, item in formats.items()]


def _video_label(item):
    resolution = f"{item['width']} x {item['height']}" if item.get("width") and item.get("height") else "Video"
    return " · ".join(part for part in (resolution, f"{item['fps']:g} FPS" if item.get("fps") else "",
                                         item.get("vcodec", "")) if part)


def _audio_label(item):
    bitrate = item.get("abr") or item.get("tbr")
    language = item.get("format_note") or item.get("language")
    return " · ".join(part for part in (language, item.get("acodec") or "Audio",
                                         f"{bitrate:g} kbps" if bitrate else "") if part)


def _inspect_url(url, cookies_file):
    cookie = source_record(resolve_media(cookies_file)) if cookies_file else None
    key = (url, json.dumps(cookie, sort_keys=True))
    with _info_lock:
        if key in _info and time.monotonic() - _info[key][0] < 60:
            return _info[key][1]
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
    if _is_hls(url) or all(item.get("protocol") in _HLS_PROTOCOLS for item in formats):
        formats = [_probe_video(item, _stream_headers(data, item), cookies_file)
                   if not (item.get("width") and item.get("height")) else item for item in formats]
    selected = max(formats, key=_video_rank)
    if not all(selected.get(key) for key in ("width", "height", "fps")) or not (data.get("duration") or selected.get("duration")):
        selected = _probe_video(selected, _stream_headers(data, selected), cookies_file)
    formats = [selected if item["url"] == selected["url"] else item for item in formats]
    duration = data.get("duration") or selected.get("duration")
    if not duration:
        raise ValueError("This URL has no seekable video with a known duration.")
    selectable_protocols = ("http", "https", *_HLS_PROTOCOLS)
    videos = {str(item["format_id"]): item for item in sorted(formats, key=_video_rank, reverse=True)
              if item.get("protocol") in selectable_protocols and item.get("format_id") is not None}
    audios = {str(item["format_id"]): item for item in sorted(data.get("formats", []), key=_audio_rank, reverse=True)
              if item.get("protocol") in selectable_protocols and item.get("format_id") is not None
              and item.get("vcodec") == "none" and item.get("acodec") != "none" and item.get("url")}
    info = {"path": selected["url"],
            "duration": float(duration), "fps": selected["fps"],
            "width": selected["width"], "height": selected["height"], "headers": _stream_headers(data, selected),
            "hls_input": selected.get("protocol") in _HLS_PROTOCOLS,
            "video_sources": _available_sources(videos, _video_label),
            "audio_sources": _available_sources(audios, _audio_label)}
    info["fps"] = float(info["fps"])
    info.update(_preview_options(url, data, formats))
    common = {"http_headers": data.get("http_headers")}
    result = (info, selected, videos, audios, common)
    with _info_lock:
        _info[key] = (time.monotonic(), result)
        if len(_info) > 32:
            del _info[next(iter(_info))]
    return result


def select_source(choices, selection, default, kind):
    if selection == AUTO_SOURCE:
        return default
    if selection not in choices:
        raise ValueError(f"The selected {kind} source is unavailable. Choose another source or Auto.")
    return choices[selection]


def inspect_url(url, cookies_file="", video_source=AUTO_SOURCE):
    info, default, videos, _, data = _inspect_url(url, cookies_file)
    video = select_source(videos, video_source, default, "video")
    if video is default:
        return info.copy()
    headers = _stream_headers(data, video)
    if not all(video.get(key) for key in ("width", "height", "fps")):
        video = _probe_video(video, headers, cookies_file)
    return {**info, "path": video["url"], "headers": headers, "width": video["width"], "height": video["height"],
            "hls_input": video.get("protocol") in _HLS_PROTOCOLS,
            "fps": float(video["fps"]), "duration": float(video.get("duration") or info["duration"])}


def _access_denied(error):
    return re.search(r"\bHTTP(?: Error)? (?:401|403)\b|\b(?:401 Unauthorized|403 Forbidden)\b",
                     error, re.IGNORECASE) is not None


def _download_error(error, default):
    if _access_denied(error):
        return ("The video host denied ComfyUI access (HTTP 401 or 403). "
                "Use a source the host authorizes for download, or load a local copy.")
    return error.strip() or default


def _selected_streams(url, cookies_file, video_source, audio_source):
    _, default, videos, audios, data = _inspect_url(url, cookies_file)
    video = select_source(videos, video_source, default, "video")
    manifest = video.get("manifest_url")
    matching_audio = next((item for item in audios.values() if manifest and item.get("manifest_url") == manifest), None)
    fallback = None
    if not _has_audio(video):
        fallback = matching_audio
        if fallback is None and video.get("acodec") == "none":
            fallback = next(iter(audios.values()), None)
    audio = select_source(audios, audio_source, fallback, "audio")
    inputs = [(item["url"], _stream_headers(data, item), item.get("protocol") in _HLS_PROTOCOLS)
              for item in (video, audio) if item is not None]
    return inputs, ["-map", "0:v:0", "-map", "1:a:0" if audio else "0:a:0?"]


def _download_streams(inputs, mapping, start, end, cookies_file, target):
    args = []
    for url, headers, hls in inputs:
        args += [*stream_input(url, headers, cookies_file, hls=hls), "-ss", start, "-i", url]
    if end is not None:
        args += ["-t", end - start]
    codecs = ["-c:v", "ffv1", "-c:a", "flac"] if start or end is not None else ["-c", "copy"]
    run_ffmpeg([*args, *mapping, *codecs, target])


def download_video(url, start, end, cookies_file="", *, video_source=AUTO_SOURCE, audio_source=AUTO_SOURCE):
    if not url.lower().startswith(("http://", "https://")):
        raise ValueError("Use an HTTP or HTTPS video URL.")
    if start < 0 or (end is not None and end <= start):
        raise ValueError("The end time must be after the start time.")
    sources = [resolve_media(cookies_file)] if cookies_file else []
    selected = {name: choice for name, choice in (("video_source", video_source), ("audio_source", audio_source))
                if choice != AUTO_SOURCE}
    def write(target, workspace):
        if selected or _is_hls(url):
            try:
                if selected:
                    inputs, mapping = _selected_streams(url, cookies_file, video_source, audio_source)
                else:
                    # Keep the master playlist so FFmpeg can choose the video and audio.
                    inputs, mapping = [(url, None, True)], ["-sn", "-dn"]
                _download_streams(inputs, mapping, start, end, cookies_file, target)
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
                  "quality": DOWNLOAD_QUALITY, **selected})
