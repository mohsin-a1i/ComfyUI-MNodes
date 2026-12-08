"""Local HTTP adapters for shared media services."""

import asyncio
import subprocess
import threading
from pathlib import Path

from aiohttp import web
import av

from .audio import prepare_audio_preview
from .cache import preview_writes, reusable_files
from .downloads import AUTO_SOURCE, PREVIEW_MAX_HEIGHT
from .geometry import geometry
from .image import image_info, image_preview
from .paths import list_media, resolve_media
from .preview_stream import preview_stream_url, register_preview_stream
from .video import inspect_source, output_frame_file
from .windows import sound_info
from ..workflow.cache import audio_preview_request, image_preview_requests, loader_requests


def register_routes(server):
    register_preview_stream(server)
    frame_slots = asyncio.Semaphore(1)
    frame_jobs = {}

    async def preview(function, request, slots):
        key = (request.path, request.query.get("preview_id", ""), request.query.get("end", "0"))
        cancelled = threading.Event()
        previous = frame_jobs.get(key)
        if previous is not None:
            previous.set()
        frame_jobs[key] = cancelled
        try:
            async with slots:
                if cancelled.is_set() or request.transport is None or request.transport.is_closing():
                    raise InterruptedError("Preview request cancelled.")
                task = asyncio.create_task(asyncio.to_thread(function, request.query, cancelled))
                try:
                    while not task.done():
                        await asyncio.wait({task}, timeout=.1)
                        if request.transport is None or request.transport.is_closing():
                            cancelled.set()
                    return await task
                finally:
                    cancelled.set()
                    # Keep the slot until a cancelled worker actually stops decoding.
                    if not task.done():
                        await asyncio.shield(task)
        finally:
            if frame_jobs.get(key) is cancelled:
                del frame_jobs[key]

    def settings(query):
        crop = tuple(float(query.get(name, default)) for name, default in
                     (("crop_x", 0), ("crop_y", 0), ("crop_width", 1), ("crop_height", 1)))
        return crop, float(query.get("megapixels") or 0), query.get("format") or "none"

    def route(path, file=False, slots=None):
        def register(function):
            async def handler(request):
                try:
                    result = await preview(function, request, slots) if slots else await asyncio.to_thread(function, request.query)
                    if file:
                        return web.FileResponse(resolve_media(result), headers={"Cache-Control": "no-store"})
                    return web.json_response(result)
                except InterruptedError:
                    return web.Response(status=499)
                except (ValueError, OSError, KeyError, IndexError, TypeError, av.FFmpegError, subprocess.SubprocessError) as error:
                    return web.json_response({"error": str(error)}, status=400)
            server.routes.get(path)(handler)
        return register

    @route("/mnodes/media/paths")
    def paths(query):
        return list_media(query.get("query", ""), query.get("kind", "video"))

    @route("/mnodes/media/geometry")
    def media_geometry(query):
        return geometry(int(query["width"]), int(query["height"]), *settings(query), video=query.get("kind") == "video")

    @route("/mnodes/media/video", file=True)
    def video(query):
        return resolve_media(query.get("file", ""))

    @server.routes.get("/mnodes/media/hls.js")
    async def hls_module(request):
        # Windows can report .mjs as text/plain, which browsers reject for modules.
        path = Path(__file__).resolve().parents[1] / "web" / "vendor" / "hls.min.mjs"
        return web.FileResponse(path, headers={"Content-Type": "application/javascript"})

    @route("/mnodes/media/video-info")
    def video_metadata(query):
        info = inspect_source(query.get("source", ""), query.get("cookies", ""), query.get("video_source", AUTO_SOURCE))
        return {"duration": info["duration"], "fps": info["fps"], "width": info["width"], "height": info["height"],
                **{field: preview_stream_url(info.get(field, "")) for field in ("playback", "playback_audio", "hls", "hls_rendition")},
                "playback_has_audio": info.get("playback_has_audio"),
                "has_audio": info.get("has_audio"), "hls_has_audio": info.get("hls_has_audio", False),
                "prefer_hls": info.get("prefer_hls", False),
                "video_sources": info["video_sources"], "audio_sources": info["audio_sources"],
                "preview_max_height": PREVIEW_MAX_HEIGHT}

    @route("/mnodes/media/video-frame", file=True, slots=frame_slots)
    def video_frame(query, cancelled):
        source = query.get("source", "")
        crop, megapixels, format = settings(query)
        inputs = {"source": source, "trim_start": float(query.get("trim_start", 0)), "trim_end": float(query["trim_end"]),
                  "cookies_file": query.get("cookies", ""), "megapixels": megapixels, "format": format,
                  "video_source": query.get("video_source", AUTO_SOURCE),
                  **dict(zip(("crop_x", "crop_y", "crop_width", "crop_height"), crop))}
        with preview_writes(), reusable_files(loader_requests("MNodesLoadVideo", inputs)):
            if source.lower().startswith(("http://", "https://")):
                info = inspect_source(source, inputs["cookies_file"], inputs["video_source"])
                if not (info.get("playback") or info.get("hls")):
                    raise ValueError("No browser-playable stream was found.")
            return output_frame_file(source, inputs["trim_start"], inputs["trim_end"], crop, megapixels, format,
                                     query.get("end") == "1", inputs["cookies_file"], cancelled,
                                     video_source=inputs["video_source"])

    @route("/mnodes/media/image-info")
    def image_metadata(query):
        return image_info(query.get("source", ""))

    @route("/mnodes/media/image-preview", file=True)
    def image_view(query):
        with preview_writes(), reusable_files(image_preview_requests(query.get("source", ""))):
            return image_preview(query.get("source", ""))

    @route("/mnodes/media/audio-info")
    def audio_metadata(query):
        return sound_info(query.get("source", ""), int(query.get("stream", 0)))

    @route("/mnodes/media/audio-preview", file=True)
    def audio_preview(query):
        source, stream = query.get("source", ""), int(query.get("stream", 0))
        with preview_writes(), reusable_files({"audio-trim": audio_preview_request(source, stream)}):
            return prepare_audio_preview(source, stream_index=stream)

