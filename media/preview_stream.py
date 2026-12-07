"""Relay signed YouTube preview streams through the ComfyUI origin."""

import asyncio
import hmac
import re
import secrets
from urllib.parse import urlencode, urljoin

from aiohttp import ClientError, ClientTimeout, web
from yarl import URL

from .downloads import _request_headers, is_googlevideo_url


PREVIEW_STREAM_ROUTE = "/mnodes/media/preview-stream"
_PLAYLIST_TYPES = {"application/vnd.apple.mpegurl", "application/x-mpegurl"}
_PLAYLIST_LIMIT = 8 * 1024 * 1024
_URI = re.compile(r'\bURI="([^"]+)"')
_SECRET = secrets.token_bytes(32)
_TIMEOUT = ClientTimeout(total=None, connect=10, sock_read=15)


def _signature(url):
    return hmac.digest(_SECRET, url.encode(), "sha256").hex()


def _stream_query(url):
    return "?" + urlencode({"url": url, "sig": _signature(url)})


def preview_stream_url(url):
    if not is_googlevideo_url(url):
        return url
    return PREVIEW_STREAM_ROUTE + _stream_query(url)


def _playlist_reference(base, path):
    url = urljoin(base, path)
    if not is_googlevideo_url(url):
        raise web.HTTPBadGateway(text="The YouTube playlist points outside its media host.")
    # A query-only reference preserves the route prefix of the incoming request.
    return _stream_query(url)


def _rewrite_playlist(playlist, base):
    lines = []
    for line in playlist.splitlines():
        if line.startswith("#"):
            line = _URI.sub(lambda match: f'URI="{_playlist_reference(base, match[1])}"', line)
        elif line:
            line = _playlist_reference(base, line)
        lines.append(line)
    return "\n".join(lines) + "\n"


def register_preview_stream(server):
    @server.routes.get(PREVIEW_STREAM_ROUTE)
    async def stream(request):
        url = request.query.get("url", "")
        if not is_googlevideo_url(url) or not hmac.compare_digest(
            request.query.get("sig", "").encode(), _signature(url).encode()
        ):
            raise web.HTTPForbidden()

        headers = _request_headers(url) | {"accept-encoding": "identity"}
        if "Range" in request.headers:
            headers["range"] = request.headers["Range"]
        response = None
        try:
            async with server.client_session.request(request.method, URL(url, encoded=True), headers=headers,
                                                     allow_redirects=False, timeout=_TIMEOUT) as upstream:
                if upstream.status in (301, 302, 303, 307, 308):
                    location = upstream.headers.get("Location")
                    if location:
                        return web.Response(status=upstream.status,
                                            headers={"Location": _playlist_reference(url, location),
                                                     "Cache-Control": "no-store"})
                if upstream.status not in (200, 206):
                    return web.Response(status=upstream.status, headers={"Cache-Control": "no-store"})

                content_type = upstream.content_type.lower()
                if content_type in _PLAYLIST_TYPES:
                    playlist = bytearray()
                    async for chunk in upstream.content.iter_chunked(65536):
                        playlist.extend(chunk)
                        if len(playlist) > _PLAYLIST_LIMIT:
                            raise web.HTTPBadGateway(text="The YouTube playlist exceeds the preview size limit.")
                    return web.Response(text=_rewrite_playlist(playlist.decode("utf-8-sig"), url),
                                        content_type="application/vnd.apple.mpegurl",
                                        headers={"Cache-Control": "no-store"})

                if not (content_type.startswith(("video/", "audio/")) or content_type == "application/octet-stream"):
                    raise web.HTTPBadGateway(text="The YouTube source returned an unexpected media type.")
                outgoing = {name: upstream.headers[name] for name in ("Accept-Ranges", "Content-Range")
                            if name in upstream.headers}
                if "Content-Length" in upstream.headers and "Content-Encoding" not in upstream.headers:
                    outgoing["Content-Length"] = upstream.headers["Content-Length"]
                outgoing.update({"Content-Type": content_type, "Cache-Control": "no-store",
                                 "X-Content-Type-Options": "nosniff"})
                response = web.StreamResponse(status=upstream.status, headers=outgoing)
                await response.prepare(request)
                async for chunk in upstream.content.iter_chunked(65536):
                    await response.write(chunk)
                return response
        except (ClientError, OSError, asyncio.TimeoutError, UnicodeError):
            if response is None:
                raise web.HTTPBadGateway(text="Could not read the YouTube preview stream.") from None
            if request.transport is not None:
                request.transport.close()
            return response
