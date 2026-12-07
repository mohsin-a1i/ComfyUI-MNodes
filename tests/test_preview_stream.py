"""Check the same-origin YouTube preview relay without accessing a video host."""

from contextlib import asynccontextmanager
from types import SimpleNamespace
import unittest
from urllib.parse import urljoin

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

import support
from mnodes_test.media.preview_stream import PREVIEW_STREAM_ROUTE, preview_stream_url, register_preview_stream


class PreviewStreamTests(unittest.IsolatedAsyncioTestCase):
    async def test_playlist_rewrites_signed_segments_and_forwards_ranges(self):
        master = "https://manifest.googlevideo.com/preview/index.m3u8"
        segment = "https://example.googlevideo.com/segment?sig%3Dx%2Bz"
        playlist = f'#EXTM3U\n#EXT-X-MAP:URI="init.mp4"\n#EXTINF:6,\n{segment}\n'.encode()
        requests = []

        @asynccontextmanager
        async def fetch(method, url, *, headers, allow_redirects, timeout):
            requests.append((method, str(url), headers))
            self.assertFalse(allow_redirects)
            if str(url) == master:
                media = (200, "application/vnd.apple.mpegurl", {}, playlist)
            else:
                self.assertEqual(str(url), segment)
                self.assertEqual(headers["range"], "bytes=0-3")
                media = (206, "video/mp2t", {"Content-Range": "bytes 0-3/6"}, b"data")
            status, content_type, headers, body = media

            async def iter_chunked(size):
                yield body

            yield SimpleNamespace(status=status, content_type=content_type, headers=headers,
                                  content=SimpleNamespace(iter_chunked=iter_chunked))

        routes = web.RouteTableDef()
        register_preview_stream(SimpleNamespace(routes=routes, client_session=SimpleNamespace(request=fetch)))
        app = web.Application()
        app.add_routes(routes)
        async with TestClient(TestServer(app)) as client:
            path = preview_stream_url(master)
            response = await client.get(path)
            self.assertEqual(response.status, 200)
            rewritten = (await response.text()).splitlines()
            self.assertIn('URI="?url=', rewritten[1])
            self.assertNotIn("https://", rewritten[-1])
            segment_request = urljoin(path, rewritten[-1])
            async with client.get(segment_request, headers={"Range": "bytes=0-3"}) as data:
                self.assertEqual((data.status, data.headers["Content-Range"], await data.read()),
                                 (206, "bytes 0-3/6", b"data"))
            async with client.get(PREVIEW_STREAM_ROUTE, params={"url": master}) as invalid:
                self.assertEqual(invalid.status, 403)
            async with client.get(PREVIEW_STREAM_ROUTE, params={"url": "http://127.0.0.1"}) as invalid:
                self.assertEqual(invalid.status, 403)
        self.assertEqual(len(requests), 2)
