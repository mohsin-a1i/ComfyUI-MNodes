"""Real FFmpeg loader checks using tiny media; no browser or model execution."""

import json
from pathlib import Path
import shutil
import types
from unittest.mock import patch

from support import MediaTestCase
import av
from PIL import Image, ImageOps
import torch

from mnodes_test.media.cache import get_cache
from mnodes_test.media.downloads import _preview_options, download_video, inspect_url
from mnodes_test.media.ffmpeg import run_ffmpeg
from mnodes_test.media.image import image_info, image_pixels, image_source, prepare_image
from mnodes_test.media.ingest import ingest_video
from mnodes_test.media.video import inspect_source, output_frame_file, prepare_video, video_details
from mnodes_test.video.nodes import MNodesLoadVideo
from mnodes_test.image.nodes import MNodesImageToTensor, MNodesLoadImage
from mnodes_test.workflow.cache import WorkflowCache


class LoaderTests(MediaTestCase):
    def test_file_backed_image_converts_to_native_rgb_batch(self):
        source = self.root / "input/source.png"
        Image.new("RGBA", (64, 32), (255, 128, 0, 255)).save(source)
        image, width, height = MNodesLoadImage.execute(str(source), 0, 0, .5, 1)[:3]
        result = MNodesImageToTensor.execute(image)[0]
        self.assertEqual(result.shape, (1, height, width, 3))
        self.assertEqual((width, height, result.dtype), (32, 32, torch.float32))
        torch.testing.assert_close(result[0, 0, 0], torch.tensor([1., 128 / 255, 0.]))

    def test_remote_preview_prefers_audible_formats(self):
        source = "https://example.com/watch"
        video = {"url": "https://cdn.example.com/video.mp4", "protocol": "https", "height": 720,
                 "ext": "mp4", "vcodec": "avc1", "acodec": "none"}
        audio = {"url": "https://cdn.example.com/audio.m4a", "protocol": "https", "ext": "m4a",
                 "vcodec": "none", "acodec": "mp4a.40.2"}
        muxed = {**video, "height": 360, "url": "https://cdn.example.com/combined.mp4", "acodec": "mp4a.40.2"}
        hls = {**video, "protocol": "m3u8_native", "url": "https://cdn.example.com/video.m3u8",
               "manifest_url": "https://cdn.example.com/master.m3u8"}
        hls_audio = {**audio, "protocol": "m3u8_native", "acodec": None, "manifest_url": hls["manifest_url"]}

        split = _preview_options(source, {"formats": [audio, hls_audio]}, [video, muxed, hls])
        self.assertEqual((split["playback"], split["playback_audio"]), (video["url"], audio["url"]))
        self.assertFalse(split["prefer_hls"])
        combined = _preview_options(source, {}, [video, muxed])
        self.assertEqual(combined["playback"], muxed["url"])
        self.assertNotIn("playback_audio", combined)
        adaptive = _preview_options(source, {"formats": [hls_audio]}, [video, hls])
        self.assertTrue(adaptive["prefer_hls"])
        self.assertEqual(adaptive["hls"], hls["manifest_url"])
        self.assertFalse(_preview_options(source, {}, [video])["has_audio"])

    def test_remote_output_choices_keep_the_playback_priority(self):
        source = "https://example.com/watch"
        low = {"format_id": "720", "url": "https://example.com/720.mp4", "protocol": "https",
               "width": 1280, "height": 720, "fps": 30, "ext": "mp4", "vcodec": "avc1", "acodec": "none"}
        high = {**low, "format_id": "1080", "url": "https://example.com/1080.mp4", "width": 1920, "height": 1080}
        audio = {"format_id": "en", "url": "https://example.com/en.m4a", "protocol": "https",
                 "language": "en", "ext": "m4a", "vcodec": "none", "acodec": "mp4a", "abr": 128}
        other_audio = {**audio, "format_id": "fr", "url": "https://example.com/fr.m4a", "language": "fr", "abr": 64}
        result = types.SimpleNamespace(returncode=0, stdout=json.dumps(
            {"duration": 4, "formats": [low, high, audio, other_audio]}))
        with patch("mnodes_test.media.downloads._info", {}), patch(
                "mnodes_test.media.downloads.subprocess.run", return_value=result), patch(
                "mnodes_test.media.downloads._binary", return_value="yt-dlp"):
            default = inspect_url(source)
            chosen = inspect_url(source, video_source="720")
            self.assertEqual((default["path"], chosen["path"]), (high["url"], low["url"]))
            self.assertEqual(default["playback"], chosen["playback"])
            self.assertEqual(chosen["playback_audio"], audio["url"])
            self.assertEqual([item["id"] for item in chosen["audio_sources"]], ["en", "fr"])
            with patch("mnodes_test.media.downloads.run_ffmpeg", side_effect=lambda args: args[-1].write_bytes(b"clip")) as run:
                download_video(source, 1, 2, video_source="720", audio_source="fr")
            args = run.call_args.args[0]
            self.assertEqual([args[i + 1] for i, arg in enumerate(args) if arg == "-i"], [low["url"], other_audio["url"]])
            self.assertIn("1:a:0", args)
            with self.assertRaisesRegex(ValueError, "selected video source"):
                inspect_url(source, video_source="missing")

    def test_local_multitrack_outputs_follow_native_combo_choices(self):
        source = self.root / "input/tracks.mkv"
        run_ffmpeg(["-f", "lavfi", "-i", "color=red:size=32x32:rate=24:duration=1",
                    "-f", "lavfi", "-i", "color=blue:size=64x32:rate=24:duration=1",
                    "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=8000:duration=1",
                    "-f", "lavfi", "-i", "sine=frequency=880:sample_rate=16000:duration=1",
                    "-map", "0:v", "-map", "1:v", "-map", "2:a", "-map", "3:a",
                    "-metadata:s:a:1", "language=fra", "-c:v", "ffv1", "-c:a", "flac", source])
        info = inspect_source(source)
        self.assertEqual([item["id"] for item in info["video_sources"]], ["0", "1"])
        self.assertIn("fra", info["audio_sources"][1]["label"])
        default = MNodesLoadVideo.execute(str(source), 0, 1, 0, 0, 1, 1)
        result = MNodesLoadVideo.execute(str(source), 0, 1, 0, 0, 1, 1, video_source="1", audio_source="1")
        self.assertEqual((default[5], result[5]), (32, 64))
        with av.open(result[1].path) as clip:
            self.assertEqual(len(clip.streams.video), 1)
            self.assertEqual([stream.sample_rate for stream in clip.streams.audio], [16000])
        for last in (False, True):
            preview = output_frame_file(source, 0, 1, (0, 0, 1, 1), end_frame=last, video_source="1")
            self.assertEqual(preview, Path(result[2 + last].path))
            with Image.open(preview) as image:
                red, _, blue = image.getpixel((0, 0))
                self.assertGreater(blue, red)

    def test_last_frame_matches_formatted_video_after_tail_seek(self):
        source = self.root / "input/source.mp4"
        frames = torch.arange(240).view(240, 1, 1, 1).expand(240, 32, 64, 3).float() / 240
        run_ffmpeg(["-i", ingest_video(frames, 60), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-bf", "3", source])
        for start, end in ((.137, 3.29), (0, 4), (1.125, 3.125)):
            with self.subTest(start=start, end=end):
                clip = prepare_video(source, start, end, (0, 0, 1, 1), format="minimax")
                for last in (False, True):
                    preview = output_frame_file(source, start, end, (0, 0, 1, 1), format="minimax", end_frame=last)
                    actual = output_frame_file(clip, 0, None, (0, 0, 1, 1), end_frame=last)
                    with Image.open(preview) as a, Image.open(actual) as b:
                        self.assertEqual(a.tobytes(), b.tobytes())

    def test_equivalent_image_crops_share_one_file(self):
        source = self.root / "input/source.png"
        Image.new("RGB", (64, 48)).save(source)
        first = prepare_image(str(source), (0.25, 0, 0.5, 1))[1]
        second = prepare_image(str(source), (0.25001, 0, 0.5, 1))[1]
        self.assertEqual(first, second)

    def test_minimax_converts_video_to_24_fps_and_counts_output_frames(self):
        source = self.root / "input/source.mkv"
        shutil.copy2(ingest_video(torch.zeros(60, 32, 64, 3), 60), source)
        original = MNodesLoadVideo.execute(str(source), 0, 1, 0, 0, 1, 1)
        converted = MNodesLoadVideo.execute(str(source), 0, 1, 0, 0, 1, 1, format="minimax")
        self.assertEqual(original[4], 60)
        self.assertEqual(converted[4], 24)
        self.assertEqual(inspect_source(converted[0].get_stream_source())["fps"], 24)

    def test_minimax_reuses_unchanged_24_fps_source_without_transcoding(self):
        source = self.root / "input/source.mkv"
        shutil.copy2(ingest_video(torch.zeros(24, 32, 64, 3), 24), source)
        def frames_only(args, **kwargs):
            self.assertNotIn("ffv1", args, "unchanged video was transcoded")
            return run_ffmpeg(args, **kwargs)
        with patch("mnodes_test.media.video.run_ffmpeg", side_effect=frames_only):
            output = MNodesLoadVideo.execute(str(source), 0, 1, 0, 0, 1, 1, format="minimax")
        self.assertEqual(Path(output[0].get_stream_source()), source)
        self.assertEqual(output[4], 24)
        entries = json.loads(get_cache().index_path.read_text())["entries"]
        self.assertFalse(any(entry["operation"] == "video-trim-crop" for entry in entries.values()))

    def test_ffmpeg_preserves_rgba_and_orients_images_before_cropping(self):
        rgba = torch.arange(64 * 32 * 4, dtype=torch.int32).remainder(256).to(torch.uint8).reshape(32, 64, 4)
        path = image_source(rgba[None].float() / 255)
        with Image.open(path) as saved:
            self.assertEqual(saved.mode, "RGBA")
            self.assertEqual(saved.tobytes(), rgba.numpy().tobytes())
        _, cropped = prepare_image(path, (.25, .25, .5, .5))
        with Image.open(cropped) as saved:
            self.assertEqual(saved.tobytes(), rgba[8:24, 16:48].contiguous().numpy().tobytes())
        source = self.root / "input/oriented.jpg"
        colors = Image.new("RGB", (64, 32), "red")
        colors.paste("blue", (32, 0, 64, 32))
        for orientation in range(1, 9):
            with self.subTest(orientation=orientation):
                exif = colors.getexif()
                exif[274] = orientation
                colors.save(source, exif=exif, quality=100, subsampling=0)
                with Image.open(source) as original:
                    expected = ImageOps.exif_transpose(original).convert("RGB")
                    actual = torch.from_numpy(image_pixels(source))
                    height, width = actual.shape[:2]
                    self.assertEqual((width, height), expected.size)
                    self.assertEqual(image_info(source), {"width": width, "height": height})
                    pixels = torch.frombuffer(bytearray(expected.tobytes()), dtype=torch.uint8).reshape(height, width, 3)
                    self.assertLessEqual((actual * 255 - pixels).abs().max().item(), 2)

    def test_preflight_keeps_only_the_crop_requested_by_the_incoming_workflow(self):
        source = self.root / "input/source.png"
        Image.new("RGB", (32, 32)).save(source)
        MNodesLoadImage.execute(str(source), 0, 0, 0.5, 1)
        MNodesLoadImage.execute(str(source), 0, 0, 1, 0.5)
        entries = json.loads(get_cache().index_path.read_text())["entries"]
        paths = {(entry["settings"]["crop_width"], entry["settings"]["crop_height"]): get_cache().root / entry["file"] for entry in entries.values()}
        prompt = {"1": {"class_type": "MNodesLoadImage", "inputs": {"source": str(source),
                  "crop_x": 0, "crop_y": 0, "crop_width": 0.5, "crop_height": 1}}}
        queue = types.SimpleNamespace(get_current_queue_volatile=lambda: ([(0, "incoming", prompt)], []))
        WorkflowCache(types.SimpleNamespace(prompt_queue=queue)).on_prompt_start("incoming")
        self.assertTrue(paths[(16, 32)].exists())
        self.assertFalse(paths[(32, 16)].exists())
        with patch("mnodes_test.media.image.run_ffmpeg", side_effect=AssertionError("crop was rebuilt")):
            self.assertEqual(prepare_image(str(source), (0, 0, 0.5, 1))[1], paths[(16, 32)])


    def test_trim_past_source_is_rejected_before_encoding(self):
        source = ingest_video(torch.zeros(5, 32, 32, 3), 24)
        with self.assertRaisesRegex(ValueError, "start time"):
            prepare_video(source, 1, 2, (0, 0, 1, 1))

    def test_ffv1_frame_count_is_exact_for_rounded_durations(self):
        source = ingest_video(torch.zeros(23, 32, 64, 3), 24)
        self.assertEqual(video_details(source), (23, 64, 32, False))

