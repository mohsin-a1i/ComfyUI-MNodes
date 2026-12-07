"""Real FFmpeg loader checks using tiny media; no browser or model execution."""

import json
from pathlib import Path
import shutil
import types
from unittest.mock import patch

from support import MediaTestCase
import av
from comfy_api.latest import InputImpl
from PIL import Image, ImageOps
import torch

from mnodes_test.media.cache import get_cache, reusable_files
from mnodes_test.media.downloads import _preview_options, download_video, inspect_url
from mnodes_test.media.ffmpeg import run_ffmpeg
from mnodes_test.media.image import image_info, image_pixels, image_source, prepare_image
from mnodes_test.media.ingest import ingest_video
from mnodes_test.media.paths import list_media
from mnodes_test.media.video import inspect_source, output_frame_file, prepare_video, video_details
from mnodes_test.video.nodes import MNodesLoadVideo, MNodesTensorBatchToVideo, MNodesVideoToTensorBatch
from mnodes_test.image.nodes import MNodesImageToTensor, MNodesLoadImage, MNodesTensorToImage
from mnodes_test.audio.nodes import MNodesLoadAudio
from mnodes_test.media.windows import sound_info
from mnodes_test.workflow.cache import WorkflowCache, loader_requests


class LoaderTests(MediaTestCase):
    def test_audio_suggestions_include_files_without_a_folder_prefix(self):
        for name in ("input/audio/Voice.WAV", "input/cache/voice-preview.wav",
                     "output/footage/Voiceover.mkv", "input/audio/notes.txt"):
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        self.assertEqual(list_media("voice", "audio"), ["input/audio/Voice.WAV", "output/footage/Voiceover.mkv"])
        self.assertIn("input/audio/Voice.WAV", list_media("", "audio"))
        self.assertEqual(list_media("input/audio/vo", "audio"), ["input/audio/Voice.WAV"])

    def test_load_audio_trims_selected_track_within_native_video_window(self):
        source = self.root / "input/tracks.mkv"
        run_ffmpeg(["-f", "lavfi", "-i", "color=size=32x32:rate=24:duration=1",
                    "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=8000:duration=1",
                    "-f", "lavfi", "-i", "sine=frequency=880:sample_rate=16000:duration=1",
                    "-map", "0:v", "-map", "1:a", "-map", "2:a", "-c:v", "ffv1", "-c:a", "flac", source])
        video = InputImpl.VideoFromFile(str(source), start_time=.25, duration=.5)
        audio, duration = MNodesLoadAudio.execute(video, .125, 2, 1)[:2]
        self.assertAlmostEqual(duration, .375)
        self.assertEqual(sound_info(audio)["sample_rate"], 16000)
        self.assertEqual(MNodesLoadAudio.execute(video, "00:00:00.125", "00:02", 1)[0], audio)
        numeric = {"source": str(source), "trim_start": .125, "trim_end": 2, "audio_stream": 1}
        timestamps = numeric | {"trim_start": "00:00:00.125", "trim_end": "00:02"}
        self.assertEqual(loader_requests("MNodesLoadAudio", numeric), loader_requests("MNodesLoadAudio", timestamps))
        self.assertEqual(MNodesLoadAudio.execute(audio, 0, 10, 0)[0], audio)

    def test_file_backed_image_converts_to_native_rgb_batch(self):
        source = self.root / "input/source.png"
        Image.new("RGBA", (64, 32), (255, 128, 0, 255)).save(source)
        image, width, height = MNodesLoadImage.execute(str(source), 0, 0, .5, 1)[:3]
        result = MNodesImageToTensor.execute(image)[0]
        self.assertEqual(result.shape, (1, height, width, 3))
        self.assertEqual((width, height, result.dtype), (32, 32, torch.float32))
        torch.testing.assert_close(result[0, 0, 0], torch.tensor([1., 128 / 255, 0.]))

    def test_tensor_to_image_keeps_alpha_and_rejects_an_image_batch(self):
        image = torch.tensor([1., 128 / 255, 0., 64 / 255]).expand(1, 32, 64, 4)
        backed = MNodesTensorToImage.execute(image)[0]
        with Image.open(backed.path) as saved:
            self.assertEqual(saved.getpixel((0, 0)), (255, 128, 0, 64))
        torch.testing.assert_close(MNodesImageToTensor.execute(backed)[0], image[..., :3])
        with self.assertRaisesRegex(ValueError, "one RGB or RGBA image"):
            MNodesTensorToImage.execute(image.expand(2, -1, -1, -1))

    def test_video_conversion_keeps_trim_audio_and_cache_lifetime(self):
        images = torch.linspace(0, 1, 4)[:, None, None, None].expand(4, 32, 64, 3)
        audio = {"waveform": torch.full((1, 1, 1000), 0.25), "sample_rate": 8000}
        inputs = {"images": ["1", 0], "fps": 20, "audio": ["2", 0]}
        prompt = {"1": {"class_type": "Frames", "inputs": {}}, "2": {"class_type": "Audio", "inputs": {}},
                  "3": {"class_type": "MNodesTensorBatchToVideo", "inputs": inputs}}
        with patch.object(MNodesTensorBatchToVideo, "hidden", types.SimpleNamespace(prompt=prompt, unique_id="3")):
            video = MNodesTensorBatchToVideo.execute(images, 20, audio)[0]
        path = Path(video.get_stream_source())
        queue = types.SimpleNamespace(get_current_queue_volatile=lambda: ([(0, "id", prompt)], []))
        cache = WorkflowCache(types.SimpleNamespace(prompt_queue=queue))
        cache.on_prompt_start("id")
        self.addCleanup(cache.on_prompt_end, "id")
        self.assertTrue(path.is_file())
        trimmed = video.as_trimmed(start_time=0.05, duration=0.1)
        frames, sound, fps = MNodesVideoToTensorBatch.execute(trimmed)[:3]
        self.assertEqual(fps, 20)
        torch.testing.assert_close(frames, images[1:3], rtol=0, atol=4 / 65535)
        self.assertEqual(sound["sample_rate"], 8000)
        self.assertEqual(sound["waveform"].shape, (1, 1, 800))
        silent = MNodesTensorBatchToVideo.execute(images, 30000 / 1001)[0]
        frames, sound, fps = MNodesVideoToTensorBatch.execute(silent)[:3]
        self.assertEqual(len(frames), len(images))
        self.assertIsNone(sound)
        self.assertAlmostEqual(fps, 30000 / 1001)

    def test_native_timestamp_text_and_legacy_seconds_share_video_cache(self):
        source = self.root / "input/timing.mkv"
        run_ffmpeg(["-f", "lavfi", "-i", "color=red:size=32x32:rate=24:duration=2", "-c:v", "ffv1", source])
        args = (0, 0, 1, 1)
        legacy = MNodesLoadVideo.execute(str(source), 0.5, 1.5, *args)
        formatted = MNodesLoadVideo.execute(str(source), "00:00.5", "00:00:01.500", *args)
        self.assertEqual(formatted[0].get_stream_source(), legacy[0].get_stream_source())
        def from_prompt(start, end):
            return loader_requests("MNodesLoadVideo", {"source": str(source), "trim_start": start, "trim_end": end})
        self.assertEqual(from_prompt(2073, 5673), from_prompt("34:33", "1:34:33"))
        with self.assertRaisesRegex(ValueError, "trim time"):
            MNodesLoadVideo.execute(str(source), "1:60", "00:02", *args)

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
        youtube_stream = {**hls, "url": "https://manifest.googlevideo.com/720p.m3u8", "acodec": "mp4a",
                          "manifest_url": "https://manifest.googlevideo.com/master.m3u8"}
        youtube = _preview_options(source, {"formats": [audio]}, [video, youtube_stream])
        self.assertTrue(youtube["prefer_hls"])
        self.assertTrue(youtube["hls_has_audio"])
        self.assertEqual(youtube["hls"], youtube_stream["url"])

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
                "mnodes_test.media.downloads.run_media_process", return_value=result), patch(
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

    def test_youtube_sign_in_error_and_node_runtime(self):
        cookies = self.root / "input/test cookies.txt"
        cookies.write_text("# Netscape HTTP Cookie File\n")
        result = types.SimpleNamespace(returncode=1, stderr=b"WARNING: [youtube] No title found\n"
                                       b"ERROR: [youtube] video: Sign in to confirm you're not a bot.")
        with patch("mnodes_test.media.downloads._binary", return_value="yt-dlp"), patch(
                "mnodes_test.media.downloads.shutil.which", return_value="node"), patch(
                "mnodes_test.media.downloads.run_media_process", return_value=result) as run:
            with self.assertRaisesRegex(ValueError, "YouTube requires sign-in.*cookies_file"):
                inspect_url("https://www.youtube.com/watch?v=youtube-auth-test", "input/test cookies.txt")
        args = run.call_args.args[0]
        self.assertEqual(args[args.index("--js-runtimes") + 1], "node")
        self.assertEqual(args[args.index("--cookies") + 1], str(cookies))
        self.assertEqual(list(get_cache().root.glob("work-*")), [])

    def test_video_cache_ignores_cookie_changes(self):
        source = "https://example.test/cookie-refresh"
        cookies = self.root / "input/cookies.txt"
        cookies.write_text("# Netscape HTTP Cookie File\n")
        data = {"url": source + ".mp4", "protocol": "https", "duration": 2, "width": 64,
                "height": 32, "fps": 24, "vcodec": "h264", "acodec": "aac"}

        def ytdlp(args, **kwargs):
            self.assertEqual(args[args.index("--cookies") + 1], str(cookies))
            if "--skip-download" in args:
                cookies.write_text("# Netscape HTTP Cookie File\n# Updated by inspection\n")
                return types.SimpleNamespace(returncode=0, stdout=json.dumps(data))
            cookies.write_text("# Netscape HTTP Cookie File\n# Updated by download\n")
            Path(args[args.index("-o") + 1].replace("%(ext)s", "mkv")).write_bytes(b"clip")
            return types.SimpleNamespace(returncode=0)

        with patch("mnodes_test.media.downloads._info", {}), patch(
                "mnodes_test.media.downloads._binary", return_value="yt-dlp"), patch(
                "mnodes_test.media.downloads.run_media_process", side_effect=ytdlp) as run:
            info = inspect_url(source, str(cookies))
            downloaded = download_video(source, 0, 1, str(cookies))
            self.assertTrue(downloaded.path.name.startswith("source-video"))
            cookies.write_text("# Netscape HTTP Cookie File\n# New session\n")
            self.assertEqual(inspect_url(source, str(cookies)), info)
            self.assertEqual(download_video(source, 0, 1, str(cookies)), downloaded)
            self.assertEqual(download_video(source, 0, 1), downloaded)
            self.assertEqual(run.call_count, 2)
        entry = json.loads(get_cache().index_path.read_text())["entries"][downloaded.key]
        self.assertEqual(entry["sources"], [])
        self.assertEqual(loader_requests("MNodesLoadVideo", {"source": source, "cookies_file": str(cookies)}),
                         loader_requests("MNodesLoadVideo", {"source": source}))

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
        with av.open(str(result[1].path)) as clip:
            self.assertEqual(len(clip.streams.video), 1)
            self.assertEqual([stream.sample_rate for stream in clip.streams.audio], [16000])
        for last in (False, True):
            preview = output_frame_file(source, 0, 1, (0, 0, 1, 1), end_frame=last,
                                        cookies_file="input/unused-cookies.txt", video_source="1")
            self.assertTrue(preview.path.name.startswith("source-video-last-frame" if last else "source-video-first-frame"))
            self.assertEqual(preview, result[2 + last].path)
            with Image.open(preview) as image:
                red, _, blue = image.getpixel((0, 0))
                self.assertGreater(blue, red)

    def test_remote_thumbnails_and_outputs_share_stream_frames(self):
        source = "https://example.test/watch"
        stream = "https://example.test/selected.mp4"
        cookies = self.root / "input/cookies.txt"
        cookies.write_text("# Netscape HTTP Cookie File\n")
        downloaded = ingest_video(torch.zeros(24, 32, 64, 3), 24)
        info = {"path": stream, "width": 64, "height": 32, "fps": 60, "duration": 10}

        def extract(args, **kwargs):
            self.assertEqual(args[args.index("-i") + 1], stream)
            self.assertIn("fps=24", args[args.index("-vf") + 1])
            Image.new("RGB", (64, 32)).save(args[-1])

        with patch("mnodes_test.media.video.inspect_url", return_value=info) as inspect_url, patch(
                "mnodes_test.media.video.run_ffmpeg", side_effect=extract) as ffmpeg, patch(
                "mnodes_test.video.nodes.download_video", return_value=downloaded):
            preview_inputs = {"source": source, "trim_start": 2.083, "trim_end": 3.083,
                              "format": "minimax", "video_source": "selected"}
            with reusable_files(loader_requests("MNodesLoadVideo", preview_inputs)):
                thumbs = [output_frame_file(source, 2.083, 3.083, (0, 0, 1, 1), format="minimax",
                                            end_frame=last, cookies_file=str(cookies), video_source="selected")
                          for last in (False, True)]
            cookies.write_text("# Netscape HTTP Cookie File\n# New session\n")
            exact_inputs = preview_inputs | {"trim_start": 50 / 24, "trim_end": 74 / 24}
            get_cache().cleanup(set(loader_requests("MNodesLoadVideo", exact_inputs).values()), [downloaded.path])
            inspect_url.side_effect = ValueError("Cannot inspect stream again")
            output = MNodesLoadVideo.execute(source, 50 / 24, 74 / 24, 0, 0, 1, 1, str(cookies),
                                             format="minimax", video_source="selected")

        self.assertEqual(inspect_url.call_count, 2)
        self.assertEqual(ffmpeg.call_count, 2)
        self.assertEqual([output[2].path, output[3].path], thumbs)

    def test_workflow_frames_fall_back_to_the_downloaded_video(self):
        source = "https://example.test/download-only"
        downloaded = ingest_video(torch.zeros(24, 32, 64, 3), 24)
        with patch("mnodes_test.video.nodes.download_video", return_value=downloaded) as download, patch(
                "mnodes_test.media.video.inspect_url", side_effect=ValueError("Cannot inspect stream")):
            output = MNodesLoadVideo.execute(source, 0, 1, 0, 0, 1, 1)
        download.assert_called_once()
        self.assertEqual(output[4], 24)
        self.assertTrue(all(Path(output[index].path).is_file() for index in (2, 3)))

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
            self.assertEqual(prepare_image(str(source), (0, 0, 0.5, 1))[1].path, paths[(16, 32)])


    def test_trim_past_source_is_rejected_before_encoding(self):
        source = ingest_video(torch.zeros(5, 32, 32, 3), 24)
        with self.assertRaisesRegex(ValueError, "start time"):
            prepare_video(source, 1, 2, (0, 0, 1, 1))

    def test_ffv1_frame_count_is_exact_for_rounded_durations(self):
        source = ingest_video(torch.zeros(23, 32, 64, 3), 24)
        self.assertEqual(video_details(source), (23, 64, 32, False))

