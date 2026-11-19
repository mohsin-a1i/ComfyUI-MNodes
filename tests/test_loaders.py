"""Real FFmpeg loader checks using tiny media; no browser or model execution."""

import json
from pathlib import Path
import shutil
import types
from unittest.mock import patch

from support import MediaTestCase
from PIL import Image, ImageOps
import torch

from mnodes_test.media.audio import audio_file, audio_info, audio_waveform
from mnodes_test.media.cache import get_cache
from mnodes_test.media.ffmpeg import run_ffmpeg
from mnodes_test.media.image import image_info, image_source, image_tensor, prepare_image
from mnodes_test.media.ingest import ingest_audio, ingest_video
from mnodes_test.media.video import inspect_source, output_frame_file, prepare_video, video_details
from mnodes_test.video.nodes import MNodesLoadVideo
from mnodes_test.image.nodes import MNodesLoadImage
from mnodes_test.workflow.cache import WorkflowCache


class LoaderTests(MediaTestCase):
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

    def test_audio_playback_and_full_output_share_one_file(self):
        wave = {"waveform": torch.zeros(1, 1, 8000), "sample_rate": 8000}
        original = ingest_audio(wave)
        self.assertEqual(audio_file(original), original)
        source = self.root / "input/source.mka"
        run_ffmpeg(["-i", original, "-c", "copy", source])
        playback = audio_file(source)
        self.assertEqual(audio_file(source, 0, audio_info(source)["duration"]), playback)
        entries = json.loads(get_cache().index_path.read_text())["entries"]
        self.assertEqual(len(audio_waveform(source)), 512)
        self.assertEqual(json.loads(get_cache().index_path.read_text())["entries"], entries)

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
                    actual, width, height = image_tensor(source)
                    self.assertEqual((width, height), expected.size)
                    self.assertEqual(image_info(source), {"width": width, "height": height})
                    pixels = torch.frombuffer(bytearray(expected.tobytes()), dtype=torch.uint8).reshape(height, width, 3)
                    self.assertLessEqual((actual[0] * 255 - pixels).abs().max().item(), 2)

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

