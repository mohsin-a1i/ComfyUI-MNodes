"""Small H3 regressions: protection, outpainting, guide timing, and short references."""

import json
import shutil
from unittest.mock import patch

from support import MediaTestCase
import torch
from comfy_extras import nodes_minimax_h3 as native

from mnodes_test.media.cache import get_cache
from mnodes_test.media.ingest import ingest_video
from mnodes_test.minimax import engine, nodes as h3nodes
from mnodes_test.minimax.latent import add_guides, compose_latent, reduce_mask
from mnodes_test.minimax.timeline import Timeline, RunConfig, Placement, Placements, chunks


class VideoVAE:
    def encode(self, images):
        steps = native.video_latent_t(len(images))
        return torch.full((1, 24, steps, images.shape[1]//16, images.shape[2]//16), float(images[0].mean()))

    def decode(self, samples):
        count = sum((1,4,4,4,4)[i%5] for i in range(samples.shape[2]))
        return torch.full((count, samples.shape[3]*16, samples.shape[4]*16, 3), 0.5)


class AudioVAE:
    audio_sample_rate = 8000

    def encode(self, audio):
        return torch.zeros(1,32,2,round(audio.shape[1]*40/self.audio_sample_rate))

    def decode(self, samples):
        return torch.ones(1, samples.shape[-1]*200, 2) * 0.01


class H3Tests(MediaTestCase):
    def test_direct_file_changes_invalidate_placements(self):
        source = self.source_video(23)
        placement = h3nodes.H3PlaceVideo.execute(str(source), 1)[0].items[0]
        self.assertEqual((placement.start, placement.duration), (0, 23))
        before = h3nodes.H3PlaceVideo.fingerprint_inputs(video=str(source))
        source.write_bytes(b"changed")
        self.assertNotEqual(h3nodes.H3PlaceVideo.fingerprint_inputs(video=str(source)), before)

    def config(self, **changes):
        values = dict(model=None, clip=None, video_vae=VideoVAE(), audio_vae=AudioVAE(),
            prompt="test", width=64, height=32, sampler=None, sigmas=torch.tensor([1., 0.]),
            seed=7, cfg=1., images=(), videos=(), video_audios=(), audios=())
        values.update(changes)
        return RunConfig(**values)

    def source_video(self, frames=288):
        path = self.root/"input/source.mkv"
        images = torch.zeros(frames, 32, 64, 3)
        for i in range(frames):
            images[i] = i/max(1, frames-1)
        shutil.copy2(ingest_video(images, 24), path)
        return path

    def test_outpainting_encodes_only_source_and_adds_border_in_latent(self):
        source = ingest_video(torch.ones(24, 50, 70, 3), 24)
        before = set(json.loads(get_cache().index_path.read_text())["entries"])
        output = h3nodes.H3PlaceVideoForOutpainting.execute(str(source), 1, 32, 32, 32, 32)
        self.assertEqual(set(json.loads(get_cache().index_path.read_text())["entries"]), before)
        with self.assertRaisesRegex(ValueError, "multiples of 32"):
            h3nodes.H3PlaceVideoForOutpainting.execute(str(source), 1, 16, 0, 32, 0)
        placement = output[0]
        self.assertEqual((output[1], output[2]), (128, 96))
        self.assertEqual(placement.items[0].media, source)
        encoded_shapes = []
        class SourceOnlyVAE(VideoVAE):
            def encode(self, images):
                encoded_shapes.append(tuple(images.shape))
                if not torch.all(images == 1):
                    raise AssertionError("VAE received pixels outside the source")
                return super().encode(images)
        config = self.config(width=128, height=96, video_vae=SourceOnlyVAE())
        chunk = chunks(Timeline(24))[0]
        latent = native._empty_av_latent(128, 96, 39)[0]
        result = compose_latent(config, chunk, placement, latent)
        self.assertEqual(encoded_shapes, [(39, 32, 64, 3)])
        video = result["samples"].unbind()[0]
        self.assertTrue(torch.all(video[..., 2:4, 2:6] == 1))
        self.assertTrue(torch.all(video[..., 0, :] == 0))
        self.assertTrue(torch.all(video[..., :, 0] == 0))
        self.assertTrue(torch.all(video[..., -1, :] == 0))
        mask = torch.ones(39, 96, 128)
        mask[:, 32:64, 32:96] = 0
        expected = reduce_mask(mask, 6, 8)
        self.assertTrue(torch.equal(result["noise_mask"].unbind()[0], expected))

    def test_all_image_video_placements_crop_source_and_mask_together(self):
        image = torch.zeros(1, 50, 70, 3)
        image[:, 9:41, 3:67] = 1
        mask = torch.ones(1, 50, 70)
        mask[:, 9:41, 3:67] = 0
        video = ingest_video(image.expand(24, -1, -1, -1), 24)
        for kind, node, media in (("image", h3nodes.H3PlaceImage, image), ("video", h3nodes.H3PlaceVideo, str(video))):
            with self.subTest(kind=kind):
                placements = node.execute(media, 1, mask=mask)[0]
                self.assertEqual(placements.items[0].crop, (3, 9, 64, 32))
                self.assertEqual(placements.items[0].source_size, (70, 50))
                encoded = []
                class CaptureVAE(VideoVAE):
                    def encode(self, frames):
                        encoded.append(frames.clone())
                        return super().encode(frames)
                config = self.config(video_vae=CaptureVAE())
                chunk = chunks(Timeline(24))[0]
                result = compose_latent(config, chunk, placements, native._empty_av_latent(64, 32, 39)[0])
                self.assertTrue(torch.all(encoded[0][0] == 1))
                self.assertTrue(torch.all(result["noise_mask"].unbind()[0][:, :, 0] == 0))
                self.assertEqual(node.execute(media, 18, mode="guide")[0].items[0].start, 17)
                guide = node.execute(media, 1, mode="guide")[0]
                self.assertEqual(guide.items[0].start, 0)
                with patch.object(native.MiniMaxH3AddGuide, "execute", return_value=([],)) as add:
                    add_guides(config, chunk, guide, [], result)
                for call in add.call_args_list:
                    self.assertEqual(tuple(call.kwargs["image"].shape[-3:]), (32, 64, 3))
                    self.assertTrue(torch.all(call.kwargs["image"] == 1))

    def test_mask_reduction_and_overlap_preserve_protected_first_frame(self):
        mask = torch.ones(124,32,64); mask[0] = 0; mask[1] = .25
        reduced = reduce_mask(mask,2,4)
        self.assertEqual(reduced.shape, (1,1,37,2,4))
        self.assertEqual(float(reduced[:,:,0].max()), 0)
        self.assertEqual(float(reduced[:,:,1].min()), 1)
        config = self.config()
        first = Placement("image", 0, torch.ones(1,32,64,3), mode="protect")
        latent = native._empty_av_latent(64,32,124)[0]
        composed = compose_latent(config, chunks(Timeline(288))[0], Placements((first,)), latent)
        self.assertEqual(float(composed["noise_mask"].unbind()[0][:,:,0].max()), 0)
        tail = torch.full((1,24,7,2,4), .75)
        following = compose_latent(config, chunks(Timeline(288))[1], Placements(), latent, tail)
        self.assertTrue(torch.equal(following["samples"].unbind()[0][:,:,:7], tail))
        self.assertEqual(float(following["noise_mask"].unbind()[0][:,:,:7].max()), 0)
        self.assertTrue(torch.all(following["noise_mask"].unbind()[1] == 1))

    def test_generated_overlap_is_also_a_time_aligned_guide(self):
        first, following, _ = chunks(Timeline(412, 158, 22))
        latent = native._empty_av_latent(64, 32, first.end)[0]
        tail = torch.rand(1, 24, native.video_latent_t(22), 2, 4)
        existing = {"resolved_frame_index": 30, "latent": torch.zeros_like(tail)}
        positive = [[torch.zeros(1), {"minimax_keyframes": [existing]}]]
        config, placements = self.config(), Placements()
        self.assertIs(add_guides(config, first, placements, positive, latent), positive)
        guided = add_guides(config, following, placements, positive, latent, tail)
        prefix, retained = guided[0][1]["minimax_keyframes"]
        self.assertEqual(prefix["resolved_frame_index"], 0)
        self.assertIs(prefix["latent"], tail)
        self.assertIs(retained, existing)
        self.assertEqual(positive[0][1]["minimax_keyframes"], [existing])

    def test_final_padding_keeps_spatial_mask_at_24_and_122_frames(self):
        for count in (24, 122):
            with self.subTest(frame_count=count):
                path = self.source_video(count)
                mask = torch.zeros(1,32,64)
                mask[:,:,:16] = 1
                mask[:,:,48:] = 1
                placements = Placements((Placement("video",0,path,mask=mask,mode="protect",duration=count),))
                timeline = Timeline(count)
                chunk = chunks(timeline)[0]
                latent = native._empty_av_latent(64,32,chunk.end-chunk.start)[0]
                result = compose_latent(self.config(),chunk,placements,latent)
                video_mask = result["noise_mask"].unbind()[0]
                self.assertTrue(torch.all(video_mask[...,0] == 1))
                self.assertTrue(torch.all(video_mask[...,1:3] == 0))
                self.assertTrue(torch.all(video_mask[...,3] == 1))

    def test_offset_video_guide_keeps_its_source_clock_in_later_chunks(self):
        chunk = chunks(Timeline(288))[1]
        latent = native._empty_av_latent(64, 32, chunk.end-chunk.start)[0]
        placements = Placements((Placement("video", 34, "source", duration=400),))
        def read(source, start, count, *args, **kwargs):
            return torch.zeros(count, 32, 64, 3)
        with patch("mnodes_test.minimax.latent.read_video_window", side_effect=read) as window, \
             patch.object(native.MiniMaxH3AddGuide, "execute", return_value=([],)) as guide:
            add_guides(self.config(), chunk, placements, [], latent)
        self.assertEqual(window.call_count, 1)
        self.assertEqual(window.call_args.args[1:3], (chunk.start-34, chunk.end-chunk.start))
        self.assertEqual(guide.call_args.kwargs["frame_idx"], 0)

    def test_short_references_end_without_repeating_into_later_chunks(self):
        timeline = Timeline(288)
        plan = chunks(timeline)
        for frames, expected in ((5, [5, 0, 0]), (24, [24, 0, 0]), (115, [115, 0, 0]),
                                 (124, [124, 0, 0]), (150, [124, 48, 0]), (288, [124, 124, 90])):
            with self.subTest(frames=frames):
                source = self.source_video(frames)
                audio = {"waveform": torch.ones(1, 1, frames * 100), "sample_rate": 2400}
                config = self.config(videos=(("ref_video_2", source),),
                    video_audios=(("ref_video_audio_2", audio),), audios=(("ref_audio_0", audio),))
                engine.validate_config(config)
                for chunk, length in zip(plan, expected):
                    with patch.object(native.MiniMaxH3ReferenceToVideo, "execute", return_value=([], {})) as native_call:
                        engine.conditioning(config, timeline, chunk)
                    inputs = native_call.call_args.kwargs
                    for field, name in (("ref_videos", "ref_video_2"), ("ref_video_audios", "ref_video_audio_2"),
                                        ("ref_audios", "ref_audio_0")):
                        if length:
                            actual = inputs[field][name]
                            self.assertEqual(len(actual) if field == "ref_videos" else actual["waveform"].shape[-1] // 100, length)
                        else:
                            self.assertNotIn(name, inputs[field])

