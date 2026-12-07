"""Small H3 regressions: protection, outpainting, guide timing, and short references."""

import asyncio
import json
import shutil
from types import SimpleNamespace
from unittest.mock import patch

from support import MediaTestCase
import av
import torch
from comfy.nested_tensor import NestedTensor
from comfy_extras import nodes_minimax_h3 as native
from comfy_extras.nodes_primitive import Int
from comfy_api.latest import InputImpl
from comfy_execution.caching import CacheKeySetInputSignature
from comfy_execution.graph import DynamicPrompt
from execution import IsChangedCache
import nodes
from server import PromptServer

from mnodes_test.media.cache import get_cache
from mnodes_test.media.generation import MovieWriter, VideoSegment, video_segment, write_segment
from mnodes_test.media.ingest import file_backed, ingest_mask, ingest_video
from mnodes_test.minimax import engine, nodes as h3nodes
from mnodes_test.minimax.chunk_nodes import (ChunkIteration, ChunkRun, H3ApplyPlacements, H3ChunkEnd,
                                           H3ChunkStart, H3RestoreProtectedLatent, H3WriteChunkVideo)
from mnodes_test.minimax.preview import PreviewSession, TinyVAEPreviewSession, preview_states, with_sampling_preview
from mnodes_test.video.reference import MNodesTrimVideoReference
from mnodes_test.media.windows import read_audio_window, read_video_window
from mnodes_test.minimax.latent import add_guides, apply_placements, compose_latent, reduce_mask
from mnodes_test.minimax.timeline import Timeline, Placement, chunk_window
from mnodes_test.workflow.loops import begin_chunk_resources, chunk_resources, end_chunk_resources


class VideoVAE:
    def encode(self, images):
        steps = 1 if len(images) == 1 else native.video_latent_t(len(images))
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
    def test_split_sampler_restores_only_fully_protected_video_and_audio(self):
        video = torch.zeros(1, 2, 3, 1, 1)
        audio = torch.ones(1, 2, 1, 3)
        masks = NestedTensor((torch.tensor([0, 0.5, 1]).reshape(1, 1, 3, 1, 1),
                              torch.tensor([1, 0, 1]).reshape(1, 1, 1, 3)))
        original = {"samples": NestedTensor((video, audio)), "noise_mask": masks}
        partial = {"samples": NestedTensor((video + 7, audio + 7)), "batch_index": [0]}

        result = H3RestoreProtectedLatent.execute(original, partial)[0]
        output_video, output_audio = result["samples"].unbind()
        torch.testing.assert_close(output_video[0, 0, :, 0, 0], torch.tensor([0., 7., 7.]))
        torch.testing.assert_close(output_audio[0, 0, 0], torch.tensor([8., 1., 8.]))
        self.assertIs(result["noise_mask"], masks)
        self.assertEqual(result["batch_index"], [0])
        self.assertIs(H3RestoreProtectedLatent.execute({"samples": original["samples"]}, partial)[0], partial)

    def start_chunk_resources(self):
        events = []
        server = SimpleNamespace(send_sync=lambda event, state: events.append((event, state)))
        for patcher in (patch.object(PromptServer, "instance", server, create=True), patch.dict(preview_states, clear=True)):
            patcher.start()
            self.addCleanup(patcher.stop)
        begin_chunk_resources()
        self.addCleanup(end_chunk_resources)
        return events

    def test_chunk_writer_restores_protected_audio_at_its_timeline_position(self):
        self.start_chunk_resources()
        timeline = Timeline(31, 22)
        chunk = chunk_window(timeline, 1, 17, 22)
        iteration = ChunkIteration(ChunkRun(timeline, None), "start", 1, chunk)
        chunk_resources.get().active["start"] = iteration
        prompt = DynamicPrompt({
            "start": {"class_type": "MNodesH3DraftChunkStart", "inputs": {}},
            "apply": {"class_type": "MNodesH3ApplyPlacements", "inputs": {"latent": ["start", 2]}},
            "decode": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["apply", 1]}},
            "write": {"class_type": "MNodesH3WriteChunkVideo", "inputs": {"audio": ["decode", 0]}},
        })

        class ChunkAudioVAE(AudioVAE):
            audio_sample_rate = 24000

        source = torch.arange(25000, dtype=torch.float32)[None, None, :] / 30000
        audio_file = file_backed({"waveform": source, "sample_rate": 24000}, "audio")
        placement = Placement("audio", 3, audio_file, mode="protect", duration=25)
        latent = native._empty_av_latent(64, 32, 22)[0]
        with patch.object(H3ApplyPlacements, "hidden", SimpleNamespace(unique_id="apply", dynprompt=prompt)):
            H3ApplyPlacements.execute([[torch.zeros(1), {}]], latent, (placement,), audio_vae=ChunkAudioVAE())
        # A different branch's placement must not replace this decoded audio.
        iteration.protected_audio["unrelated"] = [(0, 24000, torch.zeros(1, 2, 14000))]
        generated = {"waveform": torch.full((1, 2, 14000), -.5), "sample_rate": 24000}
        with patch.object(H3WriteChunkVideo, "hidden", SimpleNamespace(unique_id="write", dynprompt=prompt)):
            video = H3WriteChunkVideo.execute(torch.zeros(22, 32, 64, 3), generated)[0]
        written = read_audio_window(video, 0, 14)["waveform"]
        torch.testing.assert_close(written[..., :11000], source[..., 14000:].expand(1, 2, -1))
        self.assertTrue(torch.all(written[..., 11000:] == -.5))
        self.assertTrue(torch.all(generated["waveform"] == -.5))

    def test_new_run_invalidates_chunk_outputs_only(self):
        classes = {node.GET_SCHEMA().node_id: node for node in (Int, H3ChunkStart)}

        async def signatures():
            graph = {
                "1": {"class_type": "PrimitiveInt", "inputs": {"value": 22}},
                "2": {"class_type": "MNodesH3DraftChunkStart",
                      "inputs": {"frame_count": ["1", 0], "chunk_frames": 22}},
                "3": {"class_type": "PrimitiveInt", "inputs": {"value": ["2", 1]}},
            }
            prompt = DynamicPrompt(graph)
            keys = CacheKeySetInputSignature(prompt, graph, IsChangedCache("test", prompt, None))
            await keys.add_keys(graph)
            return [keys.get_data_key(node_id) for node_id in graph]

        with patch.dict(nodes.NODE_CLASS_MAPPINGS, classes):
            first = asyncio.run(signatures())
            second = asyncio.run(signatures())
        self.assertEqual(first[0], second[0])
        self.assertNotEqual(first[1], second[1])
        self.assertNotEqual(first[2], second[2])

    def test_chunk_end_hands_off_the_last_emitted_frame(self):
        graph = {
            "1": {"class_type": "MNodesH3DraftChunkStart", "inputs": {"frame_count": 15, "chunk_frames": 5}},
            "2": {"class_type": "ExampleDecoder", "inputs": {"length": ["1", 2]}},
            "3": {"class_type": "ExampleLastFrame", "inputs": {"images": ["2", 0]}},
            "4": {"class_type": "MNodesH3ChunkEnd", "inputs": {"images": ["2", 0], "ref_images.ref_image_0": ["3", 0]}},
        }
        initial = file_backed(torch.zeros(1, 32, 32, 3), "image")
        events = self.start_chunk_resources()
        starts, references, preview = [], [], None
        for iteration, value in enumerate((64 / 255, 128 / 255, 192 / 255)):
            opener = next(key for key, node in graph.items() if node["class_type"] == "MNodesH3DraftChunkStart")
            closer = next(key for key, node in graph.items() if node["class_type"] == "MNodesH3ChunkEnd")
            prompt = DynamicPrompt(graph)
            start_hidden = SimpleNamespace(unique_id=opener, dynprompt=prompt, prompt=None, execution_list=None)
            end_hidden = SimpleNamespace(unique_id=closer, dynprompt=prompt, execution_list=None)
            inputs = {"ref_images": {"ref_image_0": initial}} if iteration == 0 else {}
            with patch.object(H3ChunkStart, "hidden", start_hidden):
                result = H3ChunkStart.execute(**graph[opener]["inputs"], **inputs)
            starts.append(result[1])
            references.append(result[3].mean().item())
            self.assertIs(result[0], preview)

            frames = torch.zeros(5, 32, 32, 3)
            frames[-1] = value
            run = chunk_resources.get().active[opener].run
            with patch.object(H3ChunkEnd, "hidden", end_hidden), \
                    patch("mnodes_test.minimax.chunk_nodes.release_loop_outputs"):
                result = H3ChunkEnd.execute(frames, ref_images={"ref_image_0": frames[-1:]})
            graph = result.expand
            preview = run.previous
            self.assertEqual(len(list(get_cache().root.glob("decoded-chunk*.mkv"))), int(graph is not None))
            self.assertEqual(list(get_cache().root.glob("*.mp4")), [run.movie.path.path])
        self.assertEqual(starts, [1, 6, 11])
        torch.testing.assert_close(torch.tensor(references), torch.tensor([0, 64 / 255, 128 / 255]), atol=1e-4, rtol=0)
        self.assertIsNone(graph)
        end_chunk_resources()
        self.assertEqual(len(events[-1][1]["clips"]), 1)
        self.assertFalse(events[-1][1]["stopped"])
        self.assertEqual(list((self.root / "output").rglob("*.mp4")), [])

    def test_chunk_end_encodes_decoded_frames_with_or_without_overlap(self):
        for offset, expected_starts in ((0, [1, 23, 45]), (-5, [1, 18, 35])):
            with self.subTest(offset=offset), patch("mnodes_test.minimax.chunk_nodes.release_loop_outputs"):
                events = self.start_chunk_resources()
                graph = {
                    "1": {"class_type": "MNodesH3DraftChunkStart",
                          "inputs": {"frame_count": 48, "chunk_frames": 22, "window_offset": offset}},
                    "2": {"class_type": "VAEDecode", "inputs": {"samples": ["1", 2]}},
                    "3": {"class_type": "MNodesH3ChunkEnd", "inputs": {"images": ["2", 0]}},
                }
                last = None
                stitched = 0
                while graph is not None:
                    opener = next(key for key, node in graph.items() if node["class_type"] == "MNodesH3DraftChunkStart")
                    closer = next(key for key, node in graph.items() if node["class_type"] == "MNodesH3ChunkEnd")
                    prompt = DynamicPrompt(graph)
                    start_hidden = SimpleNamespace(unique_id=opener, dynprompt=prompt, prompt=None, execution_list=None)
                    end_hidden = SimpleNamespace(unique_id=closer, dynprompt=prompt, execution_list=None)
                    with patch.object(H3ChunkStart, "hidden", start_hidden):
                        previous, start, count = H3ChunkStart.execute(**graph[opener]["inputs"])[:3]
                    self.assertEqual(start, expected_starts.pop(0))
                    if last is not None:
                        tail = MNodesTrimVideoReference.execute(previous, -1, 1)[0]
                        self.assertAlmostEqual(read_video_window(tail, 0, 1, rgb16=True).mean().item(), last / 64, places=4)
                    iteration = chunk_resources.get().active[opener]
                    indices = torch.arange(start - 1, start - 1 + count)
                    frames = (indices / 64)[:, None, None, None].expand(-1, 32, 32, 3)
                    audio = file_backed({"waveform": torch.full((1, 1, count * 1000), 0.25), "sample_rate": 24000}, "audio")
                    run = iteration.run
                    with patch.object(H3ChunkEnd, "hidden", end_hidden), patch.object(run.movie, "append", wraps=run.movie.append) as append:
                        result = H3ChunkEnd.execute(images=frames, audio=audio)
                    segment = append.call_args.args[0]
                    self.assertEqual(start - 1 + segment.first, stitched)
                    self.assertEqual(segment.count, run.written - stitched)
                    stitched = run.written
                    last = stitched - 1
                    graph = result.expand
                    self.assertEqual(len(list(get_cache().root.glob("decoded-chunk*.mkv"))), int(graph is not None))
                self.assertEqual((stitched, expected_starts), (48, []))
                waveform = read_audio_window(result[0], 0, stitched)["waveform"]
                self.assertLess((waveform[..., 2000:-2000] - .25).abs().mean().item(), .02)
                end_chunk_resources()
                self.assertFalse(events[-1][1]["stopped"])

    def test_incomplete_loop_saves_only_the_selected_clip_ranges(self):
        events = self.start_chunk_resources()
        resources = chunk_resources.get()
        preview = PreviewSession("end")
        preview.publish()
        run = ChunkRun(Timeline(22), preview)
        resources.callback(run.close)
        for index, skip in enumerate((0, 2)):
            path = get_cache().allocate("decoded-chunk", ".mkv")
            frames = torch.full((5, 32, 32, 3), 0.4 + index * 0.2)
            frames[:skip] = 0
            wave = {"waveform": torch.zeros(1, 2, 5000), "sample_rate": 24000}
            write_segment(path, frames, wave)
            run.movie.append(VideoSegment(path, skip, len(frames) - skip))
        end_chunk_resources()
        movie, = (self.root / "output" / "video").glob("MNodes-partial_*.mp4")
        with av.open(str(movie)) as container:
            frames = [frame.to_ndarray(format="rgb24").mean() for frame in container.decode(video=0)]
            self.assertEqual(len(frames), 8)
            self.assertTrue(all(pixels > 75 for pixels in frames))
            audio = container.streams.audio[0]
            self.assertEqual(round(float(audio.duration * audio.time_base) * 24000), 8000)
        self.assertTrue(events[-1][1]["stopped"])
        self.assertEqual(events[-1][1]["clips"][0]["filename"], movie.name)
        self.assertEqual(events[-1][1]["clips"][0]["type"], "output")

    def test_tinyvae_preview_keeps_only_the_latest_draft(self):
        events = self.start_chunk_resources()
        PromptServer.instance.loop = asyncio.new_event_loop()
        self.addCleanup(PromptServer.instance.loop.close)
        preview = TinyVAEPreviewSession("tinyvae", None)
        preview.vae = SimpleNamespace(decode=lambda latent: torch.zeros(2, 32, 32, 3))
        model = SimpleNamespace(model=SimpleNamespace(process_latent_out=lambda latent: latent))
        chunk = SimpleNamespace(index=0, start=0, emit_start=0, emit_end=2)
        latent = torch.zeros(1, 1, 2, 2, 2)
        preview.draft(model, latent, [latent.shape], chunk, 0, 2)
        first, = get_cache().root.glob("draft-preview*.mp4")

        with patch("mnodes_test.media.cache._remove_file", return_value=False):
            preview.draft(model, latent, [latent.shape], chunk, 1, 2)
            PromptServer.instance.loop.run_until_complete(asyncio.sleep(0))
        second = get_cache().root / events[-1][1]["clips"][-1]["filename"]
        self.assertNotEqual(first, second)
        self.assertTrue(first.is_file())
        self.assertTrue(second.is_file())

        PromptServer.instance.loop.run_until_complete(asyncio.sleep(1.1))
        self.assertEqual(list(get_cache().root.glob("draft-preview*.mp4")), [second])
        preview.finish(stopped=True)
        self.assertTrue(second.is_file())
        self.assertEqual(events[-1][1]["node"], "tinyvae")
        self.assertEqual(events[-1][1]["clips"][0]["chunk"], 1)
        self.assertTrue(events[-1][1]["finished"])

    def test_tinyvae_wraps_only_the_connected_model_and_preserves_sampler_callback(self):
        patched = SimpleNamespace(add_wrapper_with_key=lambda kind, key, wrapper: wrappers.append((kind, wrapper)))
        wrappers, seen = [], []
        model = SimpleNamespace(clone=lambda: patched)
        preview = SimpleNamespace(draft=lambda *args: seen.append(("draft", args)))
        chunk, shapes = object(), [torch.Size((1, 1, 1, 1, 1))]
        marker = object()

        class Executor:
            class_obj = SimpleNamespace(model_patcher=patched)

            def __call__(self, noise, latent, sampler, sigmas, mask, callback, disable_pbar, seed, *, latent_shapes):
                callback(0, marker, None, 1)
                return latent_shapes

        self.assertIs(with_sampling_preview(model, preview, chunk), patched)
        (_, wrapper), = wrappers
        result = wrapper(Executor(), None, None, None, None, None, lambda *args: seen.append(("native", args)),
                         False, None, shapes)
        self.assertIs(result, shapes)
        self.assertEqual(seen, [("native", (0, marker, None, 1)), ("draft", (patched, marker, shapes, chunk, 0, 1))])

    def test_direct_file_changes_invalidate_placements(self):
        source = self.source_video(23)
        placement = h3nodes.H3PlaceVideo.execute(str(source), 1)[0][0]
        self.assertEqual((placement.start, placement.duration), (0, 23))
        before = h3nodes.H3PlaceVideo.fingerprint_inputs(video=str(source))
        source.write_bytes(b"changed")
        self.assertNotEqual(h3nodes.H3PlaceVideo.fingerprint_inputs(video=str(source)), before)

    def config(self, **changes):
        values = dict(model=None, clip=None, video_vae=VideoVAE(), audio_vae=AudioVAE(),
            prompt="test", width=64, height=32, sampler=None, sigmas=torch.tensor([1., 0.]),
            seed=7, cfg=1., images=(), videos=(), video_audios=(), audios=())
        values.update(changes)
        return SimpleNamespace(**values)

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
        placement = output[0][0]
        self.assertEqual((output[1], output[2]), (128, 96))
        self.assertEqual(placement.media, source)
        encoded_shapes = []
        class SourceOnlyVAE(VideoVAE):
            def encode(self, images):
                encoded_shapes.append(tuple(images.shape))
                if not torch.all(images == 1):
                    raise AssertionError("VAE received pixels outside the source")
                return super().encode(images)
        config = self.config(width=128, height=96, video_vae=SourceOnlyVAE())
        chunk = chunk_window(Timeline(24), 0, 0, 0)
        latent = native._empty_av_latent(128, 96, 39)[0]
        result = compose_latent(config, chunk, (placement,), latent)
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
                placement = node.execute(media, 1, mask=mask)[0][0]
                self.assertEqual(placement.crop, (3, 9, 64, 32))
                self.assertEqual(placement.source_size, (70, 50))
                encoded = []
                class CaptureVAE(VideoVAE):
                    def encode(self, frames):
                        encoded.append(frames.clone())
                        return super().encode(frames)
                config = self.config(video_vae=CaptureVAE())
                chunk = chunk_window(Timeline(24), 0, 0, 0)
                result = compose_latent(config, chunk, (placement,), native._empty_av_latent(64, 32, 39)[0])
                self.assertTrue(torch.all(encoded[0][0] == 1))
                self.assertTrue(torch.all(result["noise_mask"].unbind()[0][:, :, 0] == 0))
                self.assertEqual(node.execute(media, 18, mode="guide")[0][0].start, 17)
                guide = node.execute(media, 1, mode="guide")[0][0]
                self.assertEqual(guide.start, 0)
                with patch.object(native.MiniMaxH3AddGuide, "execute", return_value=([],)) as add:
                    add_guides(config, chunk, (guide,), [], result)
                for call in add.call_args_list:
                    self.assertEqual(tuple(call.kwargs["image"].shape[-3:]), (32, 64, 3))
                    self.assertTrue(torch.all(call.kwargs["image"] == 1))

    def test_mask_reduction_preserves_protected_first_frame(self):
        mask = torch.ones(124,32,64); mask[0] = 0; mask[1] = .25
        reduced = reduce_mask(mask,2,4)
        self.assertEqual(reduced.shape, (1,1,37,2,4))
        self.assertEqual(float(reduced[:,:,0].max()), 0)
        self.assertEqual(float(reduced[:,:,1].min()), 1)
        config = self.config()
        first = Placement("image", 0, file_backed(torch.ones(1,32,64,3), "image"), mode="protect")
        latent = native._empty_av_latent(64,32,124)[0]
        composed = compose_latent(config, chunk_window(Timeline(288), 0, 0, 0), (first,), latent)
        self.assertEqual(float(composed["noise_mask"].unbind()[0][:,:,0].max()), 0)
    def test_final_padding_keeps_spatial_mask_at_24_and_122_frames(self):
        for count in (24, 122):
            with self.subTest(frame_count=count):
                path = self.source_video(count)
                mask = torch.zeros(1,32,64)
                mask[:,:,:16] = 1
                mask[:,:,48:] = 1
                placements = (Placement("video",0,path,mask=ingest_mask(mask),mode="protect",duration=count),)
                timeline = Timeline(count)
                chunk = chunk_window(timeline, 0, 0, 0)
                latent = native._empty_av_latent(64,32,chunk.end-chunk.start)[0]
                result = compose_latent(self.config(),chunk,placements,latent)
                video_mask = result["noise_mask"].unbind()[0]
                self.assertTrue(torch.all(video_mask[...,0] == 1))
                self.assertTrue(torch.all(video_mask[...,1:3] == 0))
                self.assertTrue(torch.all(video_mask[...,3] == 1))

    def test_offset_video_guide_keeps_its_source_clock_in_later_chunks(self):
        chunk = chunk_window(Timeline(288), 1, 102, 124)
        latent = native._empty_av_latent(64, 32, chunk.end-chunk.start)[0]
        placements = (Placement("video", 34, "source", duration=400),)
        def read(source, start, count, *args, **kwargs):
            return torch.zeros(count, 32, 64, 3)
        with patch("mnodes_test.minimax.latent.read_video_window", side_effect=read) as window, \
             patch.object(native.MiniMaxH3AddGuide, "execute", return_value=([],)) as guide:
            add_guides(self.config(), chunk, placements, [], latent)
        self.assertEqual(window.call_count, 1)
        self.assertEqual(window.call_args.args[1:3], (chunk.start-34, chunk.end-chunk.start))
        self.assertEqual(guide.call_args.kwargs["frame_idx"], 0)

    def test_reference_and_guide_share_the_current_window_with_overlap(self):
        source = self.source_video(130)
        timeline = Timeline(129, 56)
        placements = (Placement("video", 0, source, duration=130),)
        for index, (start, written, valid, padded) in enumerate(
                ((0, 0, 56, 56), (34, 56, 56, 56), (68, 90, 56, 56), (102, 124, 27, 39))):
            with self.subTest(start=start):
                chunk = chunk_window(timeline, index, start, written)
                latent = native._empty_av_latent(64, 32, padded)[0]
                with patch.object(engine, "read_video_window", wraps=read_video_window) as reference_read, \
                     patch("mnodes_test.minimax.latent.read_video_window", wraps=read_video_window) as guide_read, \
                     patch.object(native.MiniMaxH3AddGuide, "execute", return_value=([],)) as guide:
                    _, videos, _, _ = engine.reference_windows({}, {"ref_video_0": source}, {}, {}, chunk=chunk)
                    add_guides(self.config(), chunk, placements, [], latent)
                for read in (reference_read, guide_read):
                    read.assert_called_once()
                    self.assertEqual(read.call_args.args[1:3], (start, valid))
                self.assertEqual(len(videos["ref_video_0"]), padded)
                self.assertEqual(guide.call_args.kwargs["frame_idx"], 0)
                self.assertEqual(len(guide.call_args.kwargs["image"]), padded)

    def test_short_references_end_without_repeating_into_later_chunks(self):
        timeline = Timeline(288)
        plan = [chunk_window(timeline, i, start, written)
                for i, (start, written) in enumerate(((0, 0), (102, 124), (204, 226)))]
        for frames, expected in ((5, [5, 0, 0]), (24, [24, 0, 0]), (115, [115, 0, 0]),
                                 (124, [124, 0, 0]), (150, [124, 48, 0]), (288, [124, 124, 90])):
            with self.subTest(frames=frames):
                source = self.source_video(frames)
                audio = file_backed({"waveform": torch.ones(1, 1, frames * 100), "sample_rate": 2400}, "audio")
                for chunk, length in zip(plan, expected):
                    _, videos, audio_tracks, _ = engine.reference_windows({}, {"ref_video_2": source},
                        {"ref_video_audio_2": audio}, {"ref_audio_0": audio}, chunk=chunk)
                    for values, name in ((videos, "ref_video_2"), (audio_tracks, "ref_video_audio_2")):
                        if length:
                            actual = values[name]
                            if values is videos:
                                self.assertEqual(len(actual), length + (5 - length) % 17)
                            else:
                                self.assertEqual(actual["waveform"].shape[-1] // 100, length)
                        else:
                            self.assertNotIn(name, values)

    def test_trim_previous_chunk_and_append_to_one_movie(self):
        timeline = Timeline(45, 22)
        plan = [chunk_window(timeline, i, start, written)
                for i, (start, written) in enumerate(((0, 0), (17, 22), (34, 39)))]
        written = 0
        videos, segments = [], []
        writer = MovieWriter(get_cache().allocate("movie", ".mp4"))
        for chunk in plan:
            path = get_cache().allocate("decoded-chunk", ".mkv")
            images = torch.full((chunk.end-chunk.start, 32, 64, 3), (1 + chunk.index) / 4)
            images[..., 0] += torch.arange(len(images))[:, None, None] * .005
            audio = {"waveform": torch.full((1, 2, len(images)*1000), (-1)**chunk.index / 4), "sample_rate": 24000}
            count = chunk.emit_end - chunk.start
            write_segment(path, images[:count], audio)
            raw = InputImpl.VideoFromFile(str(path), duration=count / 24)
            selected = MNodesTrimVideoReference.execute(raw, 1 if chunk.index == 0 else 6, 22).result[0]
            segment = video_segment(selected, timeline.total_frames - written)
            writer.append(segment)
            if chunk.index == 0:
                with av.open(str(writer.path)) as preview:
                    self.assertGreater(sum(1 for _ in preview.decode(video=0)), 0)
            written += segment.count
            videos.append(selected)
            segments.append(segment)
        previous = videos[1]
        self.assertEqual(written, 45)
        self.assertEqual([(s.first, s.count) for s in segments], [(0, 22), (5, 17), (5, 6)])
        self.assertIsNone(MNodesTrimVideoReference.execute(None, -5, 5).result[0])
        before = set(get_cache().root.glob("*"))
        clip = MNodesTrimVideoReference.execute(previous, 3, 2).result[0]
        tail = MNodesTrimVideoReference.execute(previous, -5, 5).result[0]
        self.assertEqual(clip.get_active_trim_window(), (7/24, 2/24))
        self.assertEqual(tail.get_active_trim_window(), (17/24, 5/24))
        frames = read_video_window(tail, 0, 5, rgb16=True)
        self.assertAlmostEqual(float(frames[0, :, :, 0].mean()), .585, places=4)
        self.assertAlmostEqual(float(frames[-1, :, :, 0].mean()), .605, places=4)
        self.assertEqual(set(get_cache().root.glob("*")), before)
        sound = read_audio_window(clip, 0, 2)
        self.assertEqual(tuple(sound["waveform"].shape), (1, 2, 2000))
        with self.assertRaisesRegex(ValueError, "outside the video's"):
            MNodesTrimVideoReference.execute(previous, 23, 1)
        writer.close()
        result = writer.path
        self.assertEqual(list(get_cache().root.glob("*.mp4")), [result.path])
        with av.open(str(result)) as movie:
            brightness = [v.to_ndarray(format="rgb24").mean() for v in movie.decode(video=0)]
        self.assertEqual(len(brightness), 45)
        self.assertLess(brightness[21], 80)
        self.assertGreater(brightness[22], 110)
        self.assertLess(brightness[38], 150)
        self.assertGreater(brightness[39], 175)
        with av.open(str(result)) as movie:
            stream = movie.streams.audio[0]
            self.assertEqual(round(float((stream.start_time + stream.duration) * stream.time_base) * 24000), 45000)

    def test_aligned_overlap_uses_one_short_encode_for_guide_and_latent(self):
        chunk = chunk_window(Timeline(45, 22), 1, 17, 22)
        source = ingest_video(torch.full((10, 32, 64, 3), .75), 60)
        clip = MNodesTrimVideoReference.execute(source, 2, 3).result[0]
        self.assertEqual(clip.get_active_trim_window(), (1/60, 3/60))
        source = ingest_video(torch.full((22, 32, 64, 3), .5), 24)
        clip = MNodesTrimVideoReference.execute(source, -5, 5).result[0]
        guide = h3nodes.H3PlaceVideo.execute(clip, chunk.start + 1, mode="guide")[0]
        placements = h3nodes.H3PlaceVideo.execute(clip, chunk.start + 1, mode="protect", placements=guide)[0]
        latent = native._empty_av_latent(64, 32, 22)[0]
        video, audio = latent["samples"].unbind()
        video.fill_(.25)
        config = self.config()
        with patch.object(config.video_vae, "encode", wraps=config.video_vae.encode) as encode:
            positive, placed = apply_placements(config, chunk, placements, [[torch.zeros(1), {}]], latent)
        self.assertEqual(encode.call_count, 1)
        self.assertEqual(encode.call_args.args[0].shape[0], 5)
        samples = placed["samples"].unbind()[0]
        self.assertTrue(torch.allclose(samples[:, :, :2], torch.full_like(samples[:, :, :2], .5), atol=1e-5))
        self.assertTrue(torch.all(samples[:, :, 2:] == .25))
        self.assertTrue(torch.all(video == .25))
        self.assertIs(placed["samples"].unbind()[1], audio)
        mask = placed["noise_mask"].unbind()[0]
        self.assertTrue(torch.all(mask[:, :, :2] == 0))
        self.assertTrue(torch.all(mask[:, :, 2:] == 1))
        guide = positive[0][1]["minimax_keyframes"][0]
        self.assertEqual(guide["resolved_frame_index"], 0)
        self.assertTrue(torch.equal(guide["latent"], samples[:, :, :2]))

    def test_interim_clip_can_be_a_reference_and_an_image_placement_without_a_copy(self):
        timeline = Timeline(45, 22)
        second = chunk_window(timeline, 1, 22, 22)
        path = get_cache().allocate("decoded-chunk", ".mkv")
        frames = torch.zeros(22, 32, 64, 3)
        frames[-1] = .75
        audio = {"waveform": torch.ones(1, 2, len(frames) * 1000), "sample_rate": 24000}
        write_segment(path, frames, audio)
        previous = InputImpl.VideoFromFile(str(path), duration=len(frames) / 24)
        tail = MNodesTrimVideoReference.execute(previous, -5, 5).result[0]
        last = MNodesTrimVideoReference.execute(previous, -1, 1).result[0]
        files = set(get_cache().root.glob("*"))
        placement = h3nodes.H3PlaceImage.execute(last, 23)[0][0]
        image = h3nodes.backed(last, "image", {}, "ref_images.ref_image_0")
        self.assertEqual(placement.media, image)
        images, videos, _, audios = engine.reference_windows({"ref_image_0": image},
            {"ref_video_0": tail}, {}, {"ref_audio_0": tail},
            chunk=second, local={"ref_video_0", "ref_audio_0"})
        self.assertEqual(set(get_cache().root.glob("*")), files)
        self.assertAlmostEqual(float(images["ref_image_0"].mean()), .75, places=4)
        self.assertEqual(len(videos["ref_video_0"]), 5)
        self.assertEqual(audios["ref_audio_0"]["waveform"].shape[-1], 5000)
