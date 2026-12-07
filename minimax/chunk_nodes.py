"""Disk-backed chunks around native H3 conditioning, sampling and decoding."""

from contextlib import contextmanager
from dataclasses import dataclass, field
import logging
from math import prod
from pathlib import Path
import shutil
from types import SimpleNamespace

import comfy.memory_management
import comfy.model_management
import comfy.model_prefetch
import comfy_aimdo.model_vbar
from comfy.nested_tensor import NestedTensor
from comfy.patcher_extension import WrappersMP
from comfy_api.latest import InputImpl, io
from comfy_extras.nodes_minimax_h3 import AUDIO_LATENT_FPS
import folder_paths
from safetensors import safe_open
import torch

from ..media.cache import FileKey, get_cache
from ..media.generation import MovieWriter, restore_protected_audio, video_segment, write_segment
from ..media.ingest import file_backed
from ..media.types import FrameRef
from ..media.windows import read_audio_window, source_file
from ..workflow.inputs import release_consumed_media
from ..workflow.loops import (
    CHUNK_END, CHUNK_START, active_chunk, chunk_resources, chunk_starts, input_iteration, loop_nodes,
    release_loop_outputs, repeat_chunk,
)
from .diagnostics import MemoryDiagnostics
from .engine import reference_windows
from .latent import apply_placements, restore_protected_latent
from .nodes import CATEGORY, backed, input_descriptors, placements_input
from .preview import PreviewSession, TinyVAEPreviewSession
from .timeline import Chunk, FPS, Timeline, chunk_window


REFS = (
    ("ref_images", "ref_image", "image", (io.Image, io.Custom("MN_IMAGE"), io.Video, io.String), 9),
    ("ref_videos", "ref_video", "video", (io.Video, io.Image, io.String), 3),
    ("ref_video_audios", "ref_video_audio", "audio", (io.Audio, io.Custom("MN_AUDIO"), io.Video, io.String), 3),
    ("ref_audios", "ref_audio", "audio", (io.Audio, io.Custom("MN_AUDIO"), io.Video, io.String), 3),
)


def reference_inputs():
    return [io.Autogrow.Input(group, optional=True, template=io.Autogrow.TemplatePrefix(
        input=io.MultiType.Input(prefix, types=list(types)), prefix=prefix + "_", min=0, max=count))
        for group, prefix, _, types, count in REFS]


def store_references(cls, refs, *, temporary=False):
    descriptors = input_descriptors(cls) if not temporary else {}
    files, consumed = {}, []
    for group, _, kind, _, _ in REFS:
        for name, source in (refs.get(group) or {}).items():
            field = f"{group}.{name}"
            if not temporary:
                files[field] = backed(source, kind, descriptors, field)
            else:
                files[field] = file_backed(source, kind, temporary=True)
            if source is not None:
                consumed.append(field)
    if consumed:
        release_consumed_media(cls, consumed)
    return files


@dataclass
class ChunkRun:
    timeline: Timeline
    preview: PreviewSession
    draft_previews: dict[str, TinyVAEPreviewSession] = field(default_factory=dict)
    reference_files: dict = field(default_factory=dict)
    next_references: dict = field(default_factory=dict)
    diagnostics: MemoryDiagnostics = field(default_factory=MemoryDiagnostics)
    chunk_files: set[FileKey] = field(default_factory=set)
    previous: object = None
    movie: MovieWriter = field(init=False)
    finished: bool = False

    def __post_init__(self):
        self.movie = MovieWriter(get_cache().allocate("movie", ".mp4"), FPS)

    @property
    def written(self):
        return self.movie.frames

    def discard_chunks(self, keep=()):
        for ref in self.chunk_files.difference(keep):
            if ref.store.discard(ref):
                self.chunk_files.remove(ref)

    def close(self):
        # Prompt teardown also runs after Stop and publishes the partial movie.
        stopped = not self.finished
        movie = self.movie.path if self.written else None
        saved = False
        if stopped:
            try:
                self.movie.close()
                if movie is not None:
                    folder, name, counter, _, _ = folder_paths.get_save_image_path(
                        "video/MNodes-partial", folder_paths.get_output_directory())
                    destination = Path(folder) / f"{name}_{counter:05}_.mp4"
                    movie = Path(shutil.copyfile(movie, destination))
                    saved = True
                    logging.info("[MNodes H3] Saved partial video with %s frames to %s", self.written, movie)
            except Exception:
                logging.exception("[MNodes H3] Could not save the partial video")
        self.preview.close(movie, self.written, stopped=stopped, saved=saved)
        for preview in self.draft_previews.values():
            preview.finish(stopped=stopped)


@dataclass
class ChunkIteration:
    run: ChunkRun
    opener: str
    index: int
    chunk: Chunk
    protected_audio: dict[str, list[tuple[int, int, torch.Tensor]]] = field(default_factory=dict)


@contextmanager
def stage(context, name):
    comfy.model_management.throw_exception_if_processing_interrupted()
    with context.run.diagnostics.stage(name, context.chunk):
        yield


class H3ChunkStart(io.ComfyNode):
    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        # The chunk context and generated files belong to one workflow run.
        return float("nan")

    @classmethod
    def define_schema(cls):
        return io.Schema(node_id=CHUNK_START, display_name="H3 Chunk Start", category=CATEGORY,
            description="Open the loop, plan the sampling window, and read references for this chunk.",
            # Expanded iterations carry the run as internal state.
            accept_all_inputs=True, not_idempotent=True,
            hidden=[io.Hidden.unique_id, io.Hidden.dynprompt, io.Hidden.prompt, io.Hidden.execution_list],
            inputs=[io.Int.Input("frame_count", default=288, min=1),
                    io.Int.Input("chunk_frames", default=124, min=5, step=17),
                    io.Int.Input("window_offset", default=0, max=0, optional=True, force_input=True,
                        tooltip="Optional offset from the first unstitched frame after chunk 1."),
                    *reference_inputs()],
            outputs=[io.Video.Output("previous_chunk", tooltip="Previously stitched clip. Empty on the first iteration."),
                     io.Int.Output("start_frame", tooltip="First sampled frame, counted from 1."),
                     io.Int.Output("length", tooltip="Sampling length on the H3 frame grid."),
                     *[(io.Audio if kind == "audio" else io.Image).Output(f"{prefix}_{i}")
                       for _, prefix, kind, _, count in REFS for i in range(count)]])

    @classmethod
    def execute(cls, frame_count, chunk_frames, window_offset=0, state=None, **refs):
        opener = str(cls.hidden.unique_id)
        resources = chunk_resources.get()
        if resources is None:
            raise RuntimeError("MNodes did not initialize the workflow's chunk resources.")
        if state is None:
            prompt = cls.hidden.dynprompt
            ends = [(key, chunk_starts(prompt, key)) for key in prompt.all_node_ids()
                    if prompt.get_node(key)["class_type"] == CHUNK_END]
            matches = [(key, starts) for key, starts in ends if opener in starts]
            if len(matches) != 1 or matches[0][1] != {opener}:
                raise ValueError("Connect this H3 Chunk Start through the processing graph to exactly one H3 Chunk End.")
            timeline = Timeline(frame_count, chunk_frames)
            preview = PreviewSession(str(prompt.get_display_node_id(matches[0][0])))
            run = ChunkRun(timeline, preview)
            resources.callback(run.close)
            preview.publish()
            state = run, 0
        run, index = state
        if not -run.timeline.chunk_frames < window_offset <= 0:
            raise ValueError("The window offset must be zero or shorter than the chunk length.")
        current = chunk_window(run.timeline, index, max(0, run.written + window_offset), run.written)
        iteration = resources.active[opener] = ChunkIteration(run, opener, index, current)
        with stage(iteration, "read reference windows"):
            if index == 0:
                run.reference_files = store_references(cls, refs)
            files = run.reference_files | run.next_references
            local = {field.split(".", 1)[1] for field in run.next_references}
            groups = {group: {} for group, *_ in REFS}
            for field, source in files.items():
                group, name = field.split(".", 1)
                if source is not None:
                    groups[group][name] = source
            windows = reference_windows(*groups.values(), chunk=current, local=local)
        return io.NodeOutput(run.previous, current.start + 1, current.end - current.start, *[
            values.get(f"{prefix}_{i}") for (_, prefix, _, _, count), values in zip(REFS, windows) for i in range(count)])


class H3ApplyPlacements(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MNodesH3ApplyPlacements", display_name="H3 Apply Placements", category=CATEGORY,
            description="Apply a timeline placement chain to the current chunk's conditioning and latent.",
            not_idempotent=True,
            hidden=[io.Hidden.unique_id, io.Hidden.dynprompt],
            inputs=[io.Conditioning.Input("positive"), io.Latent.Input("latent"), placements_input(),
                    io.Vae.Input("video_vae", optional=True), io.Vae.Input("audio_vae", optional=True)],
            outputs=[io.Conditioning.Output("positive"), io.Latent.Output("latent")])

    @classmethod
    def execute(cls, positive, latent, placements=None, video_vae=None, audio_vae=None):
        if not placements:
            return io.NodeOutput(positive, latent)
        iteration = active_chunk(cls.hidden.dynprompt, cls.hidden.unique_id)
        with stage(iteration, "apply placements"):
            video = latent["samples"].unbind()[0]
            config = SimpleNamespace(video_vae=video_vae, audio_vae=audio_vae,
                                     width=video.shape[-1] * 16, height=video.shape[-2] * 16)
            protected_audio = []
            positive, latent = apply_placements(config, iteration.chunk, placements, positive, latent,
                                                protected_audio=protected_audio)
            if protected_audio:
                iteration.protected_audio[str(cls.hidden.unique_id)] = protected_audio
        return io.NodeOutput(positive, latent)


class H3RestoreProtectedLatent(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MNodesH3RestoreProtectedLatent", display_name="H3 Restore Protected Latent",
            category=CATEGORY, description="Restore protected video and audio from the original latent "
                "between samplers. Editable regions continue from the first sampler's output.",
            inputs=[io.Latent.Input("original", tooltip="The latent from before the first sampler."),
                    io.Latent.Input("sampled", tooltip="The first sampler's output at the split sigma.")],
            outputs=[io.Latent.Output("latent")])

    @classmethod
    def execute(cls, original, sampled):
        return io.NodeOutput(restore_protected_latent(original, sampled))


class H3ChunkLatent(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MNodesH3ChunkLatent", display_name="H3 Chunk Latent", category=CATEGORY,
            description="Prepare the encoded draft and protected audio latent for refinement.",
            hidden=[io.Hidden.unique_id, io.Hidden.dynprompt],
            inputs=[io.Conditioning.Input("positive"), io.Model.Input("model")],
            outputs=[io.Latent.Output("latent"), io.Model.Output("model")])

    @classmethod
    def execute(cls, positive, model):
        iteration = active_chunk(cls.hidden.dynprompt, cls.hidden.unique_id)
        with stage(iteration, "prepare refinement latent"):
            frames = iteration.chunk.end - iteration.chunk.start
            if frames > 124:
                raise ValueError("Set chunk_frames to 124 or less for H3 refinement.")
            references = positive[0][1].get("minimax_refs", ())
            reference = next((item["latent"] for item in references if item["kind"] in ("video", "video_audio")), None)
            if reference is None:
                raise ValueError("Connect the draft window to the first video reference on MiniMax H3 Reference to Video.")
            path = folder_paths.get_full_path_or_raise("model_patches", "minimax-h3/silence_audio_124f.safetensors")
            with safe_open(path, framework="pt", device="cpu") as file:
                audio = file.get_tensor("audio_latents")
            length = round(frames * AUDIO_LATENT_FPS / FPS)
            audio = audio[..., :length].transpose(0, 1).unsqueeze(0).to(reference).contiguous()
            latent = {"samples": NestedTensor((reference, audio))}
        return io.NodeOutput(latent, refinement_model(model, iteration))


def refinement_model(model, chunk):
    def sample(executor, noise, latent_image, sampler, sigmas, denoise_mask, callback, disable_pbar, seed, latent_shapes):
        # The native upscaler drops masks. Protect the audio in the packed input.
        split = prod(latent_shapes[0][1:])
        denoise_mask = latent_image.new_ones(latent_image.shape, device=model.load_device, dtype=torch.float32)
        denoise_mask[..., split:] = 0

        with stage(chunk, "sampling refinement"):
            return executor(noise, latent_image, sampler, sigmas, denoise_mask, callback, disable_pbar, seed,
                            latent_shapes=latent_shapes)

    patched = model.clone()
    patched.add_wrapper_with_key(WrappersMP.OUTER_SAMPLE, "mnodes.h3.refinement", sample)
    return patched


def _write_decoded_chunk(cls, iteration, images, audio, *, skip_context=False, audio_start=0):
    prompt, node_id = cls.hidden.dynprompt, str(cls.hidden.unique_id)
    run, current = iteration.run, iteration.chunk
    count = current.emit_end - current.start
    with stage(iteration, "write chunk video"):
        if len(images) < count:
            raise ValueError("Video VAE decoded fewer frames than the chunk requires.")
        if isinstance(audio, dict) and iteration.protected_audio and input_iteration(prompt, node_id, "audio") is iteration:
            audio_node = prompt.get_node(node_id)["inputs"]["audio"][0]
            ancestors = loop_nodes(prompt, iteration.opener, audio_node)
            spans = [span for key, ranges in iteration.protected_audio.items() if key in ancestors for span in ranges]
            if spans:
                audio = restore_protected_audio(audio, spans, count, FPS)
        elif audio is not None and not isinstance(audio, dict):
            audio = read_audio_window(audio, audio_start, count)
        path = get_cache().allocate("decoded-chunk", ".mkv")
        run.chunk_files.add(path)
        write_segment(path, images[:count], audio)
    offset = current.emit_start - current.start if skip_context else 0
    return InputImpl.VideoFromFile(str(path), start_time=offset / FPS, duration=(count - offset) / FPS)


class H3WriteChunkVideo(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MNodesH3WriteChunkVideo", display_name="H3 Write Chunk Video", category=CATEGORY,
            description="Write the decoded chunk to a run-only file so Trim Video can select frames without copying them.",
            not_idempotent=True,
            hidden=[io.Hidden.unique_id, io.Hidden.dynprompt],
            inputs=[io.Image.Input("images"),
                    io.MultiType.Input("audio", types=[io.Audio, io.Custom("MN_AUDIO")], optional=True,
                        tooltip="Decoded AUDIO for this chunk, or file-backed MN_AUDIO from the whole timeline.")],
            outputs=[io.Video.Output("chunk")])

    @classmethod
    def execute(cls, images, audio=None):
        prompt, node_id = cls.hidden.dynprompt, str(cls.hidden.unique_id)
        iteration = active_chunk(prompt, node_id)
        return io.NodeOutput(_write_decoded_chunk(cls, iteration, images, audio, audio_start=iteration.chunk.start))


class H3ChunkEnd(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id=CHUNK_END, display_name="H3 Chunk End", category=CATEGORY,
            description="Encode and stitch the new frames of a decoded chunk, then pass references to the next H3 Chunk Start.",
            enable_expand=True, not_idempotent=True,
            hidden=[io.Hidden.unique_id, io.Hidden.dynprompt, io.Hidden.execution_list],
            inputs=[io.Image.Input("images", tooltip="Decoded frames for this chunk, including any overlap and padding."),
                    io.MultiType.Input("audio", types=[io.Audio, io.Custom("MN_AUDIO")], optional=True,
                        tooltip="Audio for this chunk, starting at its first decoded frame, including overlap."),
                    *reference_inputs()], outputs=[io.Video.Output("video")])

    @classmethod
    def execute(cls, images, audio=None, **refs):
        end = str(cls.hidden.unique_id)
        prompt = cls.hidden.dynprompt
        iteration = active_chunk(prompt, end)
        run, current = iteration.run, iteration.chunk
        contained = loop_nodes(prompt, iteration.opener, end)
        chunk = _write_decoded_chunk(cls, iteration, images, audio, skip_context=True)
        with stage(iteration, "append to movie"):
            segment = video_segment(chunk, run.timeline.total_frames - run.written)
            run.movie.append(segment)
            run.previous = chunk
            more = run.written < run.timeline.total_frames
        if more:
            with stage(iteration, "store next chunk references"):
                run.next_references = store_references(cls, refs, temporary=True)
        chunk_resources.get().active.pop(iteration.opener)
        release_loop_outputs(cls, contained - {end})
        run.diagnostics.record("chunk tensors released", current)
        if more:
            cache = get_cache()
            keep = {cache.identify(segment.path)}
            for ref in run.next_references.values():
                if ref is not None:
                    keep.add(cache.identify(source_file(ref.source if isinstance(ref, FrameRef) else ref)[0]))
            run.discard_chunks(keep)
            run.preview.completed(run.movie.path, run.written)
            if comfy.memory_management.aimdo_enabled:
                comfy.model_prefetch.cleanup_prefetch_queues()
                comfy.model_management.reset_cast_buffers()
                comfy_aimdo.model_vbar.vbars_reset_watermark_limits()
            graph, output = repeat_chunk(prompt, iteration.opener, end, run, iteration.index + 1, contained)
            return io.NodeOutput(output, expand=graph)
        with stage(iteration, "finalize movie"):
            run.movie.close()
            run.finished = True
            run.discard_chunks()
        return io.NodeOutput(InputImpl.VideoFromFile(str(run.movie.path)))


NODES = [H3ChunkStart, H3ChunkLatent,
         H3ApplyPlacements, H3RestoreProtectedLatent, H3WriteChunkVideo, H3ChunkEnd]
