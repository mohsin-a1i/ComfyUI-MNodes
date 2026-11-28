"""Disk-backed chunks around native H3 conditioning, sampling and decoding."""

from contextlib import contextmanager
from dataclasses import dataclass, field
from math import prod
from types import SimpleNamespace

import comfy.memory_management
import comfy.model_management
import comfy.model_prefetch
import comfy_aimdo.model_vbar
from comfy.nested_tensor import NestedTensor
from comfy.patcher_extension import WrappersMP
from comfy_api.latest import InputImpl, io
from comfy_extras.nodes_minimax_h3 import AUDIO_LATENT_FPS
from comfy_execution.graph_utils import is_link
import folder_paths
from safetensors import safe_open
import torch

from ..media.cache import get_cache
from ..media.generation import VideoSegment, assemble_movie, video_segment, write_segment
from ..media.ingest import file_backed
from ..media.windows import read_audio_window
from ..workflow.inputs import release_consumed_media
from ..workflow.loops import (
    CHUNK_END, CHUNK_START, active_chunk, chunk_resources, chunk_starts, loop_nodes, release_loop_outputs, repeat_chunk,
)
from .diagnostics import MemoryDiagnostics
from .engine import reference_windows
from .latent import apply_placements
from .nodes import CATEGORY, backed, input_descriptors, placements_input
from .timeline import Chunk, FPS, Timeline, chunk_window


REFS = (
    ("ref_images", "ref_image", "image", (io.Image, io.Custom("MN_IMAGE"), io.Video, io.String), 9),
    ("ref_videos", "ref_video", "video", (io.Video, io.Image, io.String), 3),
    ("ref_video_audios", "ref_video_audio", "audio", (io.Audio, io.Custom("MN_AUDIO"), io.Video, io.String), 3),
    ("ref_audios", "ref_audio", "audio", (io.Audio, io.Custom("MN_AUDIO"), io.Video, io.String), 3),
)


@dataclass
class ChunkRun:
    timeline: Timeline
    workspace: object
    reference_files: dict = field(default_factory=dict)
    diagnostics: MemoryDiagnostics = field(default_factory=MemoryDiagnostics)
    segments: list[VideoSegment] = field(default_factory=list)
    previous: object = None
    written: int = 0


@dataclass
class ChunkIteration:
    run: ChunkRun
    opener: str
    index: int
    chunk: Chunk | None = None
    window_node: str | None = None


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
            description="Open the loop and report the first unstitched frame and the previous finished chunk.",
            # Expanded iterations carry the run as internal state.
            accept_all_inputs=True, not_idempotent=True, hidden=[io.Hidden.unique_id, io.Hidden.dynprompt],
            inputs=[io.Int.Input("frame_count", default=288, min=1),
                    io.Int.Input("chunk_frames", default=124, min=5, step=17)],
            outputs=[io.Video.Output("previous_chunk", tooltip="Previously stitched clip. Empty on the first iteration."),
                     io.Int.Output("start_frame", tooltip="First unstitched frame, counted from 1.")])

    @classmethod
    def execute(cls, frame_count, chunk_frames, state=None):
        opener = str(cls.hidden.unique_id)
        resources = chunk_resources.get()
        if resources is None:
            raise RuntimeError("MNodes did not initialize the workflow's chunk resources.")
        if state is None:
            prompt = cls.hidden.dynprompt
            ends = [chunk_starts(prompt, key) for key in prompt.all_node_ids()
                    if prompt.get_node(key)["class_type"] == CHUNK_END]
            if [start for start in ends if opener in start] != [{opener}]:
                raise ValueError("Connect this H3 Chunk Start through the processing graph to exactly one H3 Chunk End.")
            timeline = Timeline(frame_count, chunk_frames)
            # Keep the workspace leased until the native graph finishes or is interrupted.
            workspace = resources.enter_context(get_cache().scratch("h3-generation"))
            state = ChunkRun(timeline, workspace), 0
        run, index = state
        resources.active[opener] = ChunkIteration(run, opener, index)
        return io.NodeOutput(run.previous, run.written + 1)


def window_references(cls, iteration, refs):
    prompt, node = cls.hidden.dynprompt, str(cls.hidden.unique_id)
    inputs = prompt.get_node(node)["inputs"]
    previous = iteration.run.reference_files
    current = dict(previous)
    local = set()
    consumed = []
    descriptors = None

    for group, _, kind, _, _ in REFS:
        for name, source in (refs.get(group) or {}).items():
            field = f"{group}.{name}"
            link = inputs.get(field)
            if source is not None:
                consumed.append(field)
            if is_link(link) and iteration.opener in chunk_starts(prompt, link[0]):
                local.add(name)
                current[field] = file_backed(source, kind, workspace=iteration.run.workspace,
                    name=f"ref-{iteration.index:04}-{name}")
            else:
                if descriptors is None:
                    descriptors = input_descriptors(cls)
                current[field] = previous[field] = backed(source, kind, descriptors, field)

    release_consumed_media(cls, consumed)
    return current, local


class H3ChunkWindow(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MNodesH3ChunkWindow", display_name="H3 Chunk Window", category=CATEGORY,
            description="Set a 1-based generation window and split the connected timeline references into that window. "
                        "References wired from inside the loop begin at the current window.",
            not_idempotent=True,
            hidden=[io.Hidden.unique_id, io.Hidden.dynprompt, io.Hidden.prompt, io.Hidden.execution_list],
            inputs=[io.Int.Input("start_frame", force_input=True),
                    *[io.Autogrow.Input(group, optional=True, template=io.Autogrow.TemplatePrefix(
                        input=io.MultiType.Input(prefix, types=list(types)), prefix=prefix+"_", min=0, max=count))
                      for group, prefix, _, types, count in REFS]],
            outputs=[io.Int.Output("length"),
                     *[(io.Audio if kind == "audio" else io.Image).Output(f"{prefix}_{i}")
                       for _, prefix, kind, _, count in REFS for i in range(count)]])

    @classmethod
    def execute(cls, start_frame, **refs):
        iteration = active_chunk(cls.hidden.dynprompt, cls.hidden.unique_id)
        run = iteration.run
        if iteration.chunk is not None:
            raise ValueError("Use one H3 Chunk Window per loop.")
        current = iteration.chunk = chunk_window(run.timeline, iteration.index, start_frame - 1, run.written)
        iteration.window_node = str(cls.hidden.unique_id)
        with stage(iteration, "read reference windows"):
            files, local = window_references(cls, iteration, refs)
            del refs
            groups = {group: {} for group, *_ in REFS}
            for field, source in sorted(files.items()):
                group, name = field.split(".", 1)
                if source is not None:
                    groups[group][name] = source
            windows = reference_windows(*groups.values(), chunk=current, local=local)
        return io.NodeOutput(current.end - current.start, *[
            values.get(f"{prefix}_{i}") for (_, prefix, _, _, count), values in zip(REFS, windows) for i in range(count)])


class H3ApplyPlacements(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MNodesH3ApplyPlacements", display_name="H3 Apply Placements", category=CATEGORY,
            description="Apply a timeline placement chain to the current chunk's conditioning and latent.",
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
            positive, latent = apply_placements(config, iteration.chunk, placements, positive, latent)
        return io.NodeOutput(positive, latent)


class H3ChunkLatent(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MNodesH3ChunkLatent", display_name="H3 Chunk Latent", category=CATEGORY,
            description="Prepare the encoded draft and protected audio latent for IC refinement.",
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
        iteration = active_chunk(cls.hidden.dynprompt, cls.hidden.unique_id)
        run, current = iteration.run, iteration.chunk
        if current is None:
            raise ValueError("Connect H3 Chunk Window to the generation path before writing the chunk.")
        count = current.emit_end - current.start
        with stage(iteration, "write chunk video"):
            if len(images) < count:
                raise ValueError("Video VAE decoded fewer frames than the chunk requires.")
            images = images[:count]
            if audio is not None and not isinstance(audio, dict):
                audio = read_audio_window(audio, current.start, count)
            path = run.workspace / f"chunk-{current.index:04}.mkv"
            write_segment(path, images, audio)
        return io.NodeOutput(InputImpl.VideoFromFile(str(path), duration=count / FPS))


class H3ChunkEnd(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MNodesH3ChunkEnd", display_name="H3 Chunk End", category=CATEGORY,
            description="Stitch the supplied file-backed chunk and return it as previous_chunk on the next iteration.",
            enable_expand=True, not_idempotent=True,
            hidden=[io.Hidden.unique_id, io.Hidden.dynprompt, io.Hidden.execution_list],
            inputs=[io.Video.Input("chunk")], outputs=[io.Video.Output("video")])

    @classmethod
    def execute(cls, chunk):
        end = str(cls.hidden.unique_id)
        prompt = cls.hidden.dynprompt
        iteration = active_chunk(prompt, end)
        run, current = iteration.run, iteration.chunk
        contained = loop_nodes(prompt, iteration.opener, end)
        with stage(iteration, "record movie segment"):
            segment = video_segment(chunk, run.timeline.total_frames - run.written)
            run.segments.append(segment)
            run.written += segment.count
            run.previous = chunk
            more = run.written < run.timeline.total_frames
        chunk_resources.get().active.pop(iteration.opener)
        release_loop_outputs(cls, contained - {end})
        run.diagnostics.record("chunk tensors released", current)
        if more:
            if comfy.memory_management.aimdo_enabled:
                comfy.model_prefetch.cleanup_prefetch_queues()
                comfy.model_management.reset_cast_buffers()
                comfy_aimdo.model_vbar.vbars_reset_watermark_limits()
            captured = {iteration.window_node: run.reference_files}
            graph, output = repeat_chunk(prompt, iteration.opener, end, run, iteration.index + 1, contained, captured)
            return io.NodeOutput(output, expand=graph)
        with stage(iteration, "assemble movie"):
            output = assemble_movie(run.workspace, run.segments)
        return io.NodeOutput(InputImpl.VideoFromFile(str(output)))


NODES = [H3ChunkStart, H3ChunkWindow, H3ChunkLatent,
         H3ApplyPlacements, H3WriteChunkVideo, H3ChunkEnd]
