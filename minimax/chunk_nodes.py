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
from comfy_extras.nodes_minimax_h3 import video_latent_t
import folder_paths
from safetensors import safe_open
import torch

from ..media.cache import get_cache
from ..media.generation import assemble_movie, load_overlap, save_overlap, write_segment
from ..media.geometry import minimax_crop
from ..media.windows import read_video_window, source_file, video_info
from ..workflow.inputs import release_consumed_media
from ..workflow.loops import chunk_resources, loop_nodes, release_loop_outputs, repeat_chunk
from .diagnostics import MemoryDiagnostics
from .engine import reference_windows, validate_references
from .latent import add_guides, compose_latent
from .nodes import CATEGORY, backed, input_descriptors, references, slots
from .preview import H3Preview, active_previews
from .timeline import FPS, Placements, Timeline, chunks


REFS = (
    ("ref_images", "ref_image", "image", (io.Image, io.Custom("MN_IMAGE"), io.String), 9),
    ("ref_videos", "ref_video", "video", (io.Video, io.Image, io.String), 3),
    ("ref_video_audios", "ref_video_audio", "audio", (io.Audio, io.Custom("MN_AUDIO"), io.Video, io.String), 3),
    ("ref_audios", "ref_audio", "audio", (io.Audio, io.Custom("MN_AUDIO"), io.Video, io.String), 3),
)


@dataclass
class ChunkRun:
    timeline: Timeline
    workspace: object
    preview: H3Preview
    canvas_size: tuple[int, int]
    references: object = None
    draft: object = None
    display_size: tuple[int, int] | None = None
    draft_crop: tuple[int, int, int, int] | None = None
    plan: tuple = field(init=False)
    diagnostics: MemoryDiagnostics = field(default_factory=MemoryDiagnostics)
    segments: list = field(default_factory=list)

    def __post_init__(self):
        self.plan = chunks(self.timeline)

    def end_preview(self):
        if active_previews.get(self.preview.node) is self.preview.state:
            self.preview.stop()
        self.preview.vae = None


@dataclass(frozen=True)
class ChunkContext:
    run: ChunkRun
    index: int
    opener: str

    @property
    def chunk(self):
        return self.run.plan[self.index]


@contextmanager
def stage(context, name):
    try:
        comfy.model_management.throw_exception_if_processing_interrupted()
        with context.run.diagnostics.stage(name, context.chunk):
            yield
    except BaseException:
        context.run.end_preview()
        raise


def chunk_outputs():
    return [io.Custom("H3_CHUNK").Output("chunk"), io.Int.Output("width"),
            io.Int.Output("height"), io.Int.Output("length")]


def draft_reference_inputs():
    return [references(group, prefix, list(types), count) for group, prefix, _, types, count in REFS]


def draft_reference_outputs():
    return [(io.Audio if kind == "audio" else io.Image).Output(f"{prefix}_{i}")
            for _, prefix, kind, _, count in REFS for i in range(count)]


class ChunkStart(io.ComfyNode):
    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        return float("nan")

    @classmethod
    def start_run(cls, timeline, canvas_size, **media):
        opener = str(cls.hidden.unique_id)
        prompt = cls.hidden.dynprompt
        ends = [key for key in prompt.all_node_ids()
                if prompt.get_node(key)["class_type"] == "MNodesH3ChunkEnd"
                and prompt.get_node(key)["inputs"].get("chunk") == [opener, 0]]
        if len(ends) != 1:
            raise ValueError("Connect this start node to exactly one H3 Chunk End's chunk input.")
        resources = chunk_resources.get()
        if resources is None:
            raise RuntimeError("MNodes did not initialize the workflow's chunk resources.")

        # Keep the workspace leased until all native nodes finish, including on cancellation.
        workspace = resources.enter_context(get_cache().scratch("h3-generation"))
        preview = H3Preview(prompt.get_display_node_id(ends[0]))
        run = ChunkRun(timeline, workspace, preview, canvas_size, **media)
        preview.start(workspace)
        resources.callback(run.end_preview)
        return run, 0

    @classmethod
    def draft_chunk(cls, frame_count, width, height, chunk_frames, overlap_frames, refs, state):
        if state is None:
            inputs = input_descriptors(cls)
            images, videos, video_audios, audios = (slots(refs.get(group), kind, inputs, group)
                                                     for group, _, kind, _, _ in REFS)
            sources = SimpleNamespace(images=images, videos=videos, video_audios=video_audios, audios=audios)
            validate_references(sources)
            release_consumed_media(cls, media_fields(inputs))
            timeline = Timeline(frame_count, chunk_frames, overlap_frames)
            canvas = tuple(max(32, ((side + 16) // 32) * 32) for side in (width, height))
            state = cls.start_run(timeline, canvas, references=sources)

        run, index = state
        context = ChunkContext(run, index, str(cls.hidden.unique_id))
        current = context.chunk
        with stage(context, "read reference windows"):
            windows = reference_windows(run.references, run.timeline, current)
        return io.NodeOutput(context, *run.canvas_size, current.end - current.start,
            *[values.get(f"{prefix}_{i}") for (_, prefix, _, _, count), values in zip(REFS, windows)
              for i in range(count)])

    @classmethod
    def refinement_chunk(cls, draft, chunk_frames, overlap_frames, longest_side, state):
        if state is None:
            if draft is None:
                raise ValueError("Connect a 24 FPS draft video to H3 Refinement Chunk Start.")
            if chunk_frames > 124:
                raise ValueError("The silence latent supports up to 124 frames per IC chunk.")
            draft = backed(draft, "video", input_descriptors(cls), "draft")
            info = video_info(draft)
            if abs(info["fps"] - FPS) > .001:
                raise ValueError("IC refinement requires a 24 FPS draft.")
            release_consumed_media(cls, ["draft"])
            timeline = Timeline(round(info["duration"] * FPS), chunk_frames, overlap_frames)
            size = (info["width"], info["height"])
            scale = longest_side / max(size)
            display = tuple(max(2, round(side * scale / 2) * 2) for side in size)
            canvas = tuple((side + 31) // 32 * 32 for side in display)
            state = cls.start_run(timeline, canvas, draft=draft, display_size=display, draft_crop=minimax_crop(*size))

        run, index = state
        context = ChunkContext(run, index, str(cls.hidden.unique_id))
        current = context.chunk
        length = current.end - current.start
        with stage(context, "read reference windows"):
            valid = min(length, run.timeline.total_frames - current.start)
            frames = read_video_window(run.draft, current.start, valid, crop=run.draft_crop)
            if valid < length:
                frames = torch.cat((frames, frames[-1:].expand(length - valid, -1, -1, -1)))
        return io.NodeOutput(context, *run.canvas_size, length, frames)


START_HIDDEN = [io.Hidden.unique_id, io.Hidden.dynprompt, io.Hidden.prompt, io.Hidden.execution_list]


class H3DraftChunkStart(ChunkStart):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MNodesH3DraftChunkStart", display_name="H3 Draft Chunk Start", category=CATEGORY,
            description="Plan the draft timeline and read the current reference windows for native MiniMax H3 Reference to Video.",
            # The loop passes its state to the expanded node without exposing a graph socket.
            accept_all_inputs=True, not_idempotent=True, hidden=START_HIDDEN,
            inputs=[*draft_reference_inputs(),
                    io.Int.Input("frame_count", default=288, min=1),
                    io.Int.Input("width", default=1344, min=32, step=32),
                    io.Int.Input("height", default=768, min=32, step=32),
                    io.Int.Input("chunk_frames", default=124, min=22, step=17),
                    io.Int.Input("overlap_frames", default=22, min=5, step=17)],
            outputs=[*chunk_outputs(), *draft_reference_outputs()])

    @classmethod
    def execute(cls, frame_count, width, height, chunk_frames, overlap_frames, state=None, **refs):
        return cls.draft_chunk(frame_count, width, height, chunk_frames, overlap_frames, refs, state)


class H3RefinementChunkStart(ChunkStart):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MNodesH3RefinementChunkStart", display_name="H3 Refinement Chunk Start", category=CATEGORY,
            description="Read a 24 FPS draft in chunks for IC refinement and provide the output canvas for the latent upscaler.",
            accept_all_inputs=True, not_idempotent=True, hidden=START_HIDDEN,
            inputs=[io.Video.Input("draft"),
                    io.Int.Input("chunk_frames", default=39, min=22, max=124, step=17),
                    io.Int.Input("overlap_frames", default=5, min=5, max=107, step=17,
                                 tooltip="Frames shared by successive input windows. Each output frame is saved once."),
                    io.Int.Input("longest_side", default=1920, min=64, step=2,
                                 tooltip="Length of the longer side of the refined video, in pixels.")],
            outputs=[*chunk_outputs(), io.Image.Output("ref_video_0")])

    @classmethod
    def execute(cls, chunk_frames, overlap_frames, longest_side, draft=None, state=None):
        return cls.refinement_chunk(draft, chunk_frames, overlap_frames, longest_side, state)


class H3ChunkStart(ChunkStart):
    """Keep saved workflows with the original node ID and socket order usable."""
    @classmethod
    def define_schema(cls):
        schema = H3DraftChunkStart.define_schema()
        schema.node_id = "MNodesH3ChunkStart"
        schema.display_name = "H3 Chunk Start"
        schema.description = "Use H3 Draft Chunk Start or H3 Refinement Chunk Start in new workflows."
        schema.is_deprecated = True
        schema.inputs.insert(0, io.Video.Input("draft", optional=True))
        schema.inputs.extend([io.Int.Input("longest_side", default=1920, min=64, step=2, advanced=True),
                              io.Custom("H3_CHUNK_RUN").Input("state", optional=True, advanced=True)])
        return schema

    @classmethod
    def execute(cls, frame_count, width, height, chunk_frames, overlap_frames, longest_side,
                draft=None, state=None, **refs):
        if draft is None and (state is None or state[0].draft is None):
            return cls.draft_chunk(frame_count, width, height, chunk_frames, overlap_frames, refs, state)
        if state is None and any(value is not None for group in refs.values() if group for value in group.values()):
            raise ValueError("Connect the draft alone for IC refinement; it becomes reference video 0.")
        result = cls.refinement_chunk(draft, chunk_frames, overlap_frames, longest_side, state)
        *common, frames = result.result
        return io.NodeOutput(*common, *[frames if output.id == "ref_video_0" else None
                                        for output in draft_reference_outputs()])


def media_fields(inputs):
    return [name for name in inputs if name == "draft" or name.startswith("ref_")]


class H3ChunkLatent(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MNodesH3ChunkLatent", display_name="H3 Chunk Latent", category=CATEGORY,
            description="Apply placements and the previous overlap. For IC refinement, reuse the native node's encoded draft as the upscaler input. Enables the Chunk End preview during native sampling.",
            inputs=[io.Custom("H3_CHUNK").Input("chunk"), io.Conditioning.Input("positive"), io.Model.Input("model"),
                    io.Latent.Input("latent", optional=True), io.Vae.Input("video_vae", optional=True),
                    io.Vae.Input("audio_vae", optional=True), io.Custom("H3_PLACEMENTS").Input("placements", optional=True)],
            outputs=[io.Conditioning.Output("positive"), io.Latent.Output("latent"), io.Model.Output("model")])

    @classmethod
    def execute(cls, chunk, positive, model, latent=None, video_vae=None, audio_vae=None, placements=None):
        run = chunk.run
        with stage(chunk, "prepare chunk latent"):
            if run.draft is not None:
                # The same native Ref2VA encoding conditions the model and seeds the upscale.
                reference = positive[0][1]["minimax_refs"][0]["latent"]
                path = folder_paths.get_full_path_or_raise("model_patches", "minimax-h3/silence_audio_124f.safetensors")
                with safe_open(path, framework="pt", device="cpu") as file:
                    audio = file.get_tensor("audio_latents")
                length = round((chunk.chunk.end - chunk.chunk.start) * 40 / FPS)
                audio = audio[..., :length].transpose(0, 1).unsqueeze(0).to(reference).contiguous()
                latent = {"samples": NestedTensor((reference, audio))}
            else:
                if latent is None:
                    raise ValueError("Connect the latent output from native MiniMax H3 Reference to Video.")
                placements = placements or Placements()
                # Use the actual native canvas when interpreting placements.
                video = latent["samples"].unbind()[0]
                config = SimpleNamespace(video_vae=video_vae, audio_vae=audio_vae,
                                 width=video.shape[-1] * 16, height=video.shape[-2] * 16)
                previous = load_overlap(run.workspace) if chunk.index else None
                latent = compose_latent(config, chunk.chunk, placements, latent, previous)
                positive = add_guides(config, chunk.chunk, placements, positive, latent, previous)
        return io.NodeOutput(positive, latent, preview_model(model, chunk))


def preview_model(model, chunk):
    def sample(executor, noise, latent_image, sampler, sigmas, denoise_mask, callback, disable_pbar, seed, latent_shapes):
        if chunk.run.draft is not None:
            # The native latent upscaler drops masks. Protect only the audio rows of the native sampler's packed input.
            split = prod(latent_shapes[0][1:])
            # ComfyUI moves the latent after this hook but expects the mask on the sampling device already.
            denoise_mask = latent_image.new_ones(latent_image.shape, device=model.load_device, dtype=torch.float32)
            denoise_mask[..., split:] = 0
        elif seed is not None:
            seed = (seed + chunk.index) % (1 << 64)

        def update(step, x0, x, steps):
            if callback is not None:
                callback(step, x0, x, steps)
            chunk.run.preview.draft(model, x0, latent_shapes, chunk.chunk, step, steps)

        with stage(chunk, "sampling and draft preview"):
            return executor(noise, latent_image, sampler, sigmas, denoise_mask, update, disable_pbar, seed,
                            latent_shapes=latent_shapes)

    patched = model.clone()
    patched.add_wrapper_with_key(WrappersMP.OUTER_SAMPLE, "mnodes.h3.preview", sample)
    return patched


class H3ChunkEnd(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MNodesH3ChunkEnd", display_name="H3 Chunk End", category=CATEGORY,
            description="Save the decoded chunk, show the preview, and repeat the graph between Chunk Start and Chunk End. Outputs the assembled video.",
            has_intermediate_output=True, enable_expand=True, not_idempotent=True,
            hidden=[io.Hidden.unique_id, io.Hidden.dynprompt, io.Hidden.execution_list],
            inputs=[io.Custom("H3_CHUNK").Input("chunk"), io.Image.Input("images"),
                    io.Latent.Input("samples", optional=True, tooltip="Connect the sampled latent to carry the protected overlap into the next draft chunk."),
                    io.Audio.Input("audio", optional=True)],
            outputs=[io.Video.Output("video")])

    @classmethod
    def execute(cls, chunk, images, samples=None, audio=None):
        run = chunk.run
        more = chunk.index + 1 < len(run.plan)
        with stage(chunk, "save and preview chunk"):
            if more and run.draft is None:
                if samples is None:
                    raise ValueError("Connect the native sampler output to Chunk End to continue the protected overlap.")
                tail = samples["samples"].unbind()[0]
                save_overlap(run.workspace, tail[:, :, -video_latent_t(run.timeline.overlap_frames):])
                del tail
            if run.draft is not None:
                width, height = run.display_size
                left, top = (images.shape[2] - width) // 2, (images.shape[1] - height) // 2
                images = images[:, top:top+height, left:left+width]
            path = run.workspace / f"chunk-{chunk.index:04}.mkv"
            write_segment(path, images, audio, chunk.chunk)
            run.segments.append(path)
            run.preview.append(path, chunk.chunk)
        del images, samples, audio
        end = str(cls.hidden.unique_id)
        prompt = cls.hidden.dynprompt
        contained = loop_nodes(prompt, chunk.opener, end)
        release_loop_outputs(cls, contained - {end})
        run.diagnostics.record("chunk tensors released", chunk.chunk)
        if more:
            if comfy.memory_management.aimdo_enabled:
                comfy.model_prefetch.cleanup_prefetch_queues()
                comfy.model_management.reset_cast_buffers()
                comfy_aimdo.model_vbar.vbars_reset_watermark_limits()
            once_inputs = media_fields(prompt.get_node(chunk.opener)["inputs"])
            graph, output = repeat_chunk(prompt, chunk.opener, end, run, chunk.index + 1, once_inputs)
            return io.NodeOutput(output, expand=graph)
        with stage(chunk, "assemble movie"):
            audio_source, offset, _ = source_file(run.draft) if run.draft is not None else (None, 0, 0)
            output = assemble_movie(run.workspace, run.segments, run.timeline.total_frames,
                                    audio_source=audio_source, audio_offset=offset)
            run.preview.finish(output, run.timeline.total_frames)
            run.preview.vae = None
        return io.NodeOutput(InputImpl.VideoFromFile(str(output)), ui={"h3_preview": [run.preview.state]})


NODES = [H3DraftChunkStart, H3RefinementChunkStart, H3ChunkLatent, H3ChunkEnd, H3ChunkStart]
