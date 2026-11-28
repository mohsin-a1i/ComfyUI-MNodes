"""Run-only playback of completed chunks and a bounded TinyVAE draft."""

import time
import uuid

from aiohttp import web
from comfy_api.latest import io
from comfy.hooks import HookGroup, TransformerOptionsHook, set_hooks_for_conditioning
from comfy.patcher_extension import WrappersMP, add_wrapper_with_key
import comfy.utils
from comfy.sd import VAE
import folder_paths
from server import PromptServer
import torch
import torch.nn.functional as F

from ..media.cache import get_cache
from ..media.generation import preview_segment, video_segment, write_preview
from ..workflow.loops import active_chunk, chunk_resources, chunk_starts
from .nodes import CATEGORY
from .timeline import FPS

PREVIEW_NODE = "MNodesH3Preview"
preview_states = {}


def register_preview_routes(server):
    @server.routes.get("/mnodes/h3/preview")
    async def preview_state(request):
        node = request.query.get("node", "")
        state = preview_states.get(node)
        if state and state["clips"] and not (get_cache().root / state["clips"][0]["filename"]).is_file():
            preview_states.pop(node, None)
            state = None
        return web.json_response(state, headers={"Cache-Control": "no-store"})


def clip_info(path, duration, **extra):
    return {"filename": path.name, "subfolder": "cache", "type": "input", "duration": duration, **extra}


class PreviewSession:
    def __init__(self, node, run):
        self.node = node
        self.workspace = run.workspace
        self.total_frames = run.timeline.total_frames
        self.frames = 0
        self.run = uuid.uuid4().hex
        self.prefix = f"preview-{self.run[:8]}"
        self.clips = []
        self.revision = 0
        self.vae = None
        self.last_update = 0
        self.draft_slot = 0

    def publish(self, draft=None, *, finished=False):
        self.revision += 1
        state = {"node": self.node, "run": self.run, "revision": self.revision,
                 "clips": self.clips + ([draft] if draft else []), "finished": finished,
                 "stopped": finished and self.frames < self.total_frames}
        preview_states[self.node] = state
        PromptServer.instance.send_sync("mnodes.h3_preview", state)

    def append(self, segment, index):
        target = self.workspace / f"{self.prefix}-chunk-{index}.mp4"
        preview_segment(segment.path, target, segment.first, segment.count, FPS)
        self.clips.append(clip_info(target, segment.count / FPS))
        self.frames += segment.count
        self.publish()

    def close(self):
        self.vae = None
        if preview_states.get(self.node, {}).get("run") == self.run:
            self.publish(finished=True)

    def draft(self, model, x0, shapes, chunk, step, steps):
        now = time.monotonic()
        if step and step + 1 != steps and now - self.last_update < 10:
            return
        self.last_update = now
        video = x0.unbind()[0] if x0.is_nested else comfy.utils.unpack_latents(x0, shapes)[0]
        video = model.model.process_latent_out(video.detach().to(device="cpu", dtype=torch.float32))
        height, width = video.shape[-2:]
        scale = min(1, 20 / max(height, width))
        video = F.interpolate(video, size=(video.shape[2], max(1, round(height * scale)),
                                          max(1, round(width * scale))), mode="area")
        if self.vae is None:
            path = folder_paths.get_full_path_or_raise("vae_approx", "taeh3.safetensors")
            self.vae = VAE(comfy.utils.load_torch_file(path), device=torch.device("cpu"))
            self.vae.first_stage_model.show_progress_bar = False
        images = self.vae.decode(video)
        images = images.reshape(-1, *images.shape[-3:])
        images = images[chunk.emit_start - chunk.start:chunk.emit_end - chunk.start]
        # Alternate two files so the browser can keep reading the previous draft.
        target = self.workspace / f"{self.prefix}-draft-{self.draft_slot}.mp4"
        self.draft_slot = 1 - self.draft_slot
        write_preview(target, images)
        self.publish(clip_info(target, len(images) / FPS, rough=True,
                               step=step + 1, steps=steps, revision=self.revision + 1))


def preview_session(prompt, node, iteration):
    resources = chunk_resources.get()
    display = str(prompt.get_display_node_id(node))
    key = iteration.run.workspace, display
    if key not in resources.previews:
        session = PreviewSession(display, iteration.run)
        session.publish()
        resources.previews[key] = session
        resources.callback(session.close)
    return resources.previews[key]


def sampling_previews(prompt, iteration):
    if not folder_paths.get_full_path("vae_approx", "taeh3.safetensors"):
        return []
    return [preview_session(prompt, node, iteration) for node in prompt.all_node_ids()
            if prompt.get_node(node)["class_type"] == PREVIEW_NODE and chunk_starts(prompt, node) == {iteration.opener}]


def with_sampling_preview(positive, prompt, iteration):
    previews = sampling_previews(prompt, iteration)
    if not previews:
        return positive

    def sample(executor, noise, latent_image, sampler, sigmas, denoise_mask, callback, disable_pbar, seed, latent_shapes):
        model = executor.class_obj.model_patcher
        def update(step, x0, x, steps):
            if callback is not None:
                callback(step, x0, x, steps)
            for preview in previews:
                preview.draft(model, x0, latent_shapes, iteration.chunk, step, steps)

        return executor(noise, latent_image, sampler, sigmas, denoise_mask, update, disable_pbar, seed,
                        latent_shapes=latent_shapes)

    # ComfyUI registers conditioning hooks on the sampler's model options for this run.
    options = {}
    add_wrapper_with_key(WrappersMP.OUTER_SAMPLE, "mnodes.h3.preview", sample, options)
    hooks = HookGroup()
    hooks.add(TransformerOptionsHook(options))
    return set_hooks_for_conditioning(positive, hooks)


class H3TinyVAEPreview(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MNodesH3TinyVAEPreview", display_name="H3 TinyVAE Preview", category=CATEGORY,
            description="Connect to the sampler's positive conditioning to show CPU TinyVAE drafts on H3 Preview Video.",
            hidden=[io.Hidden.unique_id, io.Hidden.dynprompt],
            inputs=[io.Conditioning.Input("positive")], outputs=[io.Conditioning.Output("positive")])

    @classmethod
    def execute(cls, positive):
        prompt = cls.hidden.dynprompt
        iteration = active_chunk(prompt, cls.hidden.unique_id)
        return io.NodeOutput(with_sampling_preview(positive, prompt, iteration))


class H3PreviewVideo(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id=PREVIEW_NODE, display_name="H3 Preview Video", category=CATEGORY,
            description="Play the live TinyVAE draft and finished file-backed clips. Connect the output to Chunk End.",
            not_idempotent=True, hidden=[io.Hidden.unique_id, io.Hidden.dynprompt],
            inputs=[io.Video.Input("video")], outputs=[io.Video.Output("video")])

    @classmethod
    def execute(cls, video):
        prompt, node = cls.hidden.dynprompt, cls.hidden.unique_id
        iteration = active_chunk(prompt, node)
        run = iteration.run
        segment = video_segment(video, run.timeline.total_frames - run.written)
        preview_session(prompt, node, iteration).append(segment, iteration.index)
        return io.NodeOutput(video)
