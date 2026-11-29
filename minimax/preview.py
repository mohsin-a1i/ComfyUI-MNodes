"""Run-only playback of completed chunks and a bounded TinyVAE draft."""

from pathlib import Path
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
from ..media.generation import preview_segment, write_preview
from ..workflow.loops import active_chunk
from .nodes import CATEGORY
from .timeline import FPS

preview_states = {}


def register_preview_routes(server):
    @server.routes.get("/mnodes/h3/preview")
    async def preview_state(request):
        node = request.query.get("node", "")
        state = preview_states.get(node)
        if state and state["clips"]:
            clip = state["clips"][0]
            directory = get_cache().root if clip["type"] == "input" else (
                Path(folder_paths.get_output_directory()) / clip["subfolder"])
            if not (directory / clip["filename"]).is_file():
                preview_states.pop(node, None)
                state = None
        return web.json_response(state, headers={"Cache-Control": "no-store"})


def clip_info(path, duration, *, saved=False, **extra):
    subfolder = path.parent.relative_to(folder_paths.get_output_directory()).as_posix() if saved else "cache"
    return {"filename": path.name, "subfolder": subfolder, "type": "output" if saved else "input",
            "duration": duration, **extra}


class PreviewSession:
    def __init__(self, node, workspace):
        self.node = node
        self.workspace = workspace
        self.run = uuid.uuid4().hex
        self.prefix = f"preview-{self.run[:8]}"
        self.clips = []
        self.revision = 0
        self.vae = None
        self.last_update = 0
        self.draft_slot = 0

    def publish(self, draft=None, *, finished=False, stopped=False):
        self.revision += 1
        state = {"node": self.node, "run": self.run, "revision": self.revision,
                 "clips": self.clips + ([draft] if draft else []), "finished": finished,
                 "stopped": stopped}
        preview_states[self.node] = state
        PromptServer.instance.send_sync("mnodes.h3_preview", state)

    def append(self, segment, index):
        target = self.workspace / f"{self.prefix}-chunk-{index}.mp4"
        preview_segment(segment.path, target, segment.first, segment.count, FPS)
        self.clips.append(clip_info(target, segment.count / FPS))
        self.publish()

    def close(self, movie, frame_count, *, stopped=False, saved=False):
        self.vae = None
        if preview_states.get(self.node, {}).get("run") == self.run:
            if movie is not None:
                self.clips = [clip_info(movie, frame_count / FPS, saved=saved)]
            self.publish(finished=True, stopped=stopped)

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


def with_sampling_preview(positive, iteration):
    if not folder_paths.get_full_path("vae_approx", "taeh3.safetensors"):
        return positive
    preview = iteration.run.preview

    def sample(executor, noise, latent_image, sampler, sigmas, denoise_mask, callback, disable_pbar, seed, latent_shapes):
        model = executor.class_obj.model_patcher
        def update(step, x0, x, steps):
            if callback is not None:
                callback(step, x0, x, steps)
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
            description="Connect to the sampler's positive conditioning to show CPU TinyVAE drafts on H3 Chunk End.",
            hidden=[io.Hidden.unique_id, io.Hidden.dynprompt],
            inputs=[io.Conditioning.Input("positive")], outputs=[io.Conditioning.Output("positive")])

    @classmethod
    def execute(cls, positive):
        prompt = cls.hidden.dynprompt
        iteration = active_chunk(prompt, cls.hidden.unique_id)
        return io.NodeOutput(with_sampling_preview(positive, iteration))
