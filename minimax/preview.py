"""Run-only playback of completed chunks and a bounded TinyVAE draft."""

from pathlib import Path
import logging
import time
import uuid

from aiohttp import web
from comfy_api.latest import io
from comfy.patcher_extension import WrappersMP
import comfy.utils
from comfy.sd import VAE
import folder_paths
from server import PromptServer
import torch
import torch.nn.functional as F

from ..media.cache import FileKey, get_cache
from ..media.generation import retire_preview, write_preview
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
    if isinstance(path, FileKey):
        path = path.path
    subfolder = path.parent.relative_to(folder_paths.get_output_directory()).as_posix() if saved else "cache"
    return {"filename": path.name, "subfolder": subfolder, "type": "output" if saved else "input",
            "duration": duration, **extra}


class PreviewSession:
    def __init__(self, node):
        self.node = node
        self.run = uuid.uuid4().hex
        self.revision = 0
        self.clip = None

    def publish(self, *, finished=False, stopped=False):
        self.revision += 1
        state = {"node": self.node, "run": self.run, "revision": self.revision,
                 "clips": [self.clip] if self.clip else [], "finished": finished,
                 "stopped": stopped}
        preview_states[self.node] = state
        PromptServer.instance.send_sync("mnodes.h3_preview", state)

    def completed(self, movie, frame_count):
        self.clip = clip_info(movie, frame_count / FPS, revision=self.revision + 1)
        self.publish()

    def close(self, movie, frame_count, *, stopped=False, saved=False):
        if preview_states.get(self.node, {}).get("run") == self.run:
            if movie is not None:
                self.clip = clip_info(movie, frame_count / FPS, saved=saved, revision=self.revision + 1)
            self.publish(finished=True, stopped=stopped)


class TinyVAEPreviewSession(PreviewSession):
    def __init__(self, node, vae_path):
        super().__init__(node)
        self.vae_path = vae_path
        self.vae = None
        self.draft_file = None
        self.last_update = 0

    def finish(self, *, stopped):
        self.vae = None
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
            self.vae = VAE(comfy.utils.load_torch_file(self.vae_path), device=torch.device("cpu"))
            self.vae.first_stage_model.show_progress_bar = False
        images = self.vae.decode(video)
        images = images.reshape(-1, *images.shape[-3:])
        images = images[chunk.emit_start - chunk.start:chunk.emit_end - chunk.start]
        target = get_cache().allocate("draft-preview", ".mp4")
        write_preview(target, images)
        previous, self.draft_file = self.draft_file, target
        self.clip = clip_info(target, len(images) / FPS, rough=True, chunk=chunk.index + 1,
                              step=step + 1, steps=steps, revision=self.revision + 1)
        self.publish()
        if previous is not None:
            retire_preview(previous, PromptServer.instance.loop)


def with_sampling_preview(model, preview, chunk):
    def sample(executor, noise, latent_image, sampler, sigmas, denoise_mask, callback, disable_pbar, seed, latent_shapes):
        def update(step, x0, x, steps):
            if callback is not None:
                callback(step, x0, x, steps)
            preview.draft(executor.class_obj.model_patcher, x0, latent_shapes, chunk, step, steps)

        return executor(noise, latent_image, sampler, sigmas, denoise_mask, update, disable_pbar, seed,
                        latent_shapes=latent_shapes)

    patched = model.clone()
    patched.add_wrapper_with_key(WrappersMP.OUTER_SAMPLE, "mnodes.h3.preview", sample)
    return patched


class H3TinyVAEPreview(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MNodesH3TinyVAEPreview", display_name="H3 TinyVAE Preview", category=CATEGORY,
            description="Connect both outputs to the sampler you want to preview. Shows CPU TinyVAE drafts here during sampling.",
            hidden=[io.Hidden.unique_id, io.Hidden.dynprompt],
            inputs=[io.Model.Input("model"), io.Latent.Input("latent")],
            outputs=[io.Model.Output("model"), io.Latent.Output("latent")])

    @classmethod
    def execute(cls, model, latent):
        prompt, node_id = cls.hidden.dynprompt, cls.hidden.unique_id
        iteration = active_chunk(prompt, node_id)
        display_id = str(prompt.get_display_node_id(node_id))
        previews = iteration.run.draft_previews
        if display_id not in previews:
            path = folder_paths.get_full_path("vae_approx", "taeh3.safetensors")
            previews[display_id] = TinyVAEPreviewSession(display_id, path)
            previews[display_id].publish()
            if path is None:
                logging.warning("[MNodes H3] TinyVAE preview needs models/vae_approx/taeh3.safetensors.")
        preview = previews[display_id]
        if preview.vae_path is not None:
            model = with_sampling_preview(model, preview, iteration.chunk)
        return io.NodeOutput(model, latent)
