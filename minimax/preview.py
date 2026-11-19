"""Run-only playback of completed chunks and a bounded TinyVAE draft."""

import time
import uuid

from aiohttp import web
import comfy.sample
import comfy.utils
from comfy.sd import VAE
from comfy_extras.nodes_custom_sampler import Noise_EmptyNoise
import folder_paths
from server import PromptServer
import torch
import torch.nn.functional as F

from ..media.generation import preview_segment, write_preview
from .timeline import FPS

active_previews = {}


def register_preview_routes(server):
    @server.routes.get("/mnodes/h3/preview")
    async def preview_state(request):
        return web.json_response(active_previews.get(request.query.get("node", "")),
                                 headers={"Cache-Control": "no-store"})


def clip_info(path, duration, **extra):
    return {"filename": path.name, "subfolder": "cache", "type": "input", "duration": duration, **extra}


class H3Preview:
    def __init__(self, node):
        self.node = str(node)
        self.run = uuid.uuid4().hex
        self.clips = []
        self.revision = 0
        self.vae = None
        self.last_update = 0
        self.draft_slot = 0

    def publish(self, draft=None, stopped=False):
        self.revision += 1
        self.state = {"node": self.node, "run": self.run, "revision": self.revision,
                      "clips": self.clips + ([draft] if draft else []), "stopped": stopped}
        active_previews[self.node] = self.state
        PromptServer.instance.send_sync("mnodes.h3_preview", self.state)

    def start(self, workspace):
        self.workspace = workspace
        self.publish()

    def append(self, source, chunk):
        target = self.workspace / f"preview-chunk-{chunk.index}.mp4"
        preview_segment(source, target)
        self.clips.append(clip_info(target, (chunk.emit_end - chunk.emit_start) / FPS))
        self.publish()

    def finish(self, path, frames):
        self.clips = [clip_info(path, frames / FPS)]
        self.publish()
        if active_previews.get(self.node) is self.state:
            del active_previews[self.node]

    def stop(self):
        self.clips.clear()
        self.publish(stopped=True)
        if active_previews.get(self.node) is self.state:
            del active_previews[self.node]

    def draft(self, model, x0, shapes, chunk, step, steps):
        now = time.monotonic()
        if step and step + 1 != steps and now - self.last_update < 10:
            return
        self.last_update = now
        video = x0.unbind()[0] if x0.is_nested else comfy.utils.unpack_latents(x0, shapes)[0]
        video = model.model.process_latent_out(video.detach().float().cpu())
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
        target = self.workspace / f"preview-draft-{self.draft_slot}.mp4"
        self.draft_slot = 1 - self.draft_slot
        write_preview(target, images)
        self.publish(clip_info(target, len(images) / FPS, rough=True,
                               step=step + 1, steps=steps, revision=self.revision + 1))

    def sample(self, config, latent, positive, negative, seed, chunk, noise_source=None):
        samples = comfy.sample.fix_empty_latent_channels(config.model, latent["samples"],
            latent.get("downscale_ratio_spacial"), latent.get("downscale_ratio_temporal"))
        noise_source = noise_source or Noise_EmptyNoise()
        noise = noise_source.generate_noise({**latent, "samples": samples})
        shapes = [value.shape for value in samples.unbind()]
        progress = comfy.utils.ProgressBar(len(config.sigmas) - 1)

        def update(step, x0, x, steps):
            progress.update_absolute(step + 1, steps)
            self.draft(config.model, x0, shapes, chunk, step, steps)

        result = comfy.sample.sample_custom(config.model, noise, config.cfg, config.sampler, config.sigmas,
            positive, negative, samples, noise_mask=latent.get("noise_mask"), callback=update,
            disable_pbar=not comfy.utils.PROGRESS_BAR_ENABLED, seed=seed)
        return {"samples": result}
