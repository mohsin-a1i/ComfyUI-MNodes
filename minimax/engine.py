"""Sequential native H3 sampling. Only file paths survive each chunk's scope."""

import math

import torch
import torch.nn.functional as F
import comfy.memory_management
import comfy.model_management
import comfy.model_prefetch
import comfy_aimdo.model_vbar
from comfy_extras.nodes_audio import vae_decode_audio
from comfy_extras.nodes_custom_sampler import SamplerCustom
from comfy_extras import nodes_minimax_h3 as h3
from nodes import ConditioningZeroOut

from ..media.cache import get_cache
from ..media.generation import assemble_movie, load_overlap, save_overlap, write_segment
from ..media.windows import read_audio_window, read_image, read_video_window, sound_info, video_info
from .diagnostics import MemoryDiagnostics
from .latent import add_guides, compose_latent
from .timeline import FPS, Placements, chunks


def validate_config(config):
    if config.width < 32 or config.height < 32 or config.width % 32 or config.height % 32:
        raise ValueError("MiniMax width and height must be multiples of 32.")
    if len(config.sigmas) < 2:
        raise ValueError("Connect a non-empty sampling schedule.")
    validate_references(config)


def validate_references(config):
    for _, source in config.videos:
        if round(video_info(source)["duration"] * FPS) < 5:
            raise ValueError("MiniMax H3 reference videos need at least 5 frames.")
    video_slots = {name.rsplit("_", 1)[-1] for name, _ in config.videos}
    if any(name.rsplit("_", 1)[-1] not in video_slots for name, _ in config.video_audios):
        raise ValueError("Each reference video soundtrack needs a video in the same numbered slot.")


def reference_windows(config, timeline, chunk):
    count = chunk.end-chunk.start
    valid = min(chunk.end, timeline.total_frames)-chunk.start
    videos, video_ends = {}, {}
    for name, source in config.videos:
        info = video_info(source)
        available = min(valid, round(info["duration"] * FPS) - chunk.start)
        # Overlap belongs to the preceding chunk; references must cover new frames to participate.
        if available < 5 or chunk.start + available <= chunk.emit_start:
            continue
        width, height = h3.adapt_canvas(info["width"], info["height"])
        if info["width"] * info["height"] < width * height:
            width = max(32, round(info["width"] / 32) * 32)
            height = max(32, round(info["height"] / 32) * 32)
        frames = read_video_window(source, chunk.start, available, width, height)
        if available == valid and valid < count:
            frames = torch.cat((frames, frames[-1:].expand(count-valid, -1, -1, -1)))
        videos[name] = frames
        video_ends[name.rsplit("_", 1)[-1]] = chunk.start + available
    def audios(items, paired=False):
        result = {}
        for name, source in items:
            end = min(chunk.start + valid, math.ceil(sound_info(source)["duration"] * FPS - 1e-5))
            if paired:
                end = min(end, video_ends.get(name.rsplit("_", 1)[-1], 0))
            if end <= chunk.emit_start:
                continue
            audio = read_audio_window(source, chunk.start, end - chunk.start)
            if end == chunk.start + valid and valid < count:
                rate = audio["sample_rate"]
                length = round(chunk.end * rate / FPS)-round(chunk.start * rate / FPS)
                audio["waveform"] = F.pad(audio["waveform"], (0, max(0, length-audio["waveform"].shape[-1])))
            result[name] = audio
        return result
    return ({name: read_image(source) for name, source in config.images}, videos,
            audios(config.video_audios, paired=True), audios(config.audios))


def conditioning(config, timeline, chunk):
    images, videos, video_audios, audios = reference_windows(config, timeline, chunk)
    return h3.MiniMaxH3ReferenceToVideo.execute(clip=config.clip, vae=config.video_vae,
        audio_vae=config.audio_vae, prompt=config.prompt, width=config.width, height=config.height,
        length=chunk.end - chunk.start, ref_image_size="match",
        ref_images=images, ref_videos=videos, ref_video_audios=video_audios, ref_audios=audios)


def render_chunk(config, timeline, placements, chunk, workspace, save_tail, preview=None, diagnostics=None):
    diagnostics = diagnostics or MemoryDiagnostics()
    comfy.model_management.throw_exception_if_processing_interrupted()
    with diagnostics.stage("reference conditioning", chunk):
        positive, latent = conditioning(config, timeline, chunk)
    with diagnostics.stage("placements and guides", chunk):
        previous = load_overlap(workspace) if chunk.index else None
        latent = compose_latent(config, chunk, placements, latent, previous)
        positive = add_guides(config, chunk, placements, positive, latent, previous)
        del previous
        negative = ConditioningZeroOut().zero_out(positive)[0]
    seed = (config.seed + chunk.index) % (1 << 64)
    with diagnostics.stage("sampling and draft preview", chunk):
        if preview is None:
            sampled = SamplerCustom.execute(model=config.model, add_noise=False, noise_seed=seed, cfg=config.cfg,
                positive=positive, negative=negative, sampler=config.sampler, sigmas=config.sigmas, latent_image=latent)[0]
        else:
            sampled = preview.sample(config, latent, positive, negative, seed, chunk)
    del positive, negative, latent
    video, _ = sampled["samples"].unbind()
    if save_tail:
        steps = h3.video_latent_t(timeline.overlap_frames)
        save_overlap(workspace, video[:, :, -steps:])
    with diagnostics.stage("video decode", chunk):
        images = config.video_vae.decode(video)
    if images.ndim == 5:
        images = images.reshape(-1, *images.shape[-3:])
    with diagnostics.stage("audio decode", chunk):
        audio = vae_decode_audio(config.audio_vae, sampled)
    segment = workspace / f"chunk-{chunk.index:04}.mkv"
    with diagnostics.stage("write segment", chunk):
        write_segment(segment, images, audio, chunk)
    return segment


def render(config, timeline, placements=None, preview=None):
    validate_config(config)
    placements = placements or Placements()
    if not isinstance(placements, Placements):
        raise ValueError("Connect H3 placement nodes.")
    plan = chunks(timeline)
    diagnostics = MemoryDiagnostics()
    with get_cache().scratch("h3-generation") as workspace:
        if preview is not None:
            preview.start(workspace)
        try:
            segments = []
            for chunk in plan:
                segments.append(render_chunk(config, timeline, placements, chunk, workspace, chunk.index+1 < len(plan), preview, diagnostics))
                diagnostics.record("chunk tensors released", chunk)
                if preview is not None:
                    with diagnostics.stage("completed chunk preview", chunk):
                        preview.append(segments[-1], chunk)
                if chunk.index + 1 < len(plan) and comfy.memory_management.aimdo_enabled:
                    # Match the executor's node-boundary cleanup after chunk tensors leave scope.
                    with diagnostics.stage("between-chunk runtime cleanup", chunk):
                        comfy.model_prefetch.cleanup_prefetch_queues()
                        comfy.model_management.reset_cast_buffers()
                        comfy_aimdo.model_vbar.vbars_reset_watermark_limits()
            with diagnostics.stage("assemble movie"):
                path = assemble_movie(workspace, segments, timeline.total_frames)
            if preview is not None:
                preview.finish(path, timeline.total_frames)
            return path
        except BaseException:
            if preview is not None:
                preview.stop()
            raise
