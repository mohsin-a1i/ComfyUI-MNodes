"""Chunk-local pixel plates, H3 temporal masks, and protected video prefixes."""

import torch
import torch.nn.functional as F
from comfy.nested_tensor import NestedTensor
from comfy.ldm.minimax.model import FRAME_PER_TOKEN
from comfy_extras import nodes_minimax_h3 as h3
from node_helpers import conditioning_set_values

from ..media.windows import fit_audio, read_audio_window, read_image, read_mask_window, read_video_window
from .timeline import FPS, intersection


def reduce_mask(mask, height, width):
    # White means editable. A token is protected only when every contributing pixel/frame is black.
    spatial = F.adaptive_max_pool2d(mask[:, None].float(), (height, width))[:, 0]
    result, cursor, index = [], 0, 0
    while cursor < len(mask):
        end = min(len(mask), cursor + FRAME_PER_TOKEN[index % len(FRAME_PER_TOKEN)])
        result.append(spatial[cursor:end].amax(dim=0))
        cursor, index = end, index + 1
    return torch.stack(result)[None, None]


def compose_latent(config, chunk, placements, latent, previous=None):
    video, audio = latent["samples"].unbind()
    count = chunk.end - chunk.start
    sources, outpaint_sources = [], []
    for placement in placements.items:
        if placement.kind in ("video", "image", "outpaint_video") and not placement.is_guide:
            bounds = intersection(placement, placement.duration, chunk)
            if bounds:
                first, last = bounds[0], min(bounds[1], chunk.emit_end)
                if first < last:
                    target = outpaint_sources if placement.kind == "outpaint_video" else sources
                    target.append((placement, (first, last)))
    if sources:
        plate = torch.zeros(count, config.height, config.width, 3)
        mask = torch.ones(count, config.height, config.width)
        for placement, (first, last) in sources:
            source_start, local, length = first-placement.start, first-chunk.start, last-first
            if placement.kind == "image":
                images = read_image(placement.media, config.width, config.height, crop=placement.crop)
            else:
                images = read_video_window(placement.media, source_start, length, config.width, config.height, crop=placement.crop)
            if placement.mask is not None:
                values = read_mask_window(placement.mask, source_start, length, config.width, config.height,
                                          crop=placement.crop, source_size=placement.source_size)
            else:
                values = torch.full((length, config.height, config.width), 1.0 if placement.mode == "regenerate" else 0.0)
            if placement.kind == "image" and local % 17 and torch.any(values < 1):
                raise ValueError("Protected images must be on H3's 17-frame boundaries; use guide mode at other frames.")
            owned = mask[local:local+length] < 1
            conflict = owned & (values < 1)
            conflict[:max(0, chunk.emit_start-first)] = False
            if torch.any(conflict):
                raise ValueError("Two protected placements overlap; separate their protected regions.")
            plate[local:local+length] = torch.where(owned[..., None], plate[local:local+length], images)
            mask[local:local+length] = torch.where(owned, mask[local:local+length], values)
        valid = chunk.emit_end-chunk.start
        if valid < count:
            plate[valid:] = plate[valid-1]
            mask[valid:] = mask[valid-1]
        encoded = config.video_vae.encode(plate)
        if tuple(encoded.shape) != tuple(video.shape):
            raise ValueError("Video VAE does not produce the expected MiniMax H3 latent shape.")
        video = encoded.to(video)
        video_mask = reduce_mask(mask, video.shape[-2], video.shape[-1]).to(video.device)
        if video_mask.shape[2] != video.shape[2]:
            raise ValueError("Mask timing does not match the MiniMax H3 VAE.")
    else:
        video_mask = torch.ones(1, 1, video.shape[2], video.shape[3], video.shape[4], device=video.device)
    for placement, (first, last) in outpaint_sources:
        video, video_mask = place_outpaint(config, chunk, placement, first, last, video, video_mask)
    if previous is not None:
        # The preceding chunk owns the overlap, including protection applied during that generation.
        steps = previous.shape[2]
        if previous.shape[:2] != video.shape[:2] or previous.shape[3:] != video.shape[3:] or steps > video.shape[2]:
            raise ValueError("Overlap geometry does not match the current chunk.")
        video[:, :, :steps] = previous.to(video)
        video_mask[:, :, :steps] = 0
    audio, audio_mask = compose_audio(config, chunk, placements, audio)
    return {"samples": NestedTensor((video, audio)), "noise_mask": NestedTensor((video_mask, audio_mask))}


def place_outpaint(config, chunk, placement, first, last, video, video_mask):
    source = placement.media
    x, y, right, bottom = placement.padding
    _, _, width, height = placement.crop
    if (width + x + right, height + y + bottom) != (config.width, config.height):
        raise ValueError("Connect H3 Place Video for Outpainting's width and height outputs to H3 Chunked Ref2VA.")
    count, local, length = chunk.end - chunk.start, first - chunk.start, last - first
    frames = read_video_window(source, first - placement.start, length, crop=placement.crop)
    plate = torch.zeros(count, frames.shape[1], frames.shape[2], 3)
    plate[local:local+length] = frames
    mask = torch.ones(count, config.height, config.width)
    mask[local:local+length, y:y+height, x:x+width] = 0
    valid = chunk.emit_end - chunk.start
    if valid < count:
        plate[valid:] = plate[valid-1]
        mask[valid:] = mask[valid-1]
    encoded = config.video_vae.encode(plate).to(video)
    values = reduce_mask(mask, video.shape[-2], video.shape[-1]).to(video.device)
    left, top = x // 16, y // 16
    region = (..., slice(top, top + encoded.shape[-2]), slice(left, left + encoded.shape[-1]))
    owned = video_mask[region] < 1
    conflict = owned & (values[region] < 1)
    if chunk.index:
        conflict[:, :, :h3.video_latent_t(chunk.emit_start - chunk.start)] = False
    if torch.any(conflict):
        raise ValueError("Two protected placements overlap; separate their protected regions.")
    video[region] = torch.where(owned, video[region], encoded)
    video_mask[region] = torch.where(owned, video_mask[region], values[region])
    return video, video_mask


def compose_audio(config, chunk, placements, audio):
    sources = [p for p in placements.items if p.kind == "audio" and not p.is_guide
               and intersection(p, p.duration, chunk)]
    if not sources:
        return audio, torch.ones(1, 1, 1, audio.shape[-1], device=audio.device)
    rate = config.audio_vae.audio_sample_rate
    hop = rate // h3.AUDIO_LATENT_FPS
    samples = audio.shape[-1] * hop
    plate = torch.zeros(1, 2, samples)
    mask = torch.ones(1, 1, samples)
    for placement in sources:
        first, last = intersection(placement, placement.duration, chunk)
        last = min(last, chunk.emit_end)
        if first >= last:
            continue
        wave = fit_audio(read_audio_window(placement.media, first-placement.start, last-first), rate)
        start = round(first*rate/FPS) - round(chunk.start*rate/FPS)
        length = min(wave.shape[-1], samples-start)
        if length <= 0:
            continue
        owned = mask[:, :, start:start+length] < 1
        if placement.mode == "protect" and torch.any(owned):
            raise ValueError("Two protected audio placements overlap.")
        plate[:, :, start:start+length] = torch.where(owned, plate[:, :, start:start+length], wave[..., :length])
        mask[:, :, start:start+length] = torch.where(owned, 0., 1. if placement.mode == "regenerate" else 0.)
    encoded = config.audio_vae.encode(plate.movedim(1, -1))
    if tuple(encoded.shape) != tuple(audio.shape):
        raise ValueError("Audio VAE does not produce the expected MiniMax H3 latent shape.")
    return encoded.to(audio), F.max_pool1d(mask, hop, hop)[:, :, None].to(audio.device)


def add_guides(config, chunk, placements, positive, latent, previous=None):
    if previous is not None:
        # Give H3 a time-aligned guide to the previous chunk's generated frames.
        keyframes = [{"resolved_frame_index": 0, "latent": previous},
                     *positive[0][1].get("minimax_keyframes", [])]
        positive = conditioning_set_values(positive, {"minimax_keyframes": keyframes})
    for placement in placements.items:
        if not placement.is_guide:
            continue
        if placement.kind == "image":
            if chunk.emit_start <= placement.start < chunk.emit_end:
                positive = h3.MiniMaxH3AddGuide.execute(positive=positive, latent=latent,
                    frame_idx=placement.start-chunk.start, vae=config.video_vae,
                    image=read_image(placement.media, config.width, config.height, crop=placement.crop))[0]
            continue
        from_audio = placement.kind == "audio"
        bounds = intersection(placement, placement.duration, chunk)
        if not bounds:
            continue
        first = max(bounds[0], chunk.emit_start) if from_audio else bounds[0]
        last = min(bounds[1], chunk.emit_end)
        while first < last:
            remaining = last-first
            length = 1 if remaining < 5 else 5 + ((remaining-5)//17)*17
            kwargs = {"positive": positive, "latent": latent, "frame_idx": first-chunk.start}
            if from_audio:
                kwargs.update(audio=read_audio_window(placement.media, first-placement.start, last-first), audio_vae=config.audio_vae)
                length = last-first
            else:
                padded_length = max(5, remaining)
                padded_length += (5-padded_length) % 17
                padding = chunk.end-chunk.emit_end if last == chunk.emit_end else 0
                if remaining > 1 and padded_length <= remaining+padding:
                    length = remaining
                else:
                    padded_length = length
                frames = read_video_window(placement.media, first-placement.start, length, config.width, config.height,
                                           crop=placement.crop)
                if padded_length > length:
                    frames = torch.cat((frames, frames[-1:].expand(padded_length-length, -1, -1, -1)))
                kwargs.update(image=frames, vae=config.video_vae)
            positive = h3.MiniMaxH3AddGuide.execute(**kwargs)[0]
            first += length
    return positive
