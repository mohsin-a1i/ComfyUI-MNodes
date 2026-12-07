"""Chunk-local pixel plates, H3 temporal masks, and protected video prefixes."""

import torch
import torch.nn.functional as F
from comfy.nested_tensor import NestedTensor
from comfy.utils import reshape_mask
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


def apply_placements(config, chunk, placements, positive, latent, *, protected_audio=None):
    active = tuple(p for p in placements if p.start < chunk.emit_end and p.start + p.duration > chunk.start)
    if any(p.kind == "audio" for p in active) and config.audio_vae is None:
        raise ValueError("Connect the audio VAE to apply audio placements.")
    if any(p.kind != "audio" for p in active) and config.video_vae is None:
        raise ValueError("Connect the video VAE to apply image or video placements.")
    encoded = {}
    if any(not p.is_guide for p in active):
        latent = compose_latent(config, chunk, active, latent, encoded, protected_audio=protected_audio)
    return add_guides(config, chunk, active, positive, latent, encoded), latent


def restore_protected_latent(original, sampled):
    mask = original.get("noise_mask")
    if mask is None:
        return sampled

    source, current = original["samples"], sampled["samples"]
    if not source.is_nested or not current.is_nested:
        raise ValueError("Connect the original and sampled H3 audio/video latents.")

    masks = mask.unbind() if mask.is_nested else (mask, None)
    restored = []
    for clean, partial, region in zip(source.unbind(), current.unbind(), masks, strict=True):
        if clean.shape != partial.shape:
            raise ValueError("The original and sampled H3 latents must have the same shape.")
        if region is None:
            restored.append(partial)
            continue
        if (region.ndim != partial.ndim or region.shape[2:] != partial.shape[2:]
                or region.shape[0] not in (1, partial.shape[0])
                or region.shape[1] not in (1, partial.shape[1])):
            region = reshape_mask(region.float(), partial.shape)
        # Only zero-mask regions are fixed. Keep the solver state everywhere else.
        fixed = region.to(device=partial.device) == 0
        restored.append(torch.where(fixed, clean.to(partial), partial))
    return {**sampled, "samples": NestedTensor(tuple(restored)), "noise_mask": mask}


def placement_frames(config, placement, start, length):
    if placement.kind == "image":
        return read_image(placement.media, config.width, config.height, crop=placement.crop)
    return read_video_window(placement.media, start, length, config.width, config.height,
                             crop=placement.crop, rgb16=True)


def guide_key(placement, start, length):
    return id(placement.media), placement.crop, start, length


def encode_aligned(config, chunk, sources, video, video_mask, encoded):
    placement, (first, last) = sources[0]
    length = last - first
    local = first - chunk.start
    if placement.mask is not None or local % 17 or (length != 1 and length % 17 != 5):
        return None
    source_start = first - placement.start
    samples = config.video_vae.encode(placement_frames(config, placement, source_start, length))
    start_token = local // 17 * len(FRAME_PER_TOKEN)
    tokens = 1 if length == 1 else h3.video_latent_t(length)
    if samples.shape[:2] != video.shape[:2] or samples.shape[2] != tokens or samples.shape[3:] != video.shape[3:]:
        raise ValueError("Video VAE does not produce the expected MiniMax H3 latent shape.")
    video = video.clone()
    video[:, :, start_token:start_token + tokens] = samples.to(video)
    video_mask[:, :, start_token:start_token + tokens] = 0 if placement.mode == "protect" else 1
    if encoded is not None:
        encoded[guide_key(placement, source_start, length)] = samples
    return video


def compose_latent(config, chunk, placements, latent, shared=None, *, protected_audio=None):
    video, audio = latent["samples"].unbind()
    existing = latent.get("noise_mask")
    video_mask, audio_mask = existing.unbind() if existing is not None and existing.is_nested else (existing, None)
    shape = (video.shape[0], 1, *video.shape[2:])
    video_mask = (reshape_mask(video_mask, shape).to(video.device).clone() if video_mask is not None
                  else torch.ones(shape, device=video.device))
    count = chunk.end - chunk.start
    sources, outpaint_sources = [], []
    for placement in placements:
        if placement.kind in ("video", "image", "outpaint_video") and not placement.is_guide:
            bounds = intersection(placement, placement.duration, chunk)
            if bounds:
                first, last = bounds[0], min(bounds[1], chunk.emit_end)
                if first < last:
                    target = outpaint_sources if placement.kind == "outpaint_video" else sources
                    target.append((placement, (first, last)))
    aligned = encode_aligned(config, chunk, sources, video, video_mask, shared) if len(sources) == 1 and not outpaint_sources else None
    if aligned is not None:
        video = aligned
    elif sources:
        plate = torch.zeros(count, config.height, config.width, 3)
        mask = torch.ones(count, config.height, config.width)
        covered = torch.zeros(count, dtype=torch.float32)
        for placement, (first, last) in sources:
            source_start, local, length = first-placement.start, first-chunk.start, last-first
            images = placement_frames(config, placement, source_start, length)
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
            covered[local:local+length] = 1
        valid = chunk.emit_end-chunk.start
        if valid < count:
            plate[valid:] = plate[valid-1]
            mask[valid:] = mask[valid-1]
            covered[valid:] = covered[valid-1]
        encoded = config.video_vae.encode(plate)
        if tuple(encoded.shape) != tuple(video.shape):
            raise ValueError("Video VAE does not produce the expected MiniMax H3 latent shape.")
        placed_mask = reduce_mask(mask, video.shape[-2], video.shape[-1]).to(video.device)
        if placed_mask.shape[2] != video.shape[2]:
            raise ValueError("Mask timing does not match the MiniMax H3 VAE.")
        touched = reduce_mask(covered[:, None, None], 1, 1).to(device=video.device, dtype=torch.bool)
        video = torch.where(touched, encoded.to(video), video)
        video_mask = torch.where(touched, placed_mask, video_mask)
    elif outpaint_sources:
        video = video.clone()
    for placement, (first, last) in outpaint_sources:
        video, video_mask = place_outpaint(config, chunk, placement, first, last, video, video_mask)
    audio, audio_mask = compose_audio(config, chunk, placements, audio, audio_mask, protected_audio=protected_audio)
    return {**latent, "samples": NestedTensor((video, audio)), "noise_mask": NestedTensor((video_mask, audio_mask))}


def place_outpaint(config, chunk, placement, first, last, video, video_mask):
    source = placement.media
    x, y, right, bottom = placement.padding
    _, _, width, height = placement.crop
    if (width + x + right, height + y + bottom) != (config.width, config.height):
        raise ValueError("Connect H3 Place Video for Outpainting's width and height to MiniMax H3 Reference to Video.")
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


def compose_audio(config, chunk, placements, audio, audio_mask=None, *, protected_audio=None):
    sources = [p for p in placements if p.kind == "audio" and not p.is_guide
               and intersection(p, p.duration, chunk)]
    if not sources:
        return audio, audio_mask if audio_mask is not None else torch.ones(1, 1, 1, audio.shape[-1], device=audio.device)
    rate = config.audio_vae.audio_sample_rate
    hop = rate // h3.AUDIO_LATENT_FPS
    samples = audio.shape[-1] * hop
    plate = torch.zeros(1, 2, samples)
    mask = torch.ones(1, 1, samples)
    covered = torch.zeros_like(mask)
    for placement in sources:
        first, last = intersection(placement, placement.duration, chunk)
        last = min(last, chunk.emit_end)
        if first >= last:
            continue
        wave = fit_audio(read_audio_window(placement.media, first-placement.start, last-first), rate)
        start = round(first*rate/FPS) - round(chunk.start*rate/FPS)
        if placement.mode == "protect" and protected_audio is not None:
            # Preserve the video interval even when the audio latent grid ends a little early.
            span = round(last*rate/FPS) - round(first*rate/FPS)
            protected_audio.append((start, rate, wave[..., :span]))
        length = min(wave.shape[-1], samples-start)
        if length <= 0:
            continue
        owned = mask[:, :, start:start+length] < 1
        if placement.mode == "protect" and torch.any(owned):
            raise ValueError("Two protected audio placements overlap.")
        plate[:, :, start:start+length] = torch.where(owned, plate[:, :, start:start+length], wave[..., :length])
        mask[:, :, start:start+length] = torch.where(owned, 0., 1. if placement.mode == "regenerate" else 0.)
        covered[:, :, start:start+length] = 1
    encoded = config.audio_vae.encode(plate.movedim(1, -1))
    if tuple(encoded.shape) != tuple(audio.shape):
        raise ValueError("Audio VAE does not produce the expected MiniMax H3 latent shape.")
    touched = F.max_pool1d(covered, hop, hop)[:, :, None].to(device=audio.device, dtype=torch.bool)
    placed_mask = F.max_pool1d(mask, hop, hop)[:, :, None].to(audio.device)
    if audio_mask is not None:
        audio_mask = reshape_mask(audio_mask, (audio.shape[0], 1, *audio.shape[2:])).to(audio.device)
        placed_mask = torch.where(touched, placed_mask, audio_mask)
    return torch.where(touched, encoded.to(audio), audio), placed_mask


def add_encoded_guide(positive, frame, samples):
    keyframes = [*positive[0][1].get("minimax_keyframes", ()), {"resolved_frame_index": frame, "latent": samples}]
    return conditioning_set_values(positive, {"minimax_keyframes": keyframes})


def add_guides(config, chunk, placements, positive, latent, shared=None):
    shared = shared or {}
    for placement in placements:
        if not placement.is_guide:
            continue
        if placement.kind == "image":
            if chunk.start <= placement.start < chunk.emit_end:
                frame = placement.start - chunk.start
                encoded = shared.get(guide_key(placement, 0, 1))
                if encoded is not None:
                    positive = add_encoded_guide(positive, frame, encoded)
                else:
                    positive = h3.MiniMaxH3AddGuide.execute(positive=positive, latent=latent,
                        frame_idx=frame, vae=config.video_vae, image=placement_frames(config, placement, 0, 1))[0]
            continue
        from_audio = placement.kind == "audio"
        bounds = intersection(placement, placement.duration, chunk)
        if not bounds:
            continue
        first = bounds[0]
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
                source_start = first - placement.start
                encoded = shared.get(guide_key(placement, source_start, length)) if padded_length == length else None
                if encoded is not None:
                    positive = add_encoded_guide(positive, first - chunk.start, encoded)
                    first += length
                    continue
                frames = placement_frames(config, placement, source_start, length)
                if padded_length > length:
                    frames = torch.cat((frames, frames[-1:].expand(padded_length-length, -1, -1, -1)))
                kwargs.update(image=frames, vae=config.video_vae)
            positive = h3.MiniMaxH3AddGuide.execute(**kwargs)[0]
            first += length
    return positive
