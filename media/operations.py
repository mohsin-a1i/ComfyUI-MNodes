"""Resize bounded image tensors."""

import torch.nn.functional as F


def resize(images, width, height, *, cover=False, interpolation="bilinear"):
    source_height, source_width = images.shape[-3:-1]
    if (source_width, source_height) == (width, height):
        return images
    target_width, target_height = width, height
    if cover:
        scale = max(width / source_width, height / source_height)
        target_width, target_height = round(source_width * scale), round(source_height * scale)
    result = F.interpolate(images.movedim(-1, 1), size=(target_height, target_width),
                           mode=interpolation, align_corners=False).movedim(1, -1)
    if cover:
        left, top = (target_width - width) // 2, (target_height - height) // 2
        return result[:, top:top + height, left:left + width]
    return result
