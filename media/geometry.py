"""Shared crop and resize geometry for image and video loaders."""

import math


def minimax_crop(width, height):
    source_width, source_height = width // 32 * 32, height // 32 * 32
    if not source_width or not source_height:
        raise ValueError("MiniMax placement requires a source at least 32 pixels wide and high.")
    return ((width - source_width) // 2, (height - source_height) // 2, source_width, source_height)


def outpaint_geometry(width, height, left, top, right, bottom):
    if any(value < 0 or value % 32 for value in (left, top, right, bottom)):
        raise ValueError("Outpainting padding must be non-negative multiples of 32.")
    crop = minimax_crop(width, height)
    return {"crop": crop,
            "width": crop[2] + left + right, "height": crop[3] + top + bottom}


def geometry(width, height, crop, megapixels=0, format="none", video=False):
    x, y, w, h = map(float, crop)
    megapixels = float(megapixels)
    if not all(map(math.isfinite, (x, y, w, h, megapixels))) or megapixels < 0 or megapixels > 64:
        raise ValueError("Megapixels must be between 0 and 64 and crop values must be finite.")
    if width <= 0 or height <= 0 or min(x, y, w, h) < 0 or not w or not h or x + w > 1.000001 or y + h > 1.000001:
        raise ValueError("Crop must be a non-empty rectangle inside the media.")
    if format not in ("none", "minimax", "qwen image 2.1"):
        raise ValueError("Choose none, minimax or qwen image 2.1.")
    if video and (x, y, w, h) == (0, 0, 1, 1):
        left, top, cropped_w, cropped_h = 0, 0, width, height
    elif video:
        left, top = int(width * x / 2) * 2, int(height * y / 2) * 2
        cropped_w, cropped_h = int(width * w / 2) * 2, int(height * h / 2) * 2
    else:
        left, top = round(width * x), round(height * y)
        cropped_w, cropped_h = round(width * min(1, x + w)) - left, round(height * min(1, y + h)) - top
    if cropped_w <= 0 or cropped_h <= 0:
        raise ValueError("Crop is smaller than one pixel.")
    grid = 1 if format == "none" else 32
    if megapixels:
        pixels = megapixels * 1_000_000
        scale = math.sqrt(pixels / (cropped_w * cropped_h))
        ideal_w, ideal_h = cropped_w * scale, cropped_h * scale
        def candidates(value):
            low = max(grid, min(16384, math.floor(value / grid) * grid))
            high = max(grid, min(16384, math.ceil(value / grid) * grid))
            return {low, high}
        ratio = cropped_w / cropped_h
        def score(pair):
            area_error = abs(pair[0] * pair[1] / pixels - 1)
            aspect_error = abs(math.log((pair[0] / pair[1]) / ratio))
            return max(area_error, 1.05 * aspect_error), aspect_error, area_error
        target_w, target_h = min(((a, b) for a in candidates(ideal_w) for b in candidates(ideal_h)),
                                 key=score)
        scale = max(target_w / cropped_w, target_h / cropped_h)
        resized_w, resized_h = max(target_w, round(cropped_w * scale)), max(target_h, round(cropped_h * scale))
    else:
        target_w, target_h = cropped_w // grid * grid, cropped_h // grid * grid
        resized_w, resized_h = cropped_w, cropped_h
    if not target_w or not target_h:
        raise ValueError("The selected crop must be at least 32 pixels in each dimension for this format.")
    if resized_w > 16384 or resized_h > 16384:
        raise ValueError("The requested resize exceeds 16384 pixels on an axis.")
    return {"left": left, "top": top, "crop_width": cropped_w, "crop_height": cropped_h,
            "resized_width": resized_w, "resized_height": resized_h, "width": target_w, "height": target_h}
