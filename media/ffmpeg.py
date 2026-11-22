"""Shared FFmpeg invocation and error reporting."""

import subprocess
from pathlib import Path
from imageio_ffmpeg._utils import FNAME_PER_PLATFORM, _get_bin_dir, get_platform


def bundled_ffmpeg():
    path = Path(_get_bin_dir()) / FNAME_PER_PLATFORM[get_platform()]
    if not path.is_file():
        raise RuntimeError("The imageio-ffmpeg package does not include an FFmpeg binary for this platform.")
    return str(path)


def run_ffmpeg(args, *, cancelled=None, input_data=None, capture=False):
    command = [bundled_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", *map(str, args)]
    if cancelled is not None:
        with subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE) as process:
            try:
                while True:
                    if cancelled.is_set():
                        raise InterruptedError("Preview request cancelled.")
                    try:
                        _, errors = process.communicate(timeout=.1)
                        break
                    except subprocess.TimeoutExpired:
                        continue
                if process.returncode:
                    raise ValueError(errors.decode(errors="replace").strip() or "Could not process media.")
            finally:
                if process.poll() is None:
                    process.kill()
                process.communicate()
        return
    result = subprocess.run(command, input=input_data,
                            stdout=subprocess.PIPE if capture else subprocess.DEVNULL, stderr=subprocess.PIPE)
    if result.returncode:
        raise ValueError(result.stderr.decode(errors="replace").strip() or "Could not process media.")
    return result.stdout


def geometry_filters(size):
    filters = [f"crop={size['crop_width']}:{size['crop_height']}:{size['left']}:{size['top']}:exact=1"]
    if (size["resized_width"], size["resized_height"]) != (size["crop_width"], size["crop_height"]):
        filters.append(f"scale={size['resized_width']}:{size['resized_height']}:flags=lanczos")
    if (size["width"], size["height"]) != (size["resized_width"], size["resized_height"]):
        filters.append(f"crop={size['width']}:{size['height']}:exact=1")
    return filters
