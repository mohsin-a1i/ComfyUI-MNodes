"""Trim file-backed audio and prepare browser playback."""

from .cache import get_cache
from .ffmpeg import run_ffmpeg
from .paths import resolve_media
from .windows import sound_info, source_file


# MP3 previews use PCM so the browser can seek by sample.
PREVIEW_SUFFIXES = {".wav", ".flac", ".ogg", ".opus", ".m4a", ".aac"}
STANDALONE_SUFFIXES = PREVIEW_SUFFIXES | {".mp3"}


def prepare_audio(source, start=0, end=None, stream_index=0):
    path, offset, limit = source_file(source)
    duration = sound_info(path, stream_index)["duration"]
    available = min(limit or duration, duration - offset)
    if not 0 <= start < available or (end is not None and not end > start):
        raise ValueError("The end time must be after the start time within the audio duration.")
    end = min(available, end if end is not None else available) + offset
    start += offset
    if stream_index == 0 and start == 0 and end >= duration and path.suffix.lower() in STANDALONE_SUFFIXES:
        return get_cache().identify(path)
    return _cached_wav(path, stream_index, duration, start=start, end=end)


def prepare_audio_preview(source, stream_index=0):
    path = resolve_media(source)
    duration = sound_info(path, stream_index)["duration"]
    if stream_index == 0 and path.suffix.lower() in PREVIEW_SUFFIXES:
        return get_cache().identify(path)
    return _cached_wav(path, stream_index, duration)


def _cached_wav(path, stream_index, duration, *, start=0, end=None):
    end = duration if end is None else end

    def write(target):
        args = ["-ss", str(start), "-i", path, "-map", f"0:a:{stream_index}", "-vn"]
        if end < duration:
            args += ["-t", str(end - start)]
        run_ffmpeg([*args, "-c:a", "pcm_f32le", "-rf64", "auto", target])

    return get_cache().build("audio-trim", ".wav", write, sources=[path],
        settings={"start": float(start), "end": float(end), "stream": stream_index})
