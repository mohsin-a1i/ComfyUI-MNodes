"""Resolve user media within ComfyUI's input and output directories."""

import os
from pathlib import Path

import folder_paths

from .cache import FileKey, cache_token, get_cache

_VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v"}
_AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".opus", ".m4a", ".aac", ".aiff", ".wma", ".mka"}


def resolve_media(value):
    roots = {"input": Path(folder_paths.get_input_directory()).resolve(),
             "output": Path(folder_paths.get_output_directory()).resolve(),
             "cache": get_cache().root}
    name = str(value).strip().replace("\\", "/")
    path = Path(name)
    if path.is_absolute():
        path = path.resolve()
    else:
        kind, sep, relative = name.partition("/")
        if not sep or kind not in roots or ":" in relative:
            raise ValueError("Use an input/ or output/ filename.")
        path = (roots[kind] / relative).resolve()
    if not any(path.is_relative_to(root) for root in roots.values()):
        raise ValueError("Media must be inside ComfyUI input, output, or the MNodes cache.")
    if path.is_relative_to(roots["cache"]) and path.parent != roots["cache"]:
        raise ValueError("Only published cache media can be used as a source.")
    if not path.is_file():
        raise ValueError(f"Media file not found: {path.name}")
    return path


def source_fingerprint(source):
    value = source.path if not isinstance(source, FileKey) and hasattr(source, "path") else source
    if isinstance(value, (str, Path, FileKey)):
        if isinstance(value, str) and value.startswith(("https://", "http://")):
            return str(value), cache_token()
        try:
            revision = cache_token()
            path = resolve_media(value)
            stat = path.stat()
            return str(path), stat.st_size, stat.st_mtime_ns, revision
        except (ValueError, OSError):
            return float("nan")
    return float("nan")


def _audio_suggestions(roots, query, folders):
    audio, video = [], []
    limit = 100 - len(folders)
    for kind, root in roots.items():
        for directory, subdirs, names in os.walk(root):
            parent = Path(directory)
            if kind == "input" and parent == root:
                subdirs[:] = [name for name in subdirs if name.casefold() != "cache"]
            subdirs.sort(key=str.casefold)
            for name in sorted(names, key=str.casefold):
                if query not in name.casefold():
                    continue
                path = parent / name
                suffix = path.suffix.casefold()
                if suffix in _AUDIO_EXTENSIONS:
                    matches = audio
                elif suffix in _VIDEO_EXTENSIONS:
                    matches = video
                else:
                    continue
                if len(matches) < limit and path.resolve().is_relative_to(root):
                    matches.append(f"{kind}/{path.relative_to(root).as_posix()}")
                if len(audio) == limit:
                    return folders + audio
    return (folders + audio + video)[:100]


def list_media(query, media_kind):
    if media_kind not in {"video", "image", "audio", "cookies"}:
        return []
    query = query.strip().replace("\\", "/")
    roots = {"input": Path(folder_paths.get_input_directory()).resolve(),
             "output": Path(folder_paths.get_output_directory()).resolve()}
    if "/" not in query:
        query = query.casefold()
        folders = [kind + "/" for kind in roots if kind.startswith(query)]
        return _audio_suggestions(roots, query, folders) if media_kind == "audio" else folders
    kind, _, rest = query.partition("/")
    root = roots.get(kind.casefold())
    if root is None or ":" in rest:
        return []
    directory, _, prefix = rest.rpartition("/")
    parent = (root / directory).resolve()
    if not parent.is_relative_to(root) or not parent.is_dir():
        return []
    extensions = _VIDEO_EXTENSIONS
    if media_kind == "image":
        extensions = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff"}
    if media_kind == "audio":
        extensions = _AUDIO_EXTENSIONS | _VIDEO_EXTENSIONS
    result = []
    for entry in parent.iterdir():
        if not entry.name.casefold().startswith(prefix.casefold()) or not entry.resolve().is_relative_to(root):
            continue
        relative = entry.relative_to(root).as_posix()
        if entry.is_dir() and not (kind.casefold() == "input" and relative == "cache"):
            result.append(kind.lower() + "/" + relative + "/")
        elif entry.is_file() and (media_kind == "cookies" or entry.suffix.casefold() in extensions):
            result.append(kind.lower() + "/" + relative)
    return sorted(result, key=str.casefold)[:100]
