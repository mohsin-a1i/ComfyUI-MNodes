"""Resolve user media within ComfyUI's input and output directories."""

from pathlib import Path

import folder_paths

from .cache import cache_token, get_cache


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
    value = source.path if hasattr(source, "path") else source
    if isinstance(value, (str, Path)):
        if str(value).startswith(("https://", "http://")):
            return str(value), cache_token()
        try:
            revision = cache_token()
            path = resolve_media(value)
            stat = path.stat()
            return str(path), stat.st_size, stat.st_mtime_ns, revision
        except (ValueError, OSError):
            return float("nan")
    return float("nan")


def list_media(query, media_kind):
    if media_kind not in {"video", "audio", "image", "cookies"}:
        return []
    query = query.strip().replace("\\", "/")
    roots = {"input": Path(folder_paths.get_input_directory()).resolve(),
             "output": Path(folder_paths.get_output_directory()).resolve()}
    if "/" not in query:
        return [kind + "/" for kind in roots if kind.startswith(query.casefold())]
    kind, _, rest = query.partition("/")
    root = roots.get(kind.casefold())
    if root is None or ":" in rest:
        return []
    directory, _, prefix = rest.rpartition("/")
    parent = (root / directory).resolve()
    if not parent.is_relative_to(root) or not parent.is_dir():
        return []
    extensions = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v"}
    if media_kind == "audio":
        extensions |= {".wav", ".mp3", ".flac", ".ogg", ".opus", ".m4a", ".aac", ".aiff", ".aif", ".wma"}
    elif media_kind == "image":
        extensions = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff"}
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
