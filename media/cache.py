"""Atomic, indexed disk cache shared by all MNodes media operations."""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import shutil
import threading
import time
import uuid
from weakref import WeakValueDictionary

import folder_paths


def file_digest(path):
    with open(path, "rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


@lru_cache(maxsize=256)
def _source_digest(path, size, modified, changed):
    return file_digest(path)


def source_record(path):
    path = Path(path).resolve()
    stat = path.stat()
    return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
            "sha256": _source_digest(str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)}


def _remove_file(path):
    try:
        path.unlink(missing_ok=True)
    except OSError:
        return False  # Windows players may hold a file open; retry at the next workflow start.
    return True


def _dependencies(entries, roots):
    keep, pending = set(roots), list(roots)
    while pending:
        for key in entries[pending.pop()]["dependencies"]:
            if key in entries and key not in keep:
                keep.add(key)
                pending.append(key)
    return keep


_thread_lock = threading.RLock()
_writer_locks = WeakValueDictionary()
_active_previews = {}
_reusable_files = ContextVar("mnodes_reusable_files", default=None)
_preview_write = ContextVar("mnodes_preview_write", default=False)

_RESULT_NAMES = {
    "download-video": "source-video",
    "video-trim-crop": "edited-source-video",
    "image-crop": "edited-source-image",
    "image-preview": "source-image-preview",
    "ingest-image": "source-image",
    "ingest-mask": "source-mask",
    "ingest-audio": "source-audio",
    "audio-trim": "edited-source-audio",
    "ingest-video-rgb16": "source-video",
    "ingest-encoded-video": "source-video",
    "ingest-native-video": "source-video",
}


@contextmanager
def reusable_files(requests):
    token = _reusable_files.set(requests)
    try:
        yield
    finally:
        _reusable_files.reset(token)


@contextmanager
def preview_writes():
    token = _preview_write.set(True)
    try:
        yield
    finally:
        _preview_write.reset(token)


class FileKey(os.PathLike):
    """An index key. Resolve its path only when passing it to file or native APIs."""

    def __init__(self, store, key):
        self.store = store
        self.key = key

    @property
    def path(self):
        return self.store.retrieve(self.key)

    def __fspath__(self):
        return str(self.path)

    __str__ = __fspath__

    def __eq__(self, other):
        if isinstance(other, FileKey):
            return (self.store.root, self.key) == (other.store.root, other.key)
        return NotImplemented

    def __hash__(self):
        return hash((self.store.root, self.key))


class MediaCache:
    """Allocate, publish, and resolve files through the cache index."""

    def __init__(self, root):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "index.json"

    def _path(self, relative):
        path = self.root / relative
        if (path.parent != self.root or path.is_symlink() or path.resolve().parent != self.root
                or path.name == "index.json" or path.name.startswith(".")):
            raise ValueError("Cache path is outside the MNodes cache.")
        return path

    @contextmanager
    def _index(self):
        with _thread_lock:
            if self.index_path.exists():
                index = json.loads(self.index_path.read_text(encoding="utf-8"))
                if index.get("owner") != "ComfyUI-MNodes":
                    raise ValueError("Unsupported cache/index.json; expected the MNodes cache index.")
            else:
                index = {"owner": "ComfyUI-MNodes", "revision": 0, "entries": {}}
            before = json.dumps(index, sort_keys=True)
            index.pop("infrastructure", None)
            index.pop("temporary", None)
            index.pop("workspace_counter", None)
            index.pop("file_counters", None)
            index["locks"] = {key: state for (root, key), state in _active_previews.items() if root == self.root}
            files = index.setdefault("files", {})
            legacy = index.pop("delete_next", ())
            if legacy:
                tracked = {record["file"] for table in ("entries", "files") for record in index[table].values()}
                for name in set(legacy) - tracked:
                    files[uuid.uuid4().hex] = {"file": name}
            yield index
            if not self.index_path.exists() or json.dumps(index, sort_keys=True) != before:
                pending = self.root / "index.pending"
                with pending.open("w", encoding="utf-8") as output:
                    json.dump(index, output, indent=2, sort_keys=True)
                    output.flush()
                    os.fsync(output.fileno())
                os.replace(pending, self.index_path)

    def _valid(self, entry):
        path = self._path(entry["file"])
        try:
            stat = path.stat()
            if stat.st_size != entry["size"] or stat.st_mtime_ns != entry["mtime_ns"]:
                return False
            if source_record(path)["sha256"] != entry["sha256"]:
                return False
            for source in entry["sources"]:
                if source_record(source["path"]) != source:
                    return False
        except FileNotFoundError:
            return False
        return True

    def _reuse(self, key, request):
        with self._index() as index:
            entry = index["entries"].get(key)
            if entry and self._valid(entry):
                if request:
                    entry["requests"] = sorted(set(entry.get("requests", [])) | {request})
                return FileKey(self, key)

    def find_requested(self, operation, **settings):
        requests = _reusable_files.get() or {}
        request = requests.get(f"{operation}-lookup", requests.get(operation))
        if request is None:
            return None
        with self._index() as index:
            for key, entry in index["entries"].items():
                if (entry["operation"] == operation and request in entry["requests"]
                        and all(entry["settings"].get(name) == value for name, value in settings.items())
                        and self._valid(entry)):
                    return FileKey(self, key)
        return None

    def retrieve(self, key):
        with self._index() as index:
            record = index["entries"].get(key) or index["files"].get(key)
            if record is None:
                raise FileNotFoundError("Media file key is no longer in the cache.")
            return self._path(record["file"])

    def identify(self, path):
        if path.parent == self.root:
            with self._index() as index:
                for table in ("entries", "files"):
                    for key, record in index[table].items():
                        if record["file"] == path.name:
                            return FileKey(self, key)
        return path

    def _filename(self, index, name, suffix):
        filename = name + suffix
        if Path(filename).name != filename or filename.startswith(".") or filename in {"index.json", "index.pending"}:
            raise ValueError("Invalid cache filename.")
        occupied = {record["file"] for table in ("entries", "files") for record in index[table].values()}
        path = self.root / filename
        number = 1
        while path.name in occupied or path.exists() or path.is_symlink():
            number += 1
            path = self.root / f"{name}-{number}{suffix}"
        return path

    def allocate(self, name, suffix, *, directory=False):
        key = uuid.uuid4().hex
        with self._index() as index:
            path = self._filename(index, name, suffix)
            index["files"][key] = {"file": path.name}
            if directory:
                index["files"][key]["directory"] = True
        if directory:
            path.mkdir()
        return FileKey(self, key)

    def _discard(self, record):
        path = self._path(record["file"])
        if record.get("directory") and path.is_dir():
            try:
                shutil.rmtree(path)
            except OSError:
                return False
            return True
        return _remove_file(path)

    def discard(self, ref):
        with self._index() as index:
            record = index["files"].get(ref.key)
            if record and self._discard(record):
                del index["files"][ref.key]
                return True
        return False

    def build(self, operation, suffix, producer, *, sources=(), settings=None, content=None):
        """Reuse matching files; only loader-scoped results survive the next sweep."""
        media_records = [source_record(path) for path in sources]
        identity = {"operation": operation, "format": suffix, "sources": media_records, "settings": settings, "content": content}
        key = hashlib.sha256(json.dumps(identity, sort_keys=True, allow_nan=False).encode()).hexdigest()
        writer_key = self.root, key
        name = _RESULT_NAMES.get(operation, operation)
        boundary = settings["boundary"] if operation == "video-frame" else None
        if boundary:
            name = "source-video"
        pending_name = f"{name}-{boundary}-frame" if boundary else name
        request = (_reusable_files.get() or {}).get(operation)
        with _thread_lock:
            writer = _writer_locks.setdefault(writer_key, threading.Lock())
        with writer:
            if cached := self._reuse(key, request):
                return cached
            with self._pending(operation, key, pending_name, suffix, media_records) as pending:
                target = pending.path
                producer(target)
                if not target.is_file() or not target.stat().st_size:
                    raise ValueError(f"{operation} did not produce a complete media file.")
                # Do not publish output made from a source that changed during processing.
                if media_records != [source_record(path) for path in sources]:
                    raise ValueError("The media source changed during processing; retry the workflow.")
                digest = file_digest(target)
                with self._index() as index:
                    del index["files"][pending.key]
                    stat = target.stat()
                    previous = index["entries"].get(key)
                    if previous:
                        index["files"][uuid.uuid4().hex] = {"file": previous["file"]}
                    dependencies = [item for item, value in index["entries"].items()
                                    if any(source["path"] == str(self._path(value["file"])) for source in media_records)]
                    index["entries"][key] = {"file": target.relative_to(self.root).as_posix(),
                        "requests": [request] if request else [],
                        "operation": operation, "settings": settings, "content": content, "sources": media_records, "dependencies": dependencies,
                        "size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sha256": digest,
                        "created": time.time()}
                return FileKey(self, key)

    @contextmanager
    def _pending(self, operation, key, name, suffix, sources):
        with _thread_lock:
            pending = self.allocate(name, suffix)
            if _preview_write.get():
                with self._index() as index:
                    files = [record["path"] for record in sources if Path(record["path"]).parent == self.root]
                    path = self._path(index["files"][pending.key]["file"])
                    _active_previews[self.root, key] = index["locks"][key] = {
                        "purpose": operation, "files": [*files, str(path)]}
        try:
            yield pending
        finally:
            if _preview_write.get():
                with self._index() as index:
                    del _active_previews[self.root, key]
                    del index["locks"][key]

    def cleanup(self, requests, sources=()):
        """Delete obsolete files recorded in the index."""
        removed = []
        invalidate_outputs = False
        with self._index() as index:
            sources = {str(Path(path).resolve()) for path in sources}
            protected = {path for preview in index["locks"].values() for path in preview["files"]}
            sources.update(protected)
            roots = {key for key, entry in index["entries"].items()
                    if requests.intersection(entry.get("requests", []))
                    or str(self._path(entry["file"])) in sources}
            keep = _dependencies(index["entries"], roots)
            invalid = {key for key in keep if any(dependency not in index["entries"] for dependency in index["entries"][key]["dependencies"])
                       or not self._valid(index["entries"][key])}
            while True:
                dependent = {key for key in keep if invalid.intersection(index["entries"][key]["dependencies"])}
                if dependent <= invalid:
                    break
                invalid.update(dependent)
            # Dependencies of an invalid result are no longer needed unless another root uses them.
            keep = _dependencies(index["entries"], roots - invalid)
            invalid = index["entries"].keys() - keep
            for key in invalid:
                path = self._path(index["entries"][key]["file"])
                if str(path) in protected:
                    continue
                if not _remove_file(path):
                    continue
                invalidate_outputs |= bool(index["entries"][key].get("requests")) or str(path) in sources
                del index["entries"][key]
                removed.append(str(path))
            for key, record in list(index["files"].items()):
                path = str(self._path(record["file"]))
                if path not in sources and self._discard(record):
                    del index["files"][key]
                    removed.append(path)
            if invalidate_outputs:
                index["revision"] += 1
            return index["revision"], removed


@lru_cache(maxsize=1)
def get_cache():
    return MediaCache(Path(folder_paths.get_input_directory()) / "cache")


def cache_token():
    with get_cache()._index() as index:
        return index["revision"]
