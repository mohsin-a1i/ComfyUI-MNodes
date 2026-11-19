"""Atomic, indexed disk cache shared by all MNodes media operations."""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
import errno
import hashlib
import json
import os
from pathlib import Path
import threading
import time
import uuid

import folder_paths

if os.name == "nt":
    import msvcrt
else:
    import fcntl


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
_reusable_files = ContextVar("mnodes_reusable_files", default=None)


@contextmanager
def reusable_files(requests):
    token = _reusable_files.set(requests)
    try:
        yield
    finally:
        _reusable_files.reset(token)


@contextmanager
def _lock(path, blocking=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+b") as handle:
        if handle.tell() == 0:
            handle.write(b"\0")
            handle.flush()
        while True:
            try:
                handle.seek(0)
                if os.name == "nt":
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as error:
                if error.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                    raise
                if not blocking:
                    yield False
                    return
                time.sleep(0.05)
        try:
            yield True
        finally:
            handle.seek(0)
            if os.name == "nt":
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle, fcntl.LOCK_UN)


class Workspace:
    """A group of prefixed files in the flat cache, rather than a directory."""
    def __init__(self, root, key):
        if not key.isalnum():
            raise ValueError("Invalid temporary workspace identifier.")
        self.root = root
        self.prefix = f"work-{key}-"

    def __truediv__(self, name):
        if Path(name).name != name:
            raise ValueError("Temporary filenames cannot contain directories.")
        return self.root / (self.prefix + name)

    def glob(self, pattern):
        return self.root.glob(self.prefix + pattern)


class MediaCache:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "index.json"

    def _path(self, relative):
        path = (self.root / relative).resolve()
        if path.parent != self.root or path.name == "index.json" or path.name.startswith("."):
            raise ValueError("Cache path is outside the MNodes cache.")
        return path

    @contextmanager
    def _index(self):
        with _thread_lock, _lock(self.root / "lock-index.lock"):
            if self.index_path.exists():
                index = json.loads(self.index_path.read_text(encoding="utf-8"))
                if index.get("owner") != "ComfyUI-MNodes":
                    raise ValueError("Unsupported cache/index.json; expected the MNodes cache index.")
            else:
                index = {"owner": "ComfyUI-MNodes", "revision": 0, "entries": {}, "temporary": {}}
            before = json.dumps(index, sort_keys=True)
            yield index
            index["infrastructure"] = sorted(path.name for path in self.root.glob("lock-*.lock"))
            if not self.index_path.exists() or json.dumps(index, sort_keys=True) != before:
                pending = self.root / "mnodes-index.pending"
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

    def build(self, operation, suffix, producer, *, sources=(), settings=None, content=None):
        """Reuse matching files; only loader-scoped results survive the next sweep."""
        records = [source_record(path) for path in sources]
        identity = {"operation": operation, "format": suffix, "sources": records, "settings": settings, "content": content}
        key = hashlib.sha256(json.dumps(identity, sort_keys=True, allow_nan=False).encode()).hexdigest()
        request = (_reusable_files.get() or {}).get(operation)
        with _lock(self.root / ("lock-" + key + ".lock")):
            with self._index() as index:
                entry = index["entries"].get(key)
                if entry and self._valid(entry):
                    if request:
                        entry["requests"] = sorted(set(entry.get("requests", [])) | {request})
                    return self._path(entry["file"])
            with self.scratch(operation) as workspace:
                pending = workspace / ("result" + suffix)
                producer(pending, workspace)
                if not pending.is_file() or not pending.stat().st_size:
                    raise ValueError(f"{operation} did not produce a complete media file.")
                # Do not publish output made from a source that changed during processing.
                if records != [source_record(path) for path in sources]:
                    raise ValueError("The media source changed during processing; retry the workflow.")
                digest = file_digest(pending)
                target = self.root / (key + suffix)
                with self._index() as index:
                    os.replace(pending, target)
                    stat = target.stat()
                    dependencies = [item for item, value in index["entries"].items()
                                    if any(source["path"] == str(self._path(value["file"])) for source in records)]
                    index["entries"][key] = {"file": target.relative_to(self.root).as_posix(),
                        "requests": [request] if request else [],
                        "operation": operation, "settings": settings, "content": content, "sources": records, "dependencies": dependencies,
                        "size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sha256": digest,
                        "created": time.time()}
                return target

    @contextmanager
    def scratch(self, purpose):
        key = uuid.uuid4().hex
        with _lock(self.root / ("lock-" + key + ".lock")):
            workspace = Workspace(self.root, key)
            with self._index() as index:
                index["temporary"][key] = {"prefix": workspace.prefix,
                    "purpose": purpose, "created": time.time()}
            # The next workflow sweep removes inactive work, regardless of how this operation exits.
            yield workspace

    def cleanup(self, requests, sources=()):
        """Retain files needed by the incoming workflow, then discard the rest."""
        removed = []
        invalidate_outputs = False
        with self._index() as index:
            sources = {str(Path(path).resolve()) for path in sources}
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
                with _lock(self.root / ("lock-" + key + ".lock"), blocking=False) as acquired:
                    if acquired:
                        path = self._path(index["entries"][key]["file"])
                        if not _remove_file(path):
                            continue
                        invalidate_outputs |= bool(index["entries"][key].get("requests")) or str(path) in sources
                        del index["entries"][key]
                        removed.append(str(path))
            for key in list(index["temporary"]):
                with _lock(self.root / ("lock-" + key + ".lock"), blocking=False) as acquired:
                    if acquired:
                        del index["temporary"][key]
            tracked = {self._path(entry["file"]) for entry in index["entries"].values()}
            active = {work["prefix"] for work in index["temporary"].values()}
            for path in self.root.iterdir():
                if (path.is_file() and path != self.index_path and path not in tracked
                    and str(path.resolve()) not in sources
                    and not path.name.startswith("lock-")
                    and not any(path.name.startswith(prefix) for prefix in active)):
                    if _remove_file(path):
                        removed.append(str(path))
            for path in self.root.glob("lock-*.lock"):
                key = path.name[len("lock-"):-len(".lock")]
                if len(key) not in (32, 64) or any(char not in "0123456789abcdef" for char in key) or key in index["temporary"] or key in index["entries"]:
                    continue
                with _lock(path, blocking=False) as acquired:
                    pass
                if acquired and _remove_file(path):
                    removed.append(str(path))
            if invalidate_outputs:
                index["revision"] += 1
            return index["revision"], removed


@lru_cache(maxsize=1)
def get_cache():
    return MediaCache(Path(folder_paths.get_input_directory()) / "cache")


def cache_token():
    with get_cache()._index() as index:
        return index["revision"]
