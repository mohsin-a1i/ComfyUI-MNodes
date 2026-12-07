"""Cache lifecycle checks independent of a running ComfyUI server."""

from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import types
import unittest
from unittest.mock import patch


spec = importlib.util.spec_from_file_location("mnodes_cache", Path(__file__).parents[1] / "media" / "cache.py")
module = importlib.util.module_from_spec(spec)
with patch.dict(sys.modules, {"folder_paths": types.SimpleNamespace()}):
    spec.loader.exec_module(module)
MediaCache = module.MediaCache


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.cache = MediaCache(self.root / "cache")
        self.requests = {"loader"}
        self.source = self.root / "source.txt"
        self.source.write_text("original")

    def build(self, operation="copy", sources=None):
        with module.reusable_files({operation: "loader"}):
            return self.cache.build(operation, ".txt", lambda target: target.write_text("result"),
                                    sources=[self.source] if sources is None else sources).path

    def test_reuse_after_new_cache_instance(self):
        target = self.build()
        stamp = target.stat().st_mtime_ns
        reused = MediaCache(self.cache.root).build("copy", ".txt", lambda *_: self.fail("cache miss"), sources=[self.source]).path
        self.assertEqual(target, reused)
        self.assertEqual(stamp, reused.stat().st_mtime_ns)

    def test_source_change_removes_transitive_derivatives(self):
        target = self.build()
        child = self.build("child", [target])
        self.source.write_text("changed input")
        revision, removed = self.cache.cleanup(self.requests)
        self.assertEqual(revision, 1)
        self.assertIn(str(target), removed)
        self.assertIn(str(child), removed)
        self.assertFalse(target.exists() or child.exists())

    def test_corrupt_or_missing_output_is_rebuilt(self):
        for missing in (False, True):
            target = self.build()
            if missing:
                target.unlink()
            else:
                target.write_text("corrupted")
            self.cache.cleanup(self.requests)
            self.assertEqual(self.build().read_text(), "result")

    def test_failed_work_is_retained_until_next_sweep(self):
        loaded = self.build()
        def fail(target):
            self.assertEqual(json.loads(self.cache.index_path.read_text())["locks"], {})
            target.write_text("incomplete")
            self.cache.allocate("encoder-log", ".log").path.write_text("failure details")
            raise ValueError("interrupted")
        with self.assertRaisesRegex(ValueError, "interrupted"):
            self.cache.build("failure", ".txt", fail)
        index = json.loads(self.cache.index_path.read_text())
        self.assertEqual(len(index["entries"]), 1)
        self.assertEqual(index["locks"], {})
        self.assertEqual(set(record["file"] for record in index["files"].values()),
                         {"failure.txt", "encoder-log.log"})
        self.assertEqual(sorted(path.read_text() for path in self.cache.root.iterdir() if path.name not in {"index.json", loaded.name}),
                         ["failure details", "incomplete"])
        self.assertTrue(loaded.exists())
        self.assertTrue(all(not path.name.startswith(".") for path in self.cache.root.iterdir()))
        self.cache.cleanup(self.requests)
        self.assertTrue(loaded.exists())
        self.assertEqual(json.loads(self.cache.index_path.read_text())["files"], {})
        self.assertEqual(set(self.cache.root.iterdir()), {loaded, self.cache.index_path})
        self.assertFalse(any(path.is_dir() for path in self.cache.root.iterdir()))

    def test_simultaneous_writers_publish_once(self):
        writes = []
        def writer(target):
            writes.append(1)
            time.sleep(0.1)
            target.write_text("complete")
        def build(_):
            return self.cache.build("simultaneous", ".txt", writer)
        with ThreadPoolExecutor(max_workers=3) as pool:
            paths = list(pool.map(build, range(3)))
        self.assertEqual(len(set(paths)), 1)
        self.assertEqual(writes, [1])
        self.assertEqual(list(self.cache.root.glob("*.lock")), [])

    def test_cleanup_protects_a_preview_in_progress(self):
        parent = self.cache.build("parent", ".txt", lambda target: target.write_text("parent")).path
        def writer(target):
            target.write_text(parent.read_text())
            self.cache.cleanup(set())
            lock, = json.loads(self.cache.index_path.read_text())["locks"].values()
            self.assertEqual(lock["files"], [str(parent), str(target)])
            self.assertTrue(target.exists())
            self.assertTrue(parent.exists())
            self.assertEqual(list(self.cache.root.glob("*.lock")), [])

        with module.preview_writes():
            child = self.cache.build("child", ".txt", writer, sources=[parent])
        self.assertEqual(child.path.read_text(), "parent")
        self.assertEqual(child.path.name, "child.txt")
        self.assertEqual(json.loads(self.cache.index_path.read_text())["locks"], {})

    def test_file_keys_are_independent_of_filenames_and_reserve_distinct_paths(self):
        first = self.cache.allocate("movie", ".mp4")
        second = self.cache.allocate("movie", ".mp4")
        self.assertEqual((first.path.name, second.path.name), ("movie.mp4", "movie-2.mp4"))
        index = json.loads(self.cache.index_path.read_text())
        self.assertEqual(index["files"][first.key]["file"], first.path.name)
        self.assertEqual(MediaCache(self.cache.root).retrieve(second.key), second.path)

    def test_cleanup_discards_old_workspaces_and_index_records(self):
        work = self.cache.allocate("incomplete", ".txt").path
        work.write_text("partial")
        with self.cache._index() as index:
            index["locks"]["old"] = {"prefix": "legacy-", "files": []}
            index["temporary"] = {"old": {"prefix": "legacy-"}}
        self.cache.cleanup(set())
        self.assertEqual(json.loads(self.cache.index_path.read_text())["locks"], {})
        self.assertFalse(work.exists())

    def test_changed_source_during_write_is_not_published(self):
        def writer(target):
            target.write_text("result")
            self.source.write_text("changed during processing")
        with self.assertRaisesRegex(ValueError, "source changed"):
            self.cache.build("unstable", ".txt", writer, sources=[self.source])
        self.assertFalse(json.loads(self.cache.index_path.read_text())["entries"])

    def test_cleanup_stays_inside_owned_directory(self):
        untracked = self.cache.root / "untracked.txt"
        untracked.write_text("keep")
        stray = self.cache.root / "work-old-untracked.mp4"
        stray.write_bytes(b"keep")
        self.cache.cleanup(self.requests)
        self.assertTrue(untracked.exists())
        self.assertTrue(stray.exists())
        self.assertTrue(self.source.exists())
        with self.assertRaises(ValueError):
            self.cache._path("../source.txt")

    def test_same_size_and_timestamp_corruption_is_not_reused(self):
        target = self.build()
        original = target.stat()
        target.write_text("broken")
        os.utime(target, ns=(original.st_atime_ns, original.st_mtime_ns))
        self.cache.cleanup(self.requests)
        self.assertFalse(target.exists())

    def test_valid_files_for_other_workflows_are_discarded(self):
        with module.reusable_files({"crop": "upcoming"}):
            wanted = self.cache.build("crop", ".txt", lambda target: target.write_text("wanted"), settings=[0, 0, 0.5, 1]).path
        with module.reusable_files({"crop": "other-workflow"}):
            other = self.cache.build("crop", ".txt", lambda target: target.write_text("old"), settings=[0, 0, 1, 0.5]).path
        self.assertTrue(self.cache._valid(next(entry for entry in json.loads(self.cache.index_path.read_text())["entries"].values()
                                              if entry["file"] == other.name)))
        self.cache.cleanup({"upcoming"})
        self.assertTrue(wanted.exists())
        self.assertFalse(other.exists())

    def test_explicit_cache_source_is_retained_with_dependencies(self):
        parent = self.cache.build("parent", ".txt", lambda target: target.write_text("parent")).path
        child = self.cache.build("child", ".txt", lambda target: target.write_text("child"), sources=[parent]).path
        self.cache.cleanup(set(), [child])
        self.assertTrue(parent.exists() and child.exists())


    def test_open_preview_does_not_prevent_workflow_start(self):
        held = self.cache.allocate("preview", ".mp4").path
        held.write_bytes(b"preview")
        unlink = Path.unlink
        def remove(path, *args, **kwargs):
            if path == held:
                raise PermissionError("player holds this file")
            return unlink(path, *args, **kwargs)
        with patch.object(Path, "unlink", remove):
            self.cache.cleanup(set())
        self.assertTrue(held.exists())
        self.cache.cleanup(set())
        self.assertFalse(held.exists())

    def test_invalid_result_does_not_retain_unused_dependencies(self):
        parent = self.cache.build("parent", ".txt", lambda target: target.write_text("parent")).path
        child = self.build("child", [parent])
        child.write_text("corrupt")
        self.cache.cleanup(self.requests)
        self.assertFalse(parent.exists() or child.exists())

