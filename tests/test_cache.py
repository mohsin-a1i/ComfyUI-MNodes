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
            return self.cache.build(operation, ".txt", lambda target, work: target.write_text("result"),
                                    sources=[self.source] if sources is None else sources)

    def test_reuse_after_new_cache_instance(self):
        target = self.build()
        stamp = target.stat().st_mtime_ns
        reused = MediaCache(self.cache.root).build("copy", ".txt", lambda *_: self.fail("cache miss"), sources=[self.source])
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
        def fail(target, workspace):
            target.write_text("incomplete")
            (workspace / "ffmpeg.log").write_text("failure details")
            raise ValueError("interrupted")
        with self.assertRaisesRegex(ValueError, "interrupted"):
            self.cache.build("failure", ".txt", fail)
        index = json.loads(self.cache.index_path.read_text())
        self.assertEqual(len(index["entries"]), 1)
        self.assertTrue(index["temporary"])
        self.assertEqual(sorted(path.read_text() for path in self.cache.root.glob("work-*")),
                         ["failure details", "incomplete"])
        self.assertTrue(loaded.exists())
        self.assertTrue(all(not path.name.startswith(".") for path in self.cache.root.iterdir()))
        self.cache.cleanup(self.requests)
        self.assertTrue(loaded.exists())
        self.assertFalse(json.loads(self.cache.index_path.read_text())["temporary"])
        self.assertEqual(list(self.cache.root.glob("work-*")), [])
        self.assertFalse(any(path.is_dir() for path in self.cache.root.iterdir()))

    def test_active_workspace_survives_cleanup(self):
        with self.cache.scratch("active") as work:
            (work / "cookies.txt").write_text("temporary secret")
            self.cache.cleanup(self.requests)
            self.assertTrue((work / "cookies.txt").exists())
            self.assertEqual(len(json.loads(self.cache.index_path.read_text())["temporary"]), 1)
        self.assertTrue((work / "cookies.txt").exists())
        self.cache.cleanup(self.requests)
        self.assertFalse((work / "cookies.txt").exists())

    def test_simultaneous_writers_publish_once(self):
        writes = []
        def writer(target, workspace):
            writes.append(1)
            time.sleep(0.1)
            target.write_text("complete")
        def build(_):
            return self.cache.build("simultaneous", ".txt", writer)
        with ThreadPoolExecutor(max_workers=3) as pool:
            paths = list(pool.map(build, range(3)))
        self.assertEqual(len(set(paths)), 1)
        self.assertEqual(writes, [1])

    def test_changed_source_during_write_is_not_published(self):
        def writer(target, workspace):
            target.write_text("result")
            self.source.write_text("changed during processing")
        with self.assertRaisesRegex(ValueError, "source changed"):
            self.cache.build("unstable", ".txt", writer, sources=[self.source])
        self.assertFalse(json.loads(self.cache.index_path.read_text())["entries"])

    def test_cleanup_stays_inside_owned_directory(self):
        untracked = self.cache.root / "untracked.txt"
        untracked.write_text("discard")
        self.cache.cleanup(self.requests)
        self.assertFalse(untracked.exists())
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
            wanted = self.cache.build("crop", ".txt", lambda target, work: target.write_text("wanted"), settings=[0, 0, 0.5, 1])
        with module.reusable_files({"crop": "other-workflow"}):
            other = self.cache.build("crop", ".txt", lambda target, work: target.write_text("old"), settings=[0, 0, 1, 0.5])
        self.assertTrue(self.cache._valid(next(entry for entry in json.loads(self.cache.index_path.read_text())["entries"].values()
                                              if entry["file"] == other.name)))
        self.cache.cleanup({"upcoming"})
        self.assertTrue(wanted.exists())
        self.assertFalse(other.exists())

    def test_explicit_cache_source_is_retained_with_dependencies(self):
        parent = self.cache.build("parent", ".txt", lambda target, work: target.write_text("parent"))
        child = self.cache.build("child", ".txt", lambda target, work: target.write_text("child"), sources=[parent])
        self.cache.cleanup(set(), [child])
        self.assertTrue(parent.exists() and child.exists())


    def test_open_preview_does_not_prevent_workflow_start(self):
        held = self.cache.root / "work-old-preview.mp4"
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
        parent = self.cache.build("parent", ".txt", lambda target, work: target.write_text("parent"))
        child = self.build("child", [parent])
        child.write_text("corrupt")
        self.cache.cleanup(self.requests)
        self.assertFalse(parent.exists() or child.exists())

