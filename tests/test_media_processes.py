"""Cancellation should reap the downloader and its subprocesses."""

from pathlib import Path
import subprocess
import sys
import sysconfig
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import psutil

import support
from comfy.model_management import (
    InterruptProcessingException, interrupt_current_processing, throw_exception_if_processing_interrupted,
)

from mnodes_test.media.processes import run_media_process, workflow_interrupt
from mnodes_test.workflow.cache import WorkflowCache


# Simulate yt-dlp launching an FFmpeg worker that inherits its output pipes.
WORKER = """
import os, pathlib, subprocess, sys, time
worker = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
ready = pathlib.Path(sys.argv[1])
temporary = ready.with_suffix(".tmp")
temporary.write_text(f"{os.getpid()} {worker.pid}")
temporary.replace(ready)
time.sleep(30)
"""


class MediaProcessTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.ready = Path(temporary.name) / "ready"
        self.command = [sys._base_executable, "-c", WORKER, str(self.ready)]

    def assert_tree_stopped(self):
        for pid in map(int, self.ready.read_text().split()):
            try:
                psutil.Process(pid).wait(timeout=3)
            except psutil.NoSuchProcess:
                pass

    def test_workflow_stop_terminates_blocked_encoder_and_its_child(self):
        queue = SimpleNamespace(get_current_queue_volatile=lambda: ([], []))
        lifecycle = WorkflowCache(SimpleNamespace(prompt_queue=queue))

        def check_stop():
            if self.ready.exists():
                interrupt_current_processing()
            throw_exception_if_processing_interrupted()

        with patch("mnodes_test.workflow.cache.throw_exception_if_processing_interrupted", check_stop):
            lifecycle.on_prompt_start("test")
            try:
                with self.assertRaises(InterruptProcessingException):
                    # The child never reads stdin, so writing must not block Stop.
                    run_media_process(self.command, blocks=(bytes(1024 * 1024),), timeout=5)
            finally:
                lifecycle.on_prompt_end("test")
                interrupt_current_processing(False)
        self.assertIsNone(workflow_interrupt.get())
        self.assert_tree_stopped()

    @unittest.skipUnless(sys.platform == "win32", "Windows Job Objects clean up on server exit")
    def test_server_exit_terminates_running_media_tree(self):
        launcher = """
import site, sys
site.addsitedir(sys.argv[1])
sys.path.append(sys.argv[2])
from processes import run_media_process
run_media_process(sys.argv[3:])
"""
        media = Path(__file__).resolve().parents[1] / "media"
        # Use the base executable so Windows does not insert a venv redirector.
        command = [sys._base_executable, "-c", launcher, sysconfig.get_path("purelib"), str(media), *self.command]
        with subprocess.Popen(command,
                              stdout=subprocess.DEVNULL, stderr=subprocess.PIPE) as server:
            try:
                deadline = time.monotonic() + 5
                while not self.ready.exists() and server.poll() is None and time.monotonic() < deadline:
                    time.sleep(.05)
                if server.poll() is not None:
                    self.fail(server.stderr.read().decode(errors="replace"))
                self.assertTrue(self.ready.exists(), "Worker did not start")
            finally:
                if server.poll() is None:
                    server.kill()
        self.assert_tree_stopped()
