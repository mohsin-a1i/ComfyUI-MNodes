"""Run media tools within the lifetime of their request."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
import os
import signal
import subprocess
import time

if os.name == "nt":
    import psutil
    import win32api
    import win32con
    import win32job


workflow_interrupt = ContextVar("mnodes_workflow_interrupt", default=None)


@contextmanager
def _process(command, **kwargs):
    with ExitStack() as cleanup:
        if os.name == "nt":
            job = win32job.CreateJobObject(None, "")
            try:
                limits = win32job.QueryInformationJobObject(job, win32job.JobObjectExtendedLimitInformation)
                limits["BasicLimitInformation"]["LimitFlags"] |= win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
                win32job.SetInformationJobObject(job, win32job.JobObjectExtendedLimitInformation, limits)
                # Assign before resuming so yt-dlp's children cannot escape the job.
                process = cleanup.enter_context(subprocess.Popen(command, **kwargs,
                    creationflags=win32con.CREATE_SUSPENDED | subprocess.CREATE_NO_WINDOW))
            finally:
                # Close the job before Popen waits, including when ComfyUI itself exits.
                cleanup.callback(job.Close)
            try:
                handle = win32api.OpenProcess(win32con.PROCESS_SET_QUOTA | win32con.PROCESS_TERMINATE,
                                             False, process.pid)
                try:
                    win32job.AssignProcessToJobObject(job, handle)
                finally:
                    handle.Close()
            except BaseException:
                process.kill()
                raise
            psutil.Process(process.pid).resume()
            yield process
        else:
            with subprocess.Popen(command, **kwargs, start_new_session=True) as process:
                try:
                    yield process
                finally:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass


def _feed(stdin, blocks):
    try:
        with stdin:
            for block in blocks:
                stdin.write(block)
    except BrokenPipeError:
        pass  # The caller checks the media tool's exit code and diagnostics.


def run_media_process(command, *, timeout=None, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                      cancelled=None, blocks=None):
    interrupt = workflow_interrupt.get()

    def check_interrupted():
        if cancelled is not None and cancelled.is_set():
            raise InterruptedError("Preview request cancelled.")
        if interrupt is not None:
            interrupt()

    check_interrupted()
    deadline = None if timeout is None else time.monotonic() + timeout
    with ExitStack() as cleanup:
        writer = cleanup.enter_context(ThreadPoolExecutor(max_workers=1)) if blocks is not None else None
        process = cleanup.enter_context(_process(command, stdout=stdout, stderr=stderr,
            stdin=subprocess.PIPE if writer else subprocess.DEVNULL))
        writing = None
        if writer:
            # Feed incrementally without blocking cancellation on a full pipe.
            writing = writer.submit(_feed, process.stdin, blocks)
            process.stdin = None  # The writer owns stdin until it closes it.

        while True:
            check_interrupted()
            if writing is not None and writing.done():
                writing.result()
            interval = .1
            if deadline is not None:
                interval = min(interval, deadline - time.monotonic())
                if interval <= 0:
                    raise subprocess.TimeoutExpired(command, timeout)
            try:
                output, errors = process.communicate(timeout=interval)
                break
            except subprocess.TimeoutExpired:
                continue
    check_interrupted()
    if writing is not None:
        writing.result()
    return subprocess.CompletedProcess(command, process.returncode, output, errors)
