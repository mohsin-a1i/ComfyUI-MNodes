"""Run-scoped memory readings attached to ComfyUI's normal error reporting."""

from collections import deque
from contextlib import contextmanager
import json
import logging
import time

import comfy.model_management as memory
import comfy.model_prefetch as prefetch
import comfy_aimdo.control
import psutil
import torch


def memory_reading():
    device = memory.get_torch_device()
    reading = {"device": str(device), "process_ram": psutil.Process().memory_info().rss}
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info(device)
        stats = torch.cuda.memory_stats(device)
        reading.update(gpu_free=free, gpu_total=total,
                       torch_allocated=torch.cuda.memory_allocated(device),
                       torch_reserved=torch.cuda.memory_reserved(device),
                       torch_peak_allocated=torch.cuda.max_memory_allocated(device),
                       torch_peak_reserved=torch.cuda.max_memory_reserved(device),
                       inactive_split=stats.get("inactive_split_bytes.all.current", 0),
                       allocation_retries=stats.get("num_alloc_retries", 0),
                       allocator_ooms=stats.get("num_ooms", 0))
        # Includes dynamic allocations, other libraries, and other processes; not a leak estimate.
        reading["outside_torch_reserved"] = max(0, total - free - reading["torch_reserved"])
    reading["models"] = [
        {"name": type(model.model).__name__, "device": str(model.load_device),
         "dynamic": model.is_dynamic(), "loaded_bytes": model.loaded_size()}
        for model in memory.loaded_models()
    ]
    reading["runtime"] = {
        "aimdo_bytes_all_devices": comfy_aimdo.control.get_total_vram_usage(),
        "cast_buffer_bytes": sum(t.numel() * t.element_size() for t in list(memory.STREAM_CAST_BUFFERS.values())),
        "aimdo_cast_buffer_bytes": sum(b.size() for b in list(memory.STREAM_AIMDO_CAST_BUFFERS.values())),
        "allocation_graphs": len(prefetch.MALLOC_GRAPHS),
        "cuda_graphs": sum(len(g._comfy_cuda_graph_modules) for g in list(prefetch.MALLOC_GRAPHS.values())),
        "prefetch_queues": len(prefetch.PREFETCH_QUEUES),
        "cross_step_states": len(memory.CROSS_STEP_STATE),
    }
    return reading


class MemoryDiagnostics:
    def __init__(self):
        self.started = time.monotonic()
        self.history = deque(maxlen=96)

    def record(self, stage, chunk=None, event="end"):
        reading = {"seconds": round(time.monotonic() - self.started, 3),
                   "chunk": chunk.index + 1 if chunk is not None else None,
                   "stage": stage, "event": event}
        if chunk is not None:
            reading["frames"] = [chunk.start, chunk.end]
        try:
            reading.update(memory_reading())
        except Exception as error:
            # Diagnostics must never replace the generation error, including after CUDA fails.
            reading["measurement_error"] = str(error)
        self.history.append(reading)
        if "gpu_free" in reading:
            mib = 1024 ** 2
            logging.info("[MNodes H3 memory] chunk=%s %s %s: free=%.0f MiB, allocated=%.0f MiB, reserved=%.0f MiB",
                         reading["chunk"], stage, event, reading["gpu_free"] / mib,
                         reading["torch_allocated"] / mib, reading["torch_reserved"] / mib)
        return reading

    @contextmanager
    def stage(self, name, chunk=None):
        self.record(name, chunk, "start")
        try:
            yield
        except Exception as error:
            reading = self.record(name, chunk, "failed")
            context = f"MNodes H3: chunk {reading['chunk']}, frames {reading.get('frames')}, stage {name}."
            error.add_note(context)
            if memory.is_oom(error):
                logging.error("[MNodes H3 memory] OOM before executor cleanup; byte counts overlap and must not be summed. "
                              "PyTorch peaks are process-wide since the last reset. Recent stage readings: %s",
                              json.dumps(list(self.history)))
            raise
        else:
            self.record(name, chunk)
