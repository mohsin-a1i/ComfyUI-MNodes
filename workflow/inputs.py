"""Describe graph media inputs and release spooled tensor producers."""

import os

import torch
from comfy_api.latest._input_impl.video_types import VideoFromComponents, VideoFromFile, VideoFromList
from comfy_execution.graph_utils import is_link
from comfy_execution.caching import HierarchicalCache, LRUCache, NullCache, RAMPressureCache

from ..media.cache import source_record
from ..media.paths import resolve_media


def evict_output(cache, node_id):
    local = cache._get_cache_for(node_id) if isinstance(cache, HierarchicalCache) else cache
    if local is None or isinstance(local, NullCache):
        return
    key = local.cache_key_set.get_data_key(node_id)
    local.cache.pop(key, None)
    if isinstance(local, LRUCache):
        local.used_generation.pop(key, None)
        local.children.pop(key, None)
    if isinstance(local, RAMPressureCache):
        local.timestamps.pop(key, None)


def release_consumed_media(cls, fields):
    """Evict completed tensor producers once their media has been spooled to files.

    Pending consumers keep their inputs. Never resize, clear, or mutate a tensor.
    """
    if cls.hidden is None or cls.hidden.execution_list is None:
        return
    scheduler = cls.hidden.execution_list
    current = str(cls.hidden.unique_id)
    graph = scheduler.dynprompt
    node = graph.get_node(current)
    roots = [node["inputs"][name][0] for name in fields if name in node["inputs"] and is_link(node["inputs"][name])]
    needed = {value[0] for consumer in scheduler.pendingNodes if consumer != current
              for value in graph.get_node(consumer).get("inputs", {}).values()
              if is_link(value)}
    def in_memory(value):
        if isinstance(value, torch.Tensor) or isinstance(value, (VideoFromComponents, VideoFromList)):
            return True
        if isinstance(value, VideoFromFile):
            return not isinstance(value.get_stream_source(), (str, os.PathLike))
        if isinstance(value, dict):
            return any(in_memory(item) for item in value.values())
        if isinstance(value, (tuple, list)):
            return any(in_memory(item) for item in value)
        return False
    visited = set()
    while roots:
        ancestor = roots.pop()
        if ancestor in visited:
            continue
        visited.add(ancestor)
        roots.extend(value[0] for value in graph.get_node(ancestor).get("inputs", {}).values()
                     if is_link(value))
        if ancestor in needed:
            continue
        value = scheduler.output_cache.get_local(ancestor)
        if value is None:
            value = scheduler.execution_cache.get(current, {}).get(ancestor)
        if value is not None and in_memory(value.outputs):
            evict_output(scheduler.output_cache, ancestor)
            scheduler.execution_cache.get(current, {}).pop(ancestor, None)


def loader_inputs(prompt, node_id):
    def value(item, linked=False):
        if isinstance(item, list) and len(item) == 2 and str(item[0]) in prompt:
            upstream = prompt[str(item[0])]
            return {"node": upstream["class_type"], "output": item[1],
                    "inputs": {key: value(data, True) for key, data in upstream["inputs"].items()}}
        if linked and isinstance(item, str):
            try:
                return {"file": source_record(resolve_media(item))}
            except (ValueError, OSError):
                pass
        return item
    return {key: value(item) for key, item in prompt[node_id]["inputs"].items()}


