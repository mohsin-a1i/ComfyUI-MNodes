"""Repeat only the graph between a chunk opener and its matching closer."""

from contextlib import ExitStack
from contextvars import ContextVar

from comfy_execution.caching import HierarchicalCache, LRUCache, NullCache, RAMPressureCache
from comfy_execution.graph_utils import GraphBuilder, is_link


chunk_resources = ContextVar("mnodes_chunk_resources", default=None)


def begin_chunk_resources():
    chunk_resources.set(ExitStack())


def end_chunk_resources():
    resources = chunk_resources.get()
    if resources is not None:
        chunk_resources.set(None)
        resources.close()


def loop_nodes(prompt, start, end):
    parents, children = {}, {}
    for key in prompt.all_node_ids():
        parents[key] = {value[0] for value in prompt.get_node(key)["inputs"].values() if is_link(value)}
        for parent in parents[key]:
            children.setdefault(parent, set()).add(key)

    def reachable(root, edges):
        seen, pending = set(), [root]
        while pending:
            key = pending.pop()
            if key not in seen:
                seen.add(key)
                pending.extend(edges.get(key, ()))
        return seen

    contained = reachable(start, children) & reachable(end, parents)
    if start not in contained or end not in contained:
        raise ValueError("Connect Chunk Start to its Chunk End through the chunk processing nodes.")
    return contained


def repeat_chunk(prompt, start, end, state, index, once_inputs):
    contained = loop_nodes(prompt, start, end)
    graph = GraphBuilder()
    copies = {key: graph.node(prompt.get_node(key)["class_type"], id=key) for key in contained}
    for key, copy in copies.items():
        copy.set_override_display_id(prompt.get_display_node_id(key))
        for name, value in prompt.get_node(key)["inputs"].items():
            if key == start and name in once_inputs:
                continue
            if is_link(value) and value[0] in copies:
                value = copies[value[0]].out(value[1])
            copy.set_input(name, value)
    copies[start].set_input("state", (state, index))
    return graph.finalize(), copies[end].out(0)


def release_loop_outputs(cls, contained):
    """A finished chunk must not leave latent/frame batches in ComfyUI's output caches."""
    execution = cls.hidden.execution_list
    cache = execution.output_cache
    for key in contained:
        # External model/LoRA nodes are outside contained and remain available for the next chunk.
        local = cache._get_cache_for(key) if isinstance(cache, HierarchicalCache) else cache
        if local is not None and not isinstance(local, NullCache):
            data_key = local.cache_key_set.get_data_key(key)
            local.cache.pop(data_key, None)
            if isinstance(local, LRUCache):
                local.used_generation.pop(data_key, None)
                local.children.pop(data_key, None)
            if isinstance(local, RAMPressureCache):
                local.timestamps.pop(data_key, None)
        for consumer, inputs in execution.execution_cache.items():
            if consumer in contained or consumer not in execution.pendingNodes:
                inputs.pop(key, None)
