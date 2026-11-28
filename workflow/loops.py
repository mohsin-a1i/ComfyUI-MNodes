"""Repeat only the graph between a chunk opener and its matching closer."""

from contextlib import ExitStack
from contextvars import ContextVar

from comfy_execution.graph_utils import GraphBuilder, is_link

from .inputs import evict_output


chunk_resources = ContextVar("mnodes_chunk_resources", default=None)
CHUNK_START = "MNodesH3DraftChunkStart"
CHUNK_END = "MNodesH3ChunkEnd"


class ChunkResources(ExitStack):
    def __init__(self):
        super().__init__()
        self.active = {}
        self.previews = {}


def begin_chunk_resources():
    chunk_resources.set(ChunkResources())


def end_chunk_resources():
    resources = chunk_resources.get()
    if resources is not None:
        chunk_resources.set(None)
        resources.close()


def chunk_starts(prompt, node_id):
    """Find the starts feeding this node without crossing another completed loop."""
    starts, seen, pending = set(), set(), [node_id]
    while pending:
        key = pending.pop()
        if key in seen:
            continue
        seen.add(key)
        node = prompt.get_node(key)
        if node["class_type"] == CHUNK_START:
            starts.add(key)
        elif key == node_id or node["class_type"] != CHUNK_END:
            pending.extend(value[0] for value in node["inputs"].values() if is_link(value))
    return starts


def active_chunk(prompt, node_id):
    starts = chunk_starts(prompt, node_id)
    if len(starts) != 1:
        raise ValueError("Connect outputs from exactly one H3 Chunk Start through the processing graph to this node.")
    resources = chunk_resources.get()
    opener = next(iter(starts))
    if resources is None or opener not in resources.active:
        raise RuntimeError("The matching H3 Chunk Start has not initialized this chunk.")
    return resources.active[opener]


def input_iteration(prompt, node_id, field):
    """Return the active iteration that produced a linked input, if it is inside a loop."""
    resources = chunk_resources.get()
    value = prompt.get_node(node_id)["inputs"].get(field)
    if resources is not None and is_link(value):
        origins = chunk_starts(prompt, value[0])
        if len(origins) == 1:
            return resources.active.get(next(iter(origins)))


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


def repeat_chunk(prompt, start, end, state, index, contained, captured_inputs):
    graph = GraphBuilder()
    copies = {key: graph.node(prompt.get_node(key)["class_type"], id=key) for key in contained}
    for key, copy in copies.items():
        copy.set_override_display_id(prompt.get_display_node_id(key))
        for name, value in prompt.get_node(key)["inputs"].items():
            if name in captured_inputs.get(key, ()):
                continue
            if is_link(value) and value[0] in copies:
                value = copies[value[0]].out(value[1])
            copy.set_input(name, value)
    copies[start].set_input("state", (state, index))
    return graph.finalize(), copies[end].out(0)


def release_loop_outputs(cls, contained):
    """A finished chunk must not leave latent/frame batches in ComfyUI's output caches."""
    execution = cls.hidden.execution_list
    for key in contained:
        # External model/LoRA nodes are outside contained and remain available for the next chunk.
        evict_output(execution.output_cache, key)
        for consumer, inputs in execution.execution_cache.items():
            if consumer in contained or consumer not in execution.pendingNodes:
                inputs.pop(key, None)
