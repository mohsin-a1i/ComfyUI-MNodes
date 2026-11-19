"""Match loader cache files to the inputs of the workflow about to execute."""

from functools import wraps
import hashlib
import inspect
import json

from comfy_api.latest import Caching

from ..media.cache import get_cache, reusable_files
from ..media.paths import resolve_media
from .inputs import loader_inputs
from .loops import begin_chunk_resources, end_chunk_resources


LOADERS = {"MNodesLoadVideo", "MNodesLoadAudio", "MNodesLoadImage"}
INGEST_OPERATIONS = {
    "image": ("ingest-image",),
    "video": ("ingest-video-rgb16", "ingest-encoded-video", "ingest-native-video"),
    "audio": ("ingest-audio", "ingest-encoded-video", "ingest-native-video"),
    "mask": ("ingest-mask", "ingest-video-rgb16", "ingest-encoded-video", "ingest-native-video"),
}


def ingest_requests(kind, source):
    return {operation: request_key(operation, {"source": source, "kind": kind})
            for operation in INGEST_OPERATIONS[kind]}


def media_input_kinds(node_type, inputs):
    if node_type == "MNodesH3PlaceVideoForOutpainting":
        return {"video": "video"}
    if node_type in {"MNodesH3PlaceVideo", "MNodesH3PlaceImage", "MNodesH3PlaceAudio"}:
        kind = {"MNodesH3PlaceVideo": "video", "MNodesH3PlaceImage": "image", "MNodesH3PlaceAudio": "audio"}[node_type]
        return {name: "mask" if name == "mask" else kind for name in (kind, "mask") if name in inputs}
    if node_type in {"MNodesH3ChunkedRef2VA", "MNodesH3ChunkStart", "MNodesH3DraftChunkStart", "MNodesH3RefinementChunkStart"}:
        groups = {"draft": "video", "ref_images": "image", "ref_videos": "video", "ref_video_audios": "audio", "ref_audios": "audio"}
        return {name: groups[name.split(".")[0]] for name in inputs if name.split(".")[0] in groups}
    return {}


def request_key(operation, values):
    values = dict(values)
    for field in ("source", "cookies_file"):
        if isinstance(values.get(field), str) and values[field]:
            if not values[field].startswith(("http://", "https://")):
                try:
                    values[field] = str(resolve_media(values[field]))
                except (ValueError, OSError):
                    pass
    encoded = json.dumps([operation, values], sort_keys=True, default=lambda item: type(item).__name__)
    return hashlib.sha256(encoded.encode()).hexdigest()


def loader_requests(kind, inputs):
    defaults = {"trim_start": 0, "trim_end": 10, "crop_x": 0, "crop_y": 0,
                "crop_width": 1, "crop_height": 1, "cookies_file": "", "audio_stream": 0,
                "megapixels": 0, "format": "none"}
    values = defaults | inputs
    for field in defaults.keys() - {"cookies_file"}:
        if isinstance(values[field], (int, float)):
            values[field] = float(values[field])
    crop = ("crop_x", "crop_y", "crop_width", "crop_height")
    resize = ("megapixels", "format")
    timing = ("trim_start", "trim_end")
    source = ("source",)
    requests = {}
    def add(operations, fields):
        for operation in operations:
            requests[operation] = request_key(operation, {field: values[field] for field in fields})
    if kind == "MNodesLoadVideo":
        add(("ingest-video-rgb16", "ingest-encoded-video", "ingest-native-video", "ingest-audio"), source)
        add(("download-video",), ("source", "cookies_file", *timing))
        add(("video-trim-crop", "video-frame"), (*source, "cookies_file", *timing, *crop, *resize))
    elif kind == "MNodesLoadAudio":
        add(("ingest-audio", "ingest-encoded-video", "ingest-native-video"), ("source",))
        add(("audio-trim",), ("source", "audio_stream", *timing))
    elif kind == "MNodesLoadImage":
        add(("ingest-image",), ("source",))
        add(("image-crop",), ("source", *crop, *resize))
        requests.update(preview_requests("image", {field: values[field] for field in ("source", *crop, *resize)}))
    return requests


def preview_requests(kind, query):
    values = {"source": query.get("source", "")}
    if kind == "audio":
        stream = query.get("stream", 0)
        values["audio_stream"] = float(stream) if isinstance(stream, (str, int, float)) else stream
        values.update(trim_start=0.0, trim_end=None)
        operations = ("audio-trim",)
    else:
        operations = ("image-preview",)
    return {operation: request_key(operation, values) for operation in operations}


def loader_files(function):
    signature = inspect.signature(function)
    @wraps(function)
    def execute(cls, *args, **kwargs):
        bound = signature.bind(cls, *args, **kwargs)
        bound.apply_defaults()
        inputs = dict(bound.arguments)
        inputs.pop("cls")
        if cls.hidden is not None and cls.hidden.prompt is not None:
            inputs = loader_inputs(cls.hidden.prompt, cls.hidden.unique_id)
        with reusable_files(loader_requests(cls.define_schema().node_id, inputs)):
            return function(cls, *args, **kwargs)
    return execute


class WorkflowCache(Caching.CacheProvider):
    def __init__(self, server):
        self.server = server

    def on_prompt_start(self, prompt_id):
        begin_chunk_resources()
        running, _ = self.server.prompt_queue.get_current_queue_volatile()
        for _, running_id, prompt, *_ in running:
            if running_id == prompt_id:
                if any(node["class_type"].startswith("MNodes") for node in prompt.values()):
                    requests, sources = set(), []
                    for node in prompt.values():
                        for value in node.get("inputs", {}).values():
                            if isinstance(value, str):
                                try:
                                    sources.append(resolve_media(value))
                                except (ValueError, OSError):
                                    pass
                    for node_id, node in prompt.items():
                        kinds = media_input_kinds(node["class_type"], node["inputs"])
                        if kinds:
                            values = loader_inputs(prompt, node_id)
                            for field, kind in kinds.items():
                                requests.update(ingest_requests(kind, values[field]).values())
                        if node["class_type"] not in LOADERS:
                            continue
                        inputs = loader_inputs(prompt, node_id)
                        requests.update(loader_requests(node["class_type"], inputs).values())
                        if node["class_type"] == "MNodesLoadAudio":
                            requests.update(preview_requests("audio", {"source": inputs["source"],
                                "stream": inputs.get("audio_stream", 0)}).values())
                    get_cache().cleanup(requests, sources)
                break

    def on_prompt_end(self, prompt_id):
        end_chunk_resources()

    def should_cache(self, context, value=None):
        return False

    async def on_lookup(self, context):
        return None

    async def on_store(self, context, value):
        pass
