"""Match loader and conversion files to the workflow about to execute."""

from functools import wraps
import hashlib
import inspect
import json

from comfy.model_management import throw_exception_if_processing_interrupted
from comfy_api.latest import Caching

from ..media.cache import get_cache, reusable_files
from ..media.downloads import AUTO_SOURCE
from ..media.paths import resolve_media
from ..media.processes import workflow_interrupt
from ..media.video import parse_timestamp
from .inputs import loader_inputs
from .loops import CHUNK_START, begin_chunk_resources, end_chunk_resources


FILE_WRITERS = {"MNodesLoadVideo", "MNodesLoadImage", "MNodesLoadAudio", "MNodesTensorToImage", "MNodesTensorBatchToVideo"}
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
    if node_type == CHUNK_START:
        groups = {"ref_images": "image", "ref_videos": "video", "ref_video_audios": "audio", "ref_audios": "audio"}
        return {name: groups[name.split(".")[0]] for name in inputs if name.split(".")[0] in groups}
    return {}


def request_key(operation, values):
    values = dict(values)
    source = values.get("source")
    if isinstance(source, str) and source and not source.startswith(("http://", "https://")):
        try:
            values["source"] = str(resolve_media(source))
        except (ValueError, OSError):
            pass
    encoded = json.dumps([operation, values], sort_keys=True, default=lambda item: type(item).__name__)
    return hashlib.sha256(encoded.encode()).hexdigest()


def loader_requests(kind, inputs):
    if kind == "MNodesTensorToImage":
        return {"ingest-image": request_key("ingest-image", {"image": inputs["image"]})}
    if kind == "MNodesTensorBatchToVideo":
        values = {"images": inputs["images"], "fps": inputs.get("fps", 24), "audio": inputs.get("audio")}
        return {"tensor-batch-video": request_key("tensor-batch-video", values)}
    defaults = {"trim_start": 0, "trim_end": 10, "crop_x": 0, "crop_y": 0,
                "crop_width": 1, "crop_height": 1,
                "megapixels": 0, "format": "none", "video_source": AUTO_SOURCE, "audio_source": AUTO_SOURCE,
                "audio_stream": 0}
    values = defaults | inputs
    for field in defaults:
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
    if kind in {"MNodesLoadVideo", "MNodesLoadAudio"}:
        for field in timing:
            if isinstance(values[field], str):
                try:
                    values[field] = parse_timestamp(values[field])
                except ValueError:
                    pass  # The node reports invalid timestamps when it executes.
    if kind == "MNodesLoadVideo":
        video_choice = ("video_source",) if values["video_source"] != AUTO_SOURCE else ()
        audio_choice = ("audio_source",) if values["audio_source"] != AUTO_SOURCE else ()
        add(INGEST_OPERATIONS["video"], source)
        add(("download-video",), (*source, *timing, *video_choice, *audio_choice))
        add(("video-trim-crop",), (*source, *timing, *crop, *resize, *video_choice, *audio_choice))
        frame_inputs = {field: values[field] for field in (*source, *timing, *crop, *resize, *video_choice)}
        for field in timing:
            if isinstance(frame_inputs[field], (int, float)):
                frame_inputs[field] = round(frame_inputs[field], 3)
        requests["video-frame"] = request_key("video-frame", frame_inputs)
    elif kind == "MNodesLoadAudio":
        add(INGEST_OPERATIONS["audio"], source)
        add(("audio-trim",), (*source, *timing, "audio_stream"))
        requests["audio-preview"] = audio_preview_request(values["source"], values["audio_stream"])
    elif kind == "MNodesLoadImage":
        add(("ingest-image",), ("source",))
        add(("image-crop",), ("source", *crop, *resize))
        requests.update(image_preview_requests(values["source"]))
    return requests


def image_preview_requests(source):
    return {"image-preview": request_key("image-preview", {"source": source})}


def audio_preview_request(source, stream):
    stream = float(stream) if isinstance(stream, (int, float)) else stream
    return request_key("audio-preview", {"source": source, "audio_stream": stream})


def loader_files(function):
    signature = inspect.signature(function)
    @wraps(function)
    def execute(cls, *args, **kwargs):
        bound = signature.bind(cls, *args, **kwargs)
        bound.apply_defaults()
        inputs = dict(bound.arguments)
        inputs.pop("cls")
        kind = cls.define_schema().node_id
        requests = loader_requests(kind, inputs)
        if cls.hidden is not None and cls.hidden.prompt is not None:
            workflow_requests = loader_requests(kind, loader_inputs(cls.hidden.prompt, cls.hidden.unique_id))
            if workflow_requests.get("video-frame") != requests.get("video-frame"):
                workflow_requests["video-frame-lookup"] = requests["video-frame"]
            requests = workflow_requests
        with reusable_files(requests):
            return function(cls, *args, **kwargs)
    return execute


class WorkflowCache(Caching.CacheProvider):
    def __init__(self, server):
        self.server = server

    def on_prompt_start(self, prompt_id):
        workflow_interrupt.set(throw_exception_if_processing_interrupted)
        begin_chunk_resources()
        running, _ = self.server.prompt_queue.get_current_queue_volatile()
        for _, running_id, prompt, *_ in running:
            if running_id == prompt_id:
                if any(node["class_type"].startswith("MNodes") for node in prompt.values()):
                    requests, sources = set(), []
                    for node in prompt.values():
                        for name, value in node.get("inputs", {}).items():
                            if name != "cookies_file" and isinstance(value, str):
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
                        if node["class_type"] not in FILE_WRITERS:
                            continue
                        inputs = loader_inputs(prompt, node_id)
                        requests.update(loader_requests(node["class_type"], inputs).values())
                    get_cache().cleanup(requests, sources)
                break

    def on_prompt_end(self, prompt_id):
        workflow_interrupt.set(None)
        end_chunk_resources()

    def should_cache(self, context, value=None):
        return False

    async def on_lookup(self, context):
        return None

    async def on_store(self, context, value):
        pass
