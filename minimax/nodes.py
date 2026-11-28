"""H3 placements and generation using native widgets and autogrow sockets."""

import math

from dataclasses import replace

from comfy_api.latest import io
from server import PromptServer

from ..media.windows import source_file, sound_info, video_info
from ..media.ingest import file_backed
from ..media.geometry import minimax_crop, outpaint_geometry
from ..media.image import image_info
from ..media.paths import source_fingerprint
from ..media.types import FrameRef
from ..workflow.cache import ingest_requests
from ..workflow.inputs import loader_inputs, release_consumed_media
from ..workflow.loops import input_iteration
from .timeline import FPS, Placement

CATEGORY = "MNodes/minimax"
PLACEMENT_MODES = ("Guide adds conditioning. Regenerate and Protect add media to the latent: "
                   "Regenerate allows changes; Protect preserves the encoded media.")


def input_descriptors(cls):
    if cls.hidden is not None and cls.hidden.prompt is not None:
        node_id = cls.hidden.unique_id
        if cls.hidden.execution_list is not None:
            node_id = cls.hidden.execution_list.dynprompt.get_display_node_id(node_id)
        return loader_inputs(cls.hidden.prompt, node_id)
    return {}


def backed(source, kind, inputs, field):
    requests = ingest_requests(kind, inputs[field]) if field in inputs else None
    return file_backed(source, kind, requests)


def placements_input():
    return io.Custom("H3_PLACEMENTS").Input("placements", optional=True)


def placements_output():
    return io.Custom("H3_PLACEMENTS").Output("placements")


def append_placement(placements, placement):
    if placement.start < 0:
        raise ValueError("Placement start_frame must be at least 1.")
    return (*(placements or ()), placement)


class PlacementNode(io.ComfyNode):
    @classmethod
    def media(cls, source, kind, field):
        if cls.hidden is not None and cls.hidden.execution_list is not None:
            node = str(cls.hidden.unique_id)
            iteration = input_iteration(cls.hidden.execution_list.dynprompt, node, field)
            if iteration is not None:
                file_id = node.replace(".", "-").replace(":", "-")
                return file_backed(source, kind, workspace=iteration.run.workspace,
                                   name=f"place-{iteration.index:04}-{file_id}-{field}")
        return backed(source, kind, input_descriptors(cls), field)

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        # Direct filenames have no loader upstream to notice file changes or cache cleanup.
        return tuple(source_fingerprint(kwargs[name]) for name in ("image", "video", "audio", "mask")
                     if kwargs.get(name) is not None)


class H3PlaceImage(PlacementNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MNodesH3PlaceImage", display_name="H3 Place Image", category=CATEGORY,
            description="Center-crop image dimensions down to multiples of 32 and place at start_frame. " + PLACEMENT_MODES + " A mask overrides the mode: white regenerates, black protects.",
            hidden=[io.Hidden.prompt, io.Hidden.unique_id, io.Hidden.execution_list],
            inputs=[io.MultiType.Input("image", types=[io.Image, io.Custom("MN_IMAGE"), io.Video, io.String],
                        tooltip="For a file-backed video selection, uses its first frame."),
                    io.Int.Input("start_frame", default=1, min=1, tooltip="Frame 1 is the first frame of the full timeline."),
                    io.Combo.Input("mode", options=["guide", "regenerate", "protect"], default="guide",
                        tooltip="Ignored when mask is connected. Protection requires a 17-frame boundary, at frames 1, 18, 35, and so on."),
                    io.MultiType.Input("mask", types=[io.Mask, io.Custom("MN_IMAGE"), io.String], optional=True),
                    placements_input()],
            outputs=[placements_output()])

    @classmethod
    def execute(cls, image, start_frame, mode="guide", mask=None, placements=None):
        start = start_frame - 1
        if image is None:
            return io.NodeOutput(placements or ())
        image = cls.media(image, "image", "image")
        info = video_info(image.source) if isinstance(image, FrameRef) else image_info(source_file(image)[0])
        width, height = info["width"], info["height"]
        mask = cls.media(mask, "mask", "mask")
        release_consumed_media(cls, ("image", "mask"))
        return io.NodeOutput(append_placement(placements, Placement("image", start, image, mask=mask, mode=mode,
            crop=minimax_crop(width, height), source_size=(width, height))))


class H3PlaceVideo(PlacementNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MNodesH3PlaceVideo", display_name="H3 Place Video", category=CATEGORY,
            description="Center-crop video dimensions down to multiples of 32 and place at start_frame. " + PLACEMENT_MODES + " A mask overrides the mode: white regenerates, black protects. Video audio is not placed.",
            hidden=[io.Hidden.prompt, io.Hidden.unique_id, io.Hidden.execution_list],
            inputs=[io.MultiType.Input("video", types=[io.Video, io.Image, io.String]),
                    io.Int.Input("start_frame", default=1, min=1, tooltip="Frame 1 is the first frame of the full timeline."),
                    io.Combo.Input("mode", options=["guide", "regenerate", "protect"], default="guide",
                        tooltip="Ignored when mask is connected: white regenerates, black protects."),
                    io.MultiType.Input("mask", types=[io.Mask, io.Video, io.Custom("MN_IMAGE"), io.String], optional=True),
                    placements_input()],
            outputs=[placements_output()])

    @classmethod
    def execute(cls, video, start_frame, mode="guide", mask=None, placements=None):
        start = start_frame - 1
        if video is None:
            return io.NodeOutput(placements or ())
        video, mask = cls.media(video, "video", "video"), cls.media(mask, "mask", "mask")
        release_consumed_media(cls, ("video", "mask"))
        previous = next((p for p in placements or () if p.kind == "video" and p.media is video), None)
        if previous is not None:
            return io.NodeOutput(append_placement(placements, replace(previous, start=start, mode=mode, mask=mask)))
        info = video_info(video)
        # Matroska rounds duration to milliseconds; ceil would add a phantom frame.
        return io.NodeOutput(append_placement(placements, Placement("video", start, video, mask=mask, mode=mode,
            duration=max(1, round(info["duration"] * FPS)), crop=minimax_crop(info["width"], info["height"]),
            source_size=(info["width"], info["height"]))))


class H3PlaceVideoForOutpainting(PlacementNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MNodesH3PlaceVideoForOutpainting", display_name="H3 Place Video for Outpainting",
            category=CATEGORY, description="Center-crop the source down to multiples of 32 without stretching. "
                "Encode only the source, protect its latent, and add editable borders in latent space. "
                "Padding must be multiples of 32. Connect width and height to MiniMax H3 Reference to Video. Audio is not placed.",
            hidden=[io.Hidden.prompt, io.Hidden.unique_id, io.Hidden.execution_list],
            inputs=[io.MultiType.Input("video", types=[io.Video, io.String]),
                    io.Int.Input("start_frame", default=1, min=1, tooltip="Frame 1 is the first frame of the full timeline."),
                    io.Int.Input("left", default=0, min=0, step=32),
                    io.Int.Input("top", default=0, min=0, step=32),
                    io.Int.Input("right", default=0, min=0, step=32),
                    io.Int.Input("bottom", default=0, min=0, step=32),
                    placements_input()],
            outputs=[placements_output(), io.Int.Output("width"), io.Int.Output("height")])

    @classmethod
    def execute(cls, video, start_frame, left, top, right, bottom, placements=None):
        start = start_frame - 1
        if video is None:
            return io.NodeOutput(placements or (), None, None)
        video = cls.media(video, "video", "video")
        info = video_info(video)
        size = outpaint_geometry(info["width"], info["height"], left, top, right, bottom)
        placement = Placement("outpaint_video", start, video, mode="protect",
            duration=max(1, round(info["duration"] * FPS)), padding=(left, top, right, bottom),
            crop=size["crop"], source_size=(info["width"], info["height"]))
        release_consumed_media(cls, ("video",))
        if cls.hidden is not None and cls.hidden.unique_id:
            PromptServer.instance.send_progress_text(f"width: {size['width']}, height: {size['height']}", cls.hidden.unique_id)
        return io.NodeOutput(append_placement(placements, placement), size["width"], size["height"])


class H3PlaceAudio(PlacementNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MNodesH3PlaceAudio", display_name="H3 Place Audio", category=CATEGORY,
            description="Place audio at start_frame. " + PLACEMENT_MODES,
            hidden=[io.Hidden.prompt, io.Hidden.unique_id, io.Hidden.execution_list],
            inputs=[io.MultiType.Input("audio", types=[io.Audio, io.Custom("MN_AUDIO"), io.Video, io.String]),
                    io.Int.Input("start_frame", default=1, min=1, tooltip="Frame 1 is the first frame of the full timeline."),
                    io.Combo.Input("mode", options=["guide", "regenerate", "protect"], default="guide", tooltip=PLACEMENT_MODES),
                    placements_input()],
            outputs=[placements_output()])

    @classmethod
    def execute(cls, audio, start_frame, mode="guide", placements=None):
        start = start_frame - 1
        if audio is None:
            return io.NodeOutput(placements or ())
        audio = cls.media(audio, "audio", "audio")
        release_consumed_media(cls, ("audio",))
        return io.NodeOutput(append_placement(placements, Placement("audio", start, audio, mode=mode,
                                           duration=math.ceil(sound_info(audio)["duration"] * FPS - 1e-5))))


NODES = [H3PlaceVideo, H3PlaceImage, H3PlaceAudio, H3PlaceVideoForOutpainting]
