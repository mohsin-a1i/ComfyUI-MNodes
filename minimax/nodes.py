"""H3 placements and generation using native widgets and autogrow sockets."""

import math
import json
from dataclasses import replace
from pathlib import Path

import folder_paths
from nodes import LoraLoaderModelOnly
from comfy_api.latest import InputImpl, io, ui
from comfy_execution.graph_utils import GraphBuilder
from server import PromptServer

from ..media.windows import source_file, sound_info, video_info
from ..media.ingest import file_backed
from ..media.geometry import minimax_crop, outpaint_geometry
from ..media.image import image_info
from ..media.paths import source_fingerprint
from ..workflow.cache import ingest_requests
from ..workflow.inputs import loader_inputs, release_consumed_media
from .engine import render
from .preview import H3Preview
from .timeline import FPS, Placement, Placements, RunConfig, Timeline

CATEGORY = "MNodes/minimax"
PLACEMENT_MODES = ("Guide adds conditioning. Regenerate and Protect add media to the latent: "
                   "Regenerate allows changes; Protect preserves the encoded media.")


def append(placements, placement):
    return io.NodeOutput((placements or Placements()).append(placement))


def input_descriptors(cls):
    if cls.hidden is not None and cls.hidden.prompt is not None:
        return loader_inputs(cls.hidden.prompt, cls.hidden.unique_id)
    return {}


def backed(source, kind, inputs, field):
    requests = ingest_requests(kind, inputs[field]) if field in inputs else None
    return file_backed(source, kind, requests)


def slots(values, kind, inputs, group):
    return tuple(sorted(((name, backed(source, kind, inputs, group+"."+name)) for name, source in (values or {}).items() if source is not None),
                        key=lambda item: int(item[0].rsplit("_", 1)[-1])))


def references(name, prefix, types, maximum):
    return io.Autogrow.Input(name, optional=True, template=io.Autogrow.TemplatePrefix(
        input=io.MultiType.Input(prefix, types=types), prefix=prefix+"_", min=0, max=maximum))


def lora_selections(loras):
    rows = json.loads(loras or "[]")
    if not isinstance(rows, list):
        raise ValueError("LoRAs must be a list of selections.")
    selections = [(row["name"], float(row.get("strength", 1))) for row in rows]
    if any(not math.isfinite(strength) or not -10 <= strength <= 10 for _, strength in selections):
        raise ValueError("LoRA strength must be between -10 and 10.")
    return selections


class H3PrepareModel(io.ComfyNode):
    """Cached separately from the renderer's changing seed, prompt, and media."""
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MNodesH3PrepareModel", display_name="H3 Prepare Model", category=CATEGORY,
            inputs=[io.Model.Input("model"), io.String.Input("loras", default="[]", extra_dict={"lora_names": folder_paths.get_filename_list("loras")})],
            outputs=[io.Model.Output()])

    @classmethod
    def fingerprint_inputs(cls, model, loras="[]"):
        files = []
        for name, _ in lora_selections(loras):
            path = Path(folder_paths.get_full_path_or_raise("loras", name))
            stat = path.stat()
            files.append((str(path), stat.st_size, stat.st_mtime_ns))
        return tuple(files)

    @classmethod
    def execute(cls, model, loras="[]"):
        loader = LoraLoaderModelOnly()
        for name, strength in lora_selections(loras):
            model = loader.load_lora_model_only(model, name, strength)[0]
        return io.NodeOutput(model)


class PlacementNode(io.ComfyNode):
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
            inputs=[io.MultiType.Input("image", types=[io.Image, io.Custom("MN_IMAGE"), io.String]),
                    io.Int.Input("start_frame", default=1, min=1, tooltip="Frame 1 is the first frame."),
                    io.Combo.Input("mode", options=["guide", "regenerate", "protect"], default="guide",
                        tooltip="Ignored when mask is connected. Protection requires a 17-frame boundary, at frames 1, 18, 35, and so on."),
                    io.MultiType.Input("mask", types=[io.Mask, io.Custom("MN_IMAGE"), io.String], optional=True),
                    io.Custom("H3_PLACEMENTS").Input("placements", optional=True)],
            outputs=[io.Custom("H3_PLACEMENTS").Output("placements")])

    @classmethod
    def execute(cls, image, start_frame, mode="guide", mask=None, placements=None):
        inputs = input_descriptors(cls)
        image, mask = backed(image, "image", inputs, "image"), backed(mask, "mask", inputs, "mask")
        info = image_info(source_file(image)[0])
        release_consumed_media(cls, ("image", "mask"))
        return append(placements, Placement("image", start_frame - 1, image, mask=mask, mode=mode,
            crop=minimax_crop(info["width"], info["height"]), source_size=(info["width"], info["height"])))


class H3PlaceVideo(PlacementNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MNodesH3PlaceVideo", display_name="H3 Place Video", category=CATEGORY,
            description="Center-crop video dimensions down to multiples of 32 and place at start_frame. " + PLACEMENT_MODES + " A mask overrides the mode: white regenerates, black protects. Video audio is not placed.",
            hidden=[io.Hidden.prompt, io.Hidden.unique_id, io.Hidden.execution_list],
            inputs=[io.MultiType.Input("video", types=[io.Video, io.Image, io.String]),
                    io.Int.Input("start_frame", default=1, min=1, tooltip="Frame 1 is the first frame."),
                    io.Combo.Input("mode", options=["guide", "regenerate", "protect"], default="guide",
                        tooltip="Ignored when mask is connected: white regenerates, black protects."),
                    io.MultiType.Input("mask", types=[io.Mask, io.Video, io.Custom("MN_IMAGE"), io.String], optional=True),
                    io.Custom("H3_PLACEMENTS").Input("placements", optional=True)],
            outputs=[io.Custom("H3_PLACEMENTS").Output("placements")])

    @classmethod
    def execute(cls, video, start_frame, mode="guide", mask=None, placements=None):
        inputs = input_descriptors(cls)
        video, mask = backed(video, "video", inputs, "video"), backed(mask, "mask", inputs, "mask")
        info = video_info(video)
        release_consumed_media(cls, ("video", "mask"))
        # Matroska rounds duration to milliseconds; ceil would add a phantom frame.
        return append(placements, Placement("video", start_frame - 1, video, mask=mask, mode=mode,
            duration=max(1, round(info["duration"] * FPS)), crop=minimax_crop(info["width"], info["height"]),
            source_size=(info["width"], info["height"])))


class H3PlaceVideoForOutpainting(PlacementNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MNodesH3PlaceVideoForOutpainting", display_name="H3 Place Video for Outpainting",
            category=CATEGORY, description="Center-crop the source down to multiples of 32 without stretching. "
                "Encode only the source, protect its latent, and add editable borders in latent space. "
                "Padding must be multiples of 32. Connect width and height to H3 Draft Chunk Start. Audio is not placed.",
            hidden=[io.Hidden.prompt, io.Hidden.unique_id, io.Hidden.execution_list],
            inputs=[io.MultiType.Input("video", types=[io.Video, io.String]),
                    io.Int.Input("start_frame", default=1, min=1, tooltip="Frame 1 is the first frame."),
                    io.Int.Input("left", default=0, min=0, step=32),
                    io.Int.Input("top", default=0, min=0, step=32),
                    io.Int.Input("right", default=0, min=0, step=32),
                    io.Int.Input("bottom", default=0, min=0, step=32),
                    io.Custom("H3_PLACEMENTS").Input("placements", optional=True)],
            outputs=[io.Custom("H3_PLACEMENTS").Output("placements"), io.Int.Output("width"), io.Int.Output("height")])

    @classmethod
    def execute(cls, video, start_frame, left, top, right, bottom, placements=None):
        video = backed(video, "video", input_descriptors(cls), "video")
        info = video_info(video)
        size = outpaint_geometry(info["width"], info["height"], left, top, right, bottom)
        placement = Placement("outpaint_video", start_frame - 1, video, mode="protect",
            duration=max(1, round(info["duration"] * FPS)), padding=(left, top, right, bottom),
            crop=size["crop"], source_size=(info["width"], info["height"]))
        result = (placements or Placements()).append(placement)
        release_consumed_media(cls, ("video",))
        if cls.hidden is not None and cls.hidden.unique_id:
            PromptServer.instance.send_progress_text(f"width: {size['width']}, height: {size['height']}", cls.hidden.unique_id)
        return io.NodeOutput(result, size["width"], size["height"])


class H3PlaceAudio(PlacementNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MNodesH3PlaceAudio", display_name="H3 Place Audio", category=CATEGORY,
            description="Place audio at start_frame. " + PLACEMENT_MODES,
            hidden=[io.Hidden.prompt, io.Hidden.unique_id, io.Hidden.execution_list],
            inputs=[io.MultiType.Input("audio", types=[io.Audio, io.Custom("MN_AUDIO"), io.Video, io.String]),
                    io.Int.Input("start_frame", default=1, min=1, tooltip="Frame 1 is the first frame."),
                    io.Combo.Input("mode", options=["guide", "regenerate", "protect"], default="guide", tooltip=PLACEMENT_MODES),
                    io.Custom("H3_PLACEMENTS").Input("placements", optional=True)],
            outputs=[io.Custom("H3_PLACEMENTS").Output("placements")])

    @classmethod
    def execute(cls, audio, start_frame, mode="guide", placements=None):
        audio = backed(audio, "audio", input_descriptors(cls), "audio")
        release_consumed_media(cls, ("audio",))
        return append(placements, Placement("audio", start_frame - 1, audio, mode=mode,
                                           duration=math.ceil(sound_info(audio)["duration"] * FPS)))


class H3ChunkedRef2VA(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MNodesH3ChunkedRef2VA", display_name="H3 Chunked Ref2VA", category=CATEGORY,
            has_intermediate_output=True, not_idempotent=True, enable_expand=True,
            hidden=[io.Hidden.prompt, io.Hidden.unique_id, io.Hidden.execution_list],
            inputs=[io.Model.Input("model"), io.Clip.Input("clip"), io.Vae.Input("video_vae"), io.Vae.Input("audio_vae"),
                    io.String.Input("prompt", default="", multiline=True, dynamic_prompts=True),
                    io.Int.Input("width", default=1344, min=32, step=32),
                    io.Int.Input("height", default=768, min=32, step=32),
                    io.Sampler.Input("sampler"), io.Sigmas.Input("sigmas"),
                    io.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff, control_after_generate=True),
                    io.Float.Input("cfg", default=1.0, min=0, max=100, step=0.1),
                    io.Int.Input("frame_count", default=288, min=1),
                    io.Int.Input("chunk_frames", default=124, min=5, step=17),
                    io.Int.Input("overlap_frames", default=22, min=5, step=17),
                    io.String.Input("loras", default="[]", extra_dict={"lora_names": folder_paths.get_filename_list("loras")}),
                    io.Custom("H3_PLACEMENTS").Input("placements", optional=True),
                    references("ref_images", "ref_image", [io.Image, io.Custom("MN_IMAGE"), io.String], 9),
                    references("ref_videos", "ref_video", [io.Video, io.Image, io.String], 3),
                    references("ref_video_audios", "ref_video_audio", [io.Audio, io.Custom("MN_AUDIO"), io.Video, io.String], 3),
                    references("ref_audios", "ref_audio", [io.Audio, io.Custom("MN_AUDIO"), io.Video, io.String], 3)],
            outputs=[io.Video.Output("video")])

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        return float("nan")

    @classmethod
    def execute(cls, model, clip, video_vae, audio_vae, prompt, width, height, sampler, sigmas, seed, cfg,
                frame_count, chunk_frames, overlap_frames, loras="[]", placements=None,
                ref_images=None, ref_videos=None, ref_video_audios=None, ref_audios=None):
        timeline = Timeline(frame_count, chunk_frames, overlap_frames)
        inputs = input_descriptors(cls)
        width = max(32, ((width + 16) // 32) * 32)
        height = max(32, ((height + 16) // 32) * 32)
        config = RunConfig(None, clip, video_vae, audio_vae, prompt, width, height, sampler, sigmas,
            seed, cfg, slots(ref_images, "image", inputs, "ref_images"), slots(ref_videos, "video", inputs, "ref_videos"),
            slots(ref_video_audios, "audio", inputs, "ref_video_audios"), slots(ref_audios, "audio", inputs, "ref_audios"))
        release_consumed_media(cls, ("placements", *inputs.keys()))
        graph = GraphBuilder()
        worker = graph.node("MNodesH3Render", config=config, timeline=timeline, placements=placements,
                            preview_node=str(cls.hidden.unique_id) if cls.hidden is not None else "")
        # Preserve the upstream graph link so native caching sees only model/LoRA dependencies.
        model_input = (cls.hidden.prompt[str(cls.hidden.unique_id)]["inputs"]["model"]
                       if cls.hidden is not None and cls.hidden.prompt is not None else model)
        prepared = graph.node("MNodesH3PrepareModel", id="prepare_model", model=model_input, loras=loras)
        worker.set_input("model", prepared.out(0))
        return io.NodeOutput(worker.out(0), expand=graph.finalize())


class H3Render(io.ComfyNode):
    """Internal execution boundary: tensor inputs are released before sampling starts."""
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MNodesH3Render", display_name="H3 Render", category=CATEGORY,
            is_dev_only=True, has_intermediate_output=True, not_idempotent=True,
            inputs=[io.Model.Input("model"), io.Custom("MN_H3_RUN").Input("config"), io.Custom("MN_H3_TIMELINE").Input("timeline"),
                    io.Custom("H3_PLACEMENTS").Input("placements", optional=True),
                    io.String.Input("preview_node", default="", optional=True)], outputs=[io.Video.Output("video")])

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        return float("nan")

    @classmethod
    def execute(cls, model, config, timeline, placements=None, preview_node=""):
        config = replace(config, model=model)
        preview = H3Preview(preview_node) if preview_node else None
        path = render(config, timeline, placements, preview)
        if preview is not None:
            return io.NodeOutput(InputImpl.VideoFromFile(str(path)), ui={"h3_preview": [preview.state]})
        return io.NodeOutput(InputImpl.VideoFromFile(str(path)),
            ui=ui.PreviewVideo([ui.SavedResult(path.name, "cache", io.FolderType.input)]))


NODES = [H3PlaceVideo, H3PlaceImage, H3PlaceAudio, H3PlaceVideoForOutpainting, H3ChunkedRef2VA]
