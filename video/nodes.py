"""Video loader schema and execution."""

import av
from comfy_api.latest import io, InputImpl

from ..media.downloads import AUTO_SOURCE, download_video
from ..media.cache import cache_token
from ..workflow.cache import loader_files
from ..media.ingest import ingest_video_batch, video_source as ingest_video_source
from ..media.paths import source_fingerprint
from ..media.types import media_ref
from ..media.video import output_frame_file, parse_timestamp, prepare_video, video_details


class MNodesLoadVideo(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MNodesLoadVideo", display_name="MNodes Load Video", category="MNodes/video",
            has_intermediate_output=True,
            hidden=[io.Hidden.prompt, io.Hidden.unique_id],
            inputs=[
                io.MultiType.Input(io.String.Input("source", default=""), types=[io.String, io.Video, io.Image]),
                io.MultiType.Input(io.String.Input("trim_start", default="00:00:00.000"), types=[io.Float]),
                io.MultiType.Input(io.String.Input("trim_end", default="00:00:10.000"), types=[io.Float]),
                io.Float.Input("crop_x", default=0, min=0, max=1, step=0.01),
                io.Float.Input("crop_y", default=0, min=0, max=1, step=0.01),
                io.Float.Input("crop_width", default=1, min=0.001, max=1, step=0.01),
                io.Float.Input("crop_height", default=1, min=0.001, max=1, step=0.01),
                io.String.Input("cookies_file", default="", tooltip="Optional input/ or output/ Netscape cookie file."),
                io.Float.Input("megapixels", default=0, min=0, max=64, step=0.01, optional=True,
                               tooltip="Target output megapixels; 0 keeps the selected crop size."),
                io.Combo.Input("format", options=["none", "minimax", "qwen image 2.1"], default="none", optional=True),
                io.Combo.Input("video_source", options=[AUTO_SOURCE], default=AUTO_SOURCE, optional=True, socketless=True,
                               tooltip="Video source for the output and its first and last frames."),
                io.Combo.Input("audio_source", options=[AUTO_SOURCE], default=AUTO_SOURCE, optional=True, socketless=True,
                               tooltip="Audio source for the video and audio outputs."),
            ],
            outputs=[io.Video.Output("video"), io.Custom("MN_AUDIO").Output("audio"),
                     io.Custom("MN_IMAGE").Output("first_frame"), io.Custom("MN_IMAGE").Output("last_frame"),
                     io.Int.Output("frame_count"), io.Int.Output("width"), io.Int.Output("height")])

    @classmethod
    def fingerprint_inputs(cls, source, **kwargs):
        return source_fingerprint(source)

    @classmethod
    def validate_inputs(cls, video_source=AUTO_SOURCE, audio_source=AUTO_SOURCE):
        # Choices are discovered from the source, so execute checks the IDs against its tracks.
        return all(isinstance(choice, str) and choice for choice in (video_source, audio_source))

    @classmethod
    @loader_files
    def execute(cls, source, trim_start, trim_end, crop_x, crop_y, crop_width, crop_height, cookies_file="",
                megapixels=0, format="none", video_source=AUTO_SOURCE, audio_source=AUTO_SOURCE):
        trim_start, trim_end = map(parse_timestamp, (trim_start, trim_end))
        crop = (crop_x, crop_y, crop_width, crop_height)
        remote = str(source).lower().startswith(("https://", "http://"))
        if remote:
            downloaded = download_video(source, trim_start, trim_end, cookies_file,
                                        video_source=video_source, audio_source=audio_source)
            path = prepare_video(downloaded, 0, None, crop, megapixels, format)
        else:
            source = ingest_video_source(source, 24)
            path = prepare_video(source, trim_start, trim_end, crop, megapixels, format,
                                 video_source=video_source, audio_source=audio_source)
        frame_count, width, height, has_audio = video_details(path)
        frames = []
        for end_frame in (False, True):
            try:
                frame = output_frame_file(source, trim_start, trim_end, crop, megapixels, format, end_frame=end_frame,
                                          cookies_file=cookies_file, video_source=video_source)
            except (OSError, ValueError, av.FFmpegError):
                if not remote:
                    raise
                frame = output_frame_file(path, 0, None, (0, 0, 1, 1), end_frame=end_frame)
            frames.append(media_ref("image", frame))
        audio = media_ref("audio", path) if has_audio else None
        preview = {"mn_source": [str(source)]}
        return io.NodeOutput(InputImpl.VideoFromFile(str(path)), audio, *frames,
                             frame_count, width, height, ui=preview)


class MNodesVideoToTensorBatch(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MNodesVideoToTensorBatch", display_name="Video to Tensor Batch", category="MNodes/video",
            description="Decode the active video window into an IMAGE batch and optional audio. Trim long clips before decoding.",
            inputs=[io.Video.Input("video")],
            outputs=[io.Image.Output("images"), io.Audio.Output("audio"), io.Float.Output("fps")])

    @classmethod
    def execute(cls, video):
        components = video.get_components()
        return io.NodeOutput(components.images, components.audio, float(components.frame_rate))


class MNodesTensorBatchToVideo(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MNodesTensorBatchToVideo", display_name="Tensor Batch to Video", category="MNodes/video",
            description="Cache an RGB IMAGE batch as a file-backed FFV1 video.",
            hidden=[io.Hidden.prompt, io.Hidden.unique_id],
            inputs=[io.Image.Input("images"), io.Float.Input("fps", default=24, min=0.001, step=0.001),
                    io.Audio.Input("audio", optional=True, tooltip="Audio is trimmed or padded to the video duration.")],
            outputs=[io.Video.Output("video")])

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        return cache_token()

    @classmethod
    @loader_files
    def execute(cls, images, fps, audio=None):
        return io.NodeOutput(InputImpl.VideoFromFile(str(ingest_video_batch(images, fps, audio))))
