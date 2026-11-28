"""Video loader schema and execution."""

from comfy_api.latest import io, InputImpl

from ..media.downloads import AUTO_SOURCE, download_video
from ..workflow.cache import loader_files
from ..media.ingest import video_source as ingest_video_source
from ..media.paths import source_fingerprint
from ..media.types import media_ref
from ..media.video import prepare_video, video_details, output_frame_file


class MNodesLoadVideo(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MNodesLoadVideo", display_name="MNodes Load Video", category="MNodes/video",
            has_intermediate_output=True,
            hidden=[io.Hidden.prompt, io.Hidden.unique_id],
            inputs=[
                io.MultiType.Input(io.String.Input("source", default=""), types=[io.String, io.Video, io.Image]),
                io.Float.Input("trim_start", default=0, min=0, step=0.01),
                io.Float.Input("trim_end", default=10, min=0, step=0.01, tooltip="End time in seconds."),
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
    def fingerprint_inputs(cls, source, cookies_file="", **kwargs):
        return source_fingerprint(source), source_fingerprint(cookies_file) if cookies_file else None

    @classmethod
    def validate_inputs(cls, video_source=AUTO_SOURCE, audio_source=AUTO_SOURCE):
        # Choices are discovered from the source, so execute checks the IDs against its tracks.
        return all(isinstance(choice, str) and choice for choice in (video_source, audio_source))

    @classmethod
    @loader_files
    def execute(cls, source, trim_start, trim_end, crop_x, crop_y, crop_width, crop_height, cookies_file="",
                megapixels=0, format="none", video_source=AUTO_SOURCE, audio_source=AUTO_SOURCE):
        remote = str(source).lower().startswith(("https://", "http://"))
        original_source = str(source)
        crop = (crop_x, crop_y, crop_width, crop_height)
        choices = {"video_source": video_source, "audio_source": audio_source}
        if remote:
            source = download_video(source, trim_start, trim_end, cookies_file, **choices)
            trim_start, trim_end = 0, None
            choices = {}
        else:
            source = ingest_video_source(source, 24)
            original_source = str(source)
        path = prepare_video(source, trim_start, trim_end, crop, megapixels, format, **choices)
        frame_count, width, height, has_audio = video_details(path)
        if remote:
            # The processed clip is already local and contains the exact output frames.
            first = output_frame_file(path, 0, None, (0, 0, 1, 1))
            last = output_frame_file(path, 0, None, (0, 0, 1, 1), end_frame=True)
        else:
            first = output_frame_file(source, trim_start, trim_end, crop, megapixels, format, video_source=video_source)
            last = output_frame_file(source, trim_start, trim_end, crop, megapixels, format, end_frame=True,
                                     video_source=video_source)
        audio = media_ref("audio", path) if has_audio else None
        preview = {"mn_source": [original_source]}
        return io.NodeOutput(InputImpl.VideoFromFile(str(path)), audio, media_ref("image", first), media_ref("image", last),
                             frame_count, width, height, ui=preview)
