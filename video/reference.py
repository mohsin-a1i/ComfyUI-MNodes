"""Select a file-backed window from a video."""

from pathlib import Path

from comfy_api.latest import InputImpl, io
from comfy_api.latest._input_impl.video_types import VideoFromFile

from ..media.paths import source_fingerprint
from ..media.video import inspect_source
from ..media.windows import source_file

class MNodesTrimVideoReference(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MNodesTrimVideoReference", display_name="MNodes Trim Video",
            category="MNodes/video", description="Select a range using the file's frame rate and return a file-backed video reference.",
            inputs=[io.MultiType.Input("video", types=[io.Video, io.String]),
                    io.Int.Input("start_frame", default=1, min=-0x7fffffff,
                                 tooltip="1 is the first frame. Negative numbers count backward from the end, with -1 as the last frame."),
                    io.Int.Input("frame_count", default=1, min=1)],
            outputs=[io.Video.Output("clip", tooltip="File-backed range, including its audio when present.")])

    @classmethod
    def fingerprint_inputs(cls, video, **kwargs):
        return source_fingerprint(video) if isinstance(video, (str, Path)) else None

    @classmethod
    def execute(cls, video, start_frame, frame_count):
        if video is None:
            return io.NodeOutput(None)

        path, offset, duration = source_file(video)
        info = inspect_source(path)
        fps = info["fps"]
        duration = min(duration, info["duration"] - offset) if duration else info["duration"] - offset
        available = round(duration * fps)
        start = available + start_frame if start_frame < 0 else start_frame - 1
        if not 0 <= start < available:
            raise ValueError(f"Frame {start_frame} is outside the video's {available} frames.")
        count = min(frame_count, available - start)
        source = video if isinstance(video, VideoFromFile) else InputImpl.VideoFromFile(str(path), start_time=offset)
        clip = source.as_trimmed(start_time=start / fps, duration=count / fps, strict_duration=False)
        return io.NodeOutput(clip)
